"""simtalks MCP server — the agent-facing control surface.

Forward tools:
  get_scene_schema       learn the full declarative input space (JSON Schema)
  validate_scene         field-addressed validation without running
  run_scene              execute a Scene JSON -> machine-readable report
  query_state            inspect the last run (summary / energy / bounds)
  render_snapshot        render the last run's final state to PNG
  run_vv_gate            run the V&V test gate (fast subset or full)
Differentiable / inverse tools (G-line):
  get_calibration_schema learn the inverse-problem input space (JSON Schema)
  compute_gradient       exact d(observable)/d(parameter) via fixed-point adjoint
  run_calibration        fit unknown parameters to measured targets (Gauss-Newton)

Launch:  python -m simtalks.mcp_server
Register (Claude Code):  claude mcp add simtalks -- python -m simtalks.mcp_server
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from mcp.server.fastmcp import FastMCP

from .schema import Scene, json_schema as _json_schema
from .particle.engine import INACTIVE

mcp = FastMCP("simtalks")

_LAST = {"sim": None, "report": None}


@mcp.tool()
def get_scene_schema() -> dict:
    """JSON Schema of the declarative Scene format. Read this first to learn
    every field, unit and constraint of the simulation input space."""
    return _json_schema()


@mcp.tool()
def validate_scene(scene_json: str) -> dict:
    """Validate a Scene JSON without running it. Returns {valid, errors};
    errors are field-addressed so you can self-correct precisely."""
    try:
        Scene.model_validate_json(scene_json)
        return {"valid": True, "errors": []}
    except Exception as exc:
        return {"valid": False, "errors": str(exc).splitlines()[:30]}


MAX_PARTICLES = int(os.environ.get("DEMCORE_MCP_MAX_PARTICLES", 2_000_000))
MAX_STEPS = int(os.environ.get("DEMCORE_MCP_MAX_STEPS", 5_000_000))


@mcp.tool()
def run_scene(scene_json: str) -> dict:
    """Execute a Scene JSON. Returns the run report: particle counts, dt,
    energy history, finiteness check, bond survival, output locations.
    The finished state stays loaded for query_state / render_snapshot."""
    from .forward import run, build, _auto_dt
    scene = Scene.model_validate_json(scene_json)
    # resource guards: a hostile/oversized scene must not take down the host
    sim_probe, _ = build(scene)
    dt = _auto_dt(scene, sim_probe)
    steps = int(round(scene.solver.duration / dt))
    if sim_probe.n > MAX_PARTICLES or steps > MAX_STEPS:
        return {"error": f"scene exceeds host limits: n={sim_probe.n} "
                         f"(max {MAX_PARTICLES}), steps={steps} "
                         f"(max {MAX_STEPS})"}
    del sim_probe
    report, sim = run(scene, return_sim=True)
    _LAST["sim"] = sim
    _LAST["report"] = report
    return report


@mcp.tool()
def query_state(what: str = "summary") -> dict:
    """Inspect the last finished run. what = 'summary' (counts, speeds,
    energy), 'energy' (full audit), or 'bounds' (active particle bbox)."""
    sim = _LAST["sim"]
    if sim is None:
        return {"error": "no run yet — call run_scene first"}
    xs, vs = sim.get_state()
    mask = (sim.flags.numpy() & INACTIVE) == 0
    if what == "energy":
        return sim.energy()
    if what == "bounds":
        if not mask.any():
            return {"n_active": 0, "min": None, "max": None}
        act = xs[mask]
        return {"n_active": int(mask.sum()),
                "min": act.min(0).tolist(), "max": act.max(0).tolist()}
    speed = np.linalg.norm(vs[mask], axis=1) if mask.any() else np.zeros(1)
    return {"time": sim.time, "n_active": int(mask.sum()),
            "max_speed": float(speed.max()),
            "mean_speed": float(speed.mean()),
            "ke": sim.energy()["ke"],
            "bonds_intact": sim.bond_count() if sim.has_bonds else None}


@mcp.tool()
def render_snapshot(png_path: str = "", view: str = "side") -> dict:
    """Render the last run's final particle state to a PNG (visual check:
    look for escaped particles, explosions, unphysical piles).
    view: 'side' (xy plane, best for heaps/columns), 'top' (xz), 'iso'."""
    sim = _LAST["sim"]
    if sim is None:
        return {"error": "no run yet — call run_scene first"}
    from .io.viz import dump_frame, snapshot
    # sandbox: only ever write inside a dedicated temp directory (an agent
    # must not be able to overwrite arbitrary files through this tool)
    out_root = os.path.join(tempfile.gettempdir(), "simtalks_snapshots")
    os.makedirs(out_root, exist_ok=True)
    name = os.path.basename(png_path) if png_path else "simtalks_snapshot.png"
    if not name.lower().endswith(".png"):
        name += ".png"
    png_abs = os.path.join(out_root, name)
    xs, vs = sim.get_state()
    mask = (sim.flags.numpy() & INACTIVE) == 0
    if not mask.any():
        return {"error": "no active particles to render"}
    vtp = png_abs[:-4] + ".vtp"
    dump_frame(vtp, xs[mask], float(sim.max_radius), vs[mask])
    cpos = {"side": "xy", "top": "xz", "iso": None}.get(view, "xy")
    snapshot(vtp, png_abs, cpos=cpos)
    return {"png": png_abs, "n_rendered": int(mask.sum()), "view": view}


@mcp.tool()
def run_vv_gate(scope: str = "fast") -> dict:
    """Run the V&V gate. scope='fast' (~1 min: T0 core) or 'full' (~4 min:
    everything). Any change to physics must pass this before being trusted."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fast = ["tests/test_t0.py", "tests/test_t0_friction.py",
            "tests/test_t0_energy.py", "tests/test_bonds.py"]
    args = [sys.executable, "-m", "pytest", "-q"] + (fast if scope == "fast"
                                                     else ["tests"])
    p = subprocess.run(args, cwd=repo, capture_output=True, text=True,
                       timeout=1800)
    tail = (p.stdout or "").strip().splitlines()[-3:]
    return {"green": p.returncode == 0, "exit_code": p.returncode,
            "summary": tail}


@mcp.tool()
def get_calibration_schema() -> dict:
    """JSON Schema of the CalibrationSpec format — the declarative inverse-problem
    surface (which parameters are unknown, which observables they must reproduce,
    measured targets).  Read this to learn how to pose a calibration; feed the
    resulting JSON to compute_gradient / run_calibration."""
    from .inverse import json_schema as _cal_schema
    return _cal_schema()


@mcp.tool()
def compute_gradient(calibration_json: str) -> dict:
    """Given a CalibrationSpec JSON, return the observed values AND the exact
    Jacobian d(observable)/d(parameter) at the current parameter values,
    computed by the fixed-point adjoint (NOT finite differencing). This is the
    differentiable control surface: an agent can request exact gradients to
    drive calibration, sensitivity analysis or design — instead of black-box
    search. Honest scope: the fluidised-bed (Gidaspow) adjoint is now
    geometry-general (any power-of-two n_cells>=4, any rows/layers, CPU fp64);
    the n=4 bed is the bitwise-validated point and other beds are FD-checked.
    Genuinely unsupported scenes (e.g. a non-CPU device) raise."""
    from .inverse import CalibrationSpec, compute_jacobian
    spec = CalibrationSpec.model_validate_json(calibration_json)
    try:
        return compute_jacobian(spec)
    except NotImplementedError as exc:
        return {"error": str(exc)}


@mcp.tool()
def run_calibration(calibration_json: str) -> dict:
    """Fit a CalibrationSpec's unknown parameters to its measured targets,
    end to end, by gradient-driven Gauss-Newton over the fixed-point adjoint
    Jacobian. Every operating point must carry a `target`. Returns the fitted
    parameters, convergence flag, iteration count and residual history. This is
    the closed loop: measured observations in, calibrated coefficients out — the
    differentiable inverse solve an agent would otherwise approximate with many
    black-box forward runs."""
    from .inverse import CalibrationSpec, run_calibration as _run
    spec = CalibrationSpec.model_validate_json(calibration_json)
    try:
        return _run(spec)
    except (NotImplementedError, ValueError) as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    mcp.run()
