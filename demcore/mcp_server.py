"""demcore MCP server — the agent-facing control surface.

Six tools (FastMCP, stdio transport):
  get_scene_schema   learn the full declarative input space (JSON Schema)
  validate_scene     field-addressed validation without running
  run_scene          execute a Scene JSON -> machine-readable report
  query_state        inspect the last run (summary / energy / bounds)
  render_snapshot    render the last run's final state to PNG
  run_vv_gate        run the V&V test gate (fast subset or full)

Launch:  python -m demcore.mcp_server
Register (Claude Code):  claude mcp add demcore -- python -m demcore.mcp_server
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from mcp.server.fastmcp import FastMCP

from .schema import Scene, json_schema as _json_schema
from .sim import INACTIVE

mcp = FastMCP("demcore")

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


@mcp.tool()
def run_scene(scene_json: str) -> dict:
    """Execute a Scene JSON. Returns the run report: particle counts, dt,
    energy history, finiteness check, bond survival, output locations.
    The finished state stays loaded for query_state / render_snapshot."""
    from .runner import build, run, _auto_dt   # local import keeps startup fast
    scene = Scene.model_validate_json(scene_json)
    sim, injectors = build(scene)
    dt = _auto_dt(scene, sim)
    # inline minimal loop (mirror of runner.run, keeping the sim handle)
    steps = int(round(scene.solver.duration / dt))
    frame_every = (int(round(scene.output.frame_interval / dt))
                   if scene.output.frame_interval > 0 else 0)
    e_hist = []
    for s_i in range(steps):
        sim.step(dt)
        for inj in injectors:
            inj.update(sim.time, dt)
        if frame_every and (s_i + 1) % frame_every == 0:
            e = sim.energy()
            e["time"] = sim.time
            e_hist.append(e)
    xs, vs = sim.get_state()
    mask = (sim.flags.numpy() & INACTIVE) == 0
    speed = np.linalg.norm(vs[mask], axis=1) if mask.any() else np.zeros(1)
    e = sim.energy()
    report = {
        "scene": scene.description,
        "n_particles": int(sim.n), "n_active": int(mask.sum()),
        "steps": steps, "dt": dt, "duration": sim.time,
        "bonds_intact": sim.bond_count() if sim.has_bonds else None,
        "final": {"ke": e["ke"], "pe_contact": e["pe_contact"],
                  "max_speed": float(speed.max()),
                  "finite": bool(np.isfinite(xs).all())},
        "energy_history": e_hist,
    }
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
def render_snapshot(png_path: str = "") -> dict:
    """Render the last run's final particle state to a PNG (visual check:
    look for escaped particles, explosions, unphysical piles)."""
    sim = _LAST["sim"]
    if sim is None:
        return {"error": "no run yet — call run_scene first"}
    from .viz import dump_frame, snapshot
    if not png_path:
        png_path = os.path.join(tempfile.gettempdir(), "demcore_snapshot.png")
    xs, vs = sim.get_state()
    mask = (sim.flags.numpy() & INACTIVE) == 0
    vtp = png_path.rsplit(".", 1)[0] + ".vtp"
    dump_frame(vtp, xs[mask], float(sim.max_radius), vs[mask])
    snapshot(vtp, png_path)
    return {"png": os.path.abspath(png_path), "n_rendered": int(mask.sum())}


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


if __name__ == "__main__":
    mcp.run()
