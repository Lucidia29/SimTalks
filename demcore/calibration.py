"""Agent-facing calibration schema — the declarative inverse-problem surface.

The forward Scene (`demcore.schema`) describes *what to simulate*.  A
`CalibrationSpec` describes *what to fit*: which parameters are unknown, which
observables they should reproduce, and (optionally) the measured target values.
It is the agent-native entry point to demcore's differentiable capability —
`compute_gradient` / `run_calibration` (MCP) consume exactly this object.

Honest scope (G-line, 2026-06-13): the only wired observable family is the
two-phase CFD-DEM fluidised bed (Case 4b) — steady-state excess pressure drop,
calibrating the Gidaspow/Ergun coefficients.  The schema is built to extend
(observables and parameters resolve through registries), but ships with one
proven family.  Anything else fails loudly at `resolve` time, never silently.

Design goals mirror `demcore.schema`: one validated object, machine-discoverable
(`json_schema()`), SI units with field descriptions, field-addressed errors.
"""

import math
import os
from typing import List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# registries — the only extensibility seams (observable family, parameter slot)
# ---------------------------------------------------------------------------

# parameter target -> index into TwoPhaseFluid3D.params (the calibratable leaf)
PARAM_TARGETS = {
    "gidaspow_viscous": 0,    # params[0]=150  Ergun viscous (laminar) coefficient
    "gidaspow_inertial": 1,   # params[1]=1.75 Ergun inertial (turbulent) coefficient
}

# observable type -> readout family (only the fluidised-bed excess Δp for now)
OBSERVABLE_TYPES = {
    "fluidbed_excess_dp": "steady inlet excess pressure drop, p_face - rho_f*g*L [Pa]",
}


class FluidbedScene(BaseModel):
    """Declarative two-phase fluidised-bed configuration (Case 4b family).

    A frozen mono-disperse packed bed in a column; superficial gas/liquid is
    swept across operating points.  Geometry derives from a few primitives so
    the same scene reproduces the L2b adjoint configuration exactly."""
    rho_f: float = Field(1000.0, gt=0, description="fluid density kg/m^3")
    mu_f: float = Field(1.0e-3, gt=0, description="fluid dynamic viscosity Pa*s")
    rho_p: float = Field(2500.0, gt=0, description="particle density kg/m^3")
    g: float = Field(9.81, gt=0, description="gravitational acceleration m/s^2")
    particle_radius: float = Field(5.0e-4, gt=0, description="m; mono radius R")
    spacing: float = Field(2.1, gt=0,
                           description="bed lattice spacing factor (pitch A = spacing*R)")
    n_cells: int = Field(4, ge=4,
                         description="Eulerian cells per axis (power of two >= 4)")
    rows: int = Field(8, gt=0, description="lattice rows setting column height")
    layers: int = Field(4, gt=0, description="packed-bed layers (sets bed height)")
    device: Literal["cpu", "cuda"] = Field("cpu", description="solver device")

    @model_validator(mode="after")
    def _check(self):
        n = self.n_cells
        if n & (n - 1) != 0:
            raise ValueError(f"n_cells must be a power of two >= 4, got {n}")
        return self

    # -- derived geometry (single source of truth, mirrors loop adjoint_step) --
    @property
    def pitch(self) -> float:           # lattice pitch A
        return self.spacing * self.particle_radius

    @property
    def height(self) -> float:          # column height L
        return self.rows * self.pitch / 0.95

    @property
    def cell_size(self) -> float:       # h
        return self.height / self.n_cells

    @property
    def diameter(self) -> float:        # particle diameter D
        return 2.0 * self.particle_radius

    @property
    def eps_bed(self) -> float:         # in-bed porosity
        R, A = self.particle_radius, self.pitch
        return 1.0 - (4.0 / 3.0 * math.pi * R ** 3) / A ** 3

    @property
    def bed_height(self) -> float:      # H_BED
        return self.layers * self.pitch

    def porosity_field(self) -> np.ndarray:
        """Cell-centred fluid-fraction (n,n,n): eps_bed inside the bed, 1.0 above."""
        n, h = self.n_cells, self.cell_size
        eps = np.ones((n, n, n))
        for j in range(n):
            if (j + 0.5) * h < self.bed_height:
                eps[:, j, :] = self.eps_bed
        return eps


class CalibrationParameter(BaseModel):
    """One unknown coefficient to fit."""
    name: str = Field(..., description="human label, e.g. 'Ergun viscous'")
    target: str = Field(..., description=f"calibration slot; one of {list(PARAM_TARGETS)}")
    init: float = Field(..., description="initial guess (forward uses this value)")
    lower: Optional[float] = Field(None, description="optional lower bound")
    upper: Optional[float] = Field(None, description="optional upper bound")

    @model_validator(mode="after")
    def _check(self):
        if self.target not in PARAM_TARGETS:
            raise ValueError(f"unknown parameter target '{self.target}'; "
                             f"known: {list(PARAM_TARGETS)}")
        if (self.lower is not None and self.upper is not None
                and self.upper <= self.lower):
            raise ValueError(f"parameter '{self.name}': upper must exceed lower")
        return self


class OperatingPoint(BaseModel):
    """One experimental condition: a superficial velocity and (for calibration)
    the measured observable value to reproduce."""
    u_s: float = Field(..., gt=0, description="superficial velocity m/s")
    target: Optional[float] = Field(None, description="measured observable value "
                                                      "(required to calibrate)")


class Observable(BaseModel):
    """A measurable quantity the forward model predicts at each operating point."""
    name: str = Field(..., description="human label, e.g. 'excess pressure drop'")
    type: str = Field(..., description=f"readout family; one of {list(OBSERVABLE_TYPES)}")
    operating_points: List[OperatingPoint] = Field(
        ..., min_length=1, description="conditions to evaluate the observable at")

    @model_validator(mode="after")
    def _check(self):
        if self.type not in OBSERVABLE_TYPES:
            raise ValueError(f"unknown observable type '{self.type}'; "
                             f"known: {list(OBSERVABLE_TYPES)}")
        return self


class CalibrationSpec(BaseModel):
    """Complete declarative inverse problem (demcore calibration v0.1)."""
    schema_version: Literal["0.1"] = "0.1"
    description: str = ""
    fluidbed: FluidbedScene = FluidbedScene()
    parameters: List[CalibrationParameter] = Field(..., min_length=1)
    observables: List[Observable] = Field(..., min_length=1)
    method: Literal["gauss_newton"] = "gauss_newton"
    max_iters: int = Field(15, gt=0, description="calibration iteration cap")
    tol: float = Field(1e-9, gt=0, description="residual-norm convergence tolerance")

    @model_validator(mode="after")
    def _check(self):
        seen = set()
        for p in self.parameters:
            if p.target in seen:
                raise ValueError(f"duplicate parameter target '{p.target}'")
            seen.add(p.target)
        return self

    def param_indices(self) -> List[int]:
        """params[] indices for the unknowns, in declared order."""
        return [PARAM_TARGETS[p.target] for p in self.parameters]


def json_schema() -> dict:
    """JSON Schema of CalibrationSpec — give this to an agent to learn the
    inverse-problem input space (parallel to demcore.schema.json_schema)."""
    return CalibrationSpec.model_json_schema()


# ---------------------------------------------------------------------------
# forward backend (G0) — declarative scene -> observed values
# ---------------------------------------------------------------------------

def _build_fluid(fb: FluidbedScene, params: np.ndarray, u_s: float):
    """Construct a TwoPhaseFluid3D from the declarative scene at one operating
    point, with the given full params vector loaded."""
    import warp as wp
    from demcore.fluid.two_phase import TwoPhaseFluid3D
    f = TwoPhaseFluid3D(fb.n_cells, fb.height, fb.rho_f, fb.mu_f, fb.diameter,
                        u_superficial=u_s, g=fb.g, device=fb.device)
    f.set_porosity(fb.porosity_field())
    f.params = wp.array(params.tolist(), dtype=float, device=fb.device)
    return f


def _full_params(spec: CalibrationSpec) -> np.ndarray:
    """Base TwoPhaseFluid3D params with the unknowns overwritten by their init."""
    p = np.array([150.0, 1.75, 0.15, 0.687, 2.65, 0.44,
                  spec.fluidbed.mu_f, spec.fluidbed.rho_f], dtype=float)
    for prm in spec.parameters:
        p[PARAM_TARGETS[prm.target]] = prm.init
    return p


def _excess_dp(f, fb: FluidbedScene) -> float:
    """Steady inlet excess pressure drop (hydrostatic-removed), the case4b L."""
    prof = f.pressure_profile()                 # column-averaged p(y)
    p_face = 1.5 * prof[0] - 0.5 * prof[1]       # extrapolate to the inlet face
    return float(p_face - fb.rho_f * fb.g * fb.height)


def evaluate_observables(spec: CalibrationSpec,
                         steady_tol: float = 1e-9,
                         max_steps: int = 12000,
                         check_every: int = 50) -> dict:
    """Forward model: run each observable at each operating point and return the
    predicted values (no gradients).  Returns
    {observable_name: {'type', 'u_s': [...], 'value': [...], 'target': [...]}}."""
    fb = spec.fluidbed
    params = _full_params(spec)
    out = {}
    for obs in spec.observables:
        if obs.type != "fluidbed_excess_dp":
            raise ValueError(f"observable type '{obs.type}' not wired in the "
                             f"forward backend (known: ['fluidbed_excess_dp'])")
        us, vals, tgts = [], [], []
        for op in obs.operating_points:
            f = _build_fluid(fb, params, op.u_s)
            f.run_to_steady(steady_tol=steady_tol, max_steps=max_steps,
                            check_every=check_every)
            us.append(op.u_s)
            vals.append(_excess_dp(f, fb))
            tgts.append(op.target)
        out[obs.name] = {"type": obs.type, "u_s": us, "value": vals, "target": tgts}
    return out


# ---------------------------------------------------------------------------
# gradient backend (G1) — declarative scene -> exact dObservable/dParameter
#
# Bridges to the PROVEN fixed-point adjoint (loop/work/adjoint_steady, L2b
# double-blind rel ~1e-6).  v0.1 honest scope: the adjoint is validated only at
# the bed geometry below.  The forward (above) runs at any geometry; gradients
# require the validated bed, else we raise — never a silent wrong gradient.
# Promoting a geometry-general adjoint into demcore/fluid/ is a planned hardening.
# ---------------------------------------------------------------------------

# the adjoint-validated configuration (matches loop/work/adjoint_step constants)
VALIDATED_FLUIDBED = dict(rho_f=1000.0, mu_f=1.0e-3, rho_p=2500.0, g=9.81,
                          particle_radius=5.0e-4, spacing=2.1,
                          n_cells=4, rows=8, layers=4, device="cpu")


def _require_validated_geometry(fb: FluidbedScene) -> None:
    diffs = []
    for k, v in VALIDATED_FLUIDBED.items():
        got = getattr(fb, k)
        same = (got == v if isinstance(v, (str, int)) and not isinstance(v, bool)
                else abs(float(got) - float(v)) <= 1e-12 * max(1.0, abs(float(v))))
        if not same:
            diffs.append(f"{k}={got!r} (validated {v!r})")
    if diffs:
        raise NotImplementedError(
            "gradients are validated only at the v0.1 bed geometry; this scene "
            "differs in: " + ", ".join(diffs) + ". The forward observable "
            "(evaluate_observables) works at any geometry, but the adjoint is "
            "currently wired to the validated bed — a geometry-general adjoint "
            "is planned.  (Vary parameter inits, operating points and targets "
            "freely; geometry is fixed for now.)")


def _adjoint_grad_fn():
    """Import the proven steady fixed-point adjoint (lazy; sets up sys.path)."""
    import sys
    wpath = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                         "..", "loop", "work"))
    if wpath not in sys.path:
        sys.path.insert(0, wpath)
    from adjoint_steady import steady_adjoint_grad
    return steady_adjoint_grad


def compute_jacobian(spec: CalibrationSpec) -> dict:
    """Exact dObservable/dParameter at the current parameter values, via the
    fixed-point adjoint (no finite differencing).  Returns
    {observable_name: {'type','parameters','u_s','value','target','jacobian'}}
    where jacobian[i] is the gradient row at operating point i, ordered by the
    declared parameters."""
    _require_validated_geometry(spec.fluidbed)
    grad_fn = _adjoint_grad_fn()
    pvals = {p.target: p.init for p in spec.parameters}
    t0 = pvals.get("gidaspow_viscous", 150.0)
    t1 = pvals.get("gidaspow_inertial", 1.75)
    idxs = spec.param_indices()                 # subset of {0:viscous, 1:inertial}
    out = {}
    for obs in spec.observables:
        if obs.type != "fluidbed_excess_dp":
            raise ValueError(f"observable type '{obs.type}' has no adjoint backend")
        us, vals, tgts, jac = [], [], [], []
        for op in obs.operating_points:
            g0, g1, excess, _info, _hist = grad_fn(t0, t1, u_s=op.u_s)
            full = {0: float(g0), 1: float(g1)}
            us.append(op.u_s)
            vals.append(float(excess))
            tgts.append(op.target)
            jac.append([full[i] for i in idxs])
        out[obs.name] = {"type": obs.type,
                         "parameters": [p.name for p in spec.parameters],
                         "u_s": us, "value": vals, "target": tgts, "jacobian": jac}
    return out


# ---------------------------------------------------------------------------
# calibration backend (G2) — declarative scene -> fitted parameters
#
# Gradient-driven Gauss-Newton on the adjoint Jacobian (case4b_invert logic,
# generalised to read parameters/observables/targets from the spec).  Column
# scaling by parameter magnitude conditions JᵀJ when the unknowns span orders
# of magnitude (e.g. viscous ~150 vs inertial ~1.75).
# ---------------------------------------------------------------------------

def run_calibration(spec: CalibrationSpec, verbose: bool = False) -> dict:
    """Fit the unknown parameters to the measured targets by Gauss-Newton over
    the adjoint Jacobian.  Every operating point must carry a `target`.  Returns
    {parameters, fitted, converged, iterations, residual_norm, history}."""
    _require_validated_geometry(spec.fluidbed)
    if any(op.target is None for obs in spec.observables
           for op in obs.operating_points):
        raise ValueError("run_calibration needs a `target` on every operating point")
    n_res = sum(len(obs.operating_points) for obs in spec.observables)
    nθ = len(spec.parameters)
    if n_res < nθ:
        raise ValueError(f"underdetermined: {n_res} residual(s) < {nθ} parameter(s); "
                         f"add operating points for a full-rank Jacobian")

    work = spec.model_copy(deep=True)
    theta = np.array([p.init for p in spec.parameters], float)
    ref = np.maximum(np.abs(theta), 1e-8)         # column scaling to O(1)
    history, converged = [], False

    for it in range(spec.max_iters):
        for p, val in zip(work.parameters, theta):
            p.init = float(val)
        res = compute_jacobian(work)
        rows, resid = [], []
        for obs in spec.observables:
            d = res[obs.name]
            for k, op in enumerate(obs.operating_points):
                rows.append(d["jacobian"][k])
                resid.append(d["value"][k] - op.target)
        J, r = np.array(rows), np.array(resid)
        rn = float(np.linalg.norm(r))
        history.append({"iter": it, "theta": theta.tolist(), "residual_norm": rn})
        if verbose:
            print(f"  iter {it}: θ={theta.tolist()}  |r|={rn:.3e}")
        if rn < spec.tol:
            converged = True
            break
        Js = J * ref                              # dr/d(θ/ref): columns O(1)
        ds = np.linalg.solve(Js.T @ Js, -Js.T @ r)
        theta = theta + ref * ds

    return {"parameters": [p.name for p in spec.parameters],
            "targets": [p.target for p in spec.parameters],
            "fitted": theta.tolist(),
            "converged": converged,
            "iterations": len(history),
            "residual_norm": history[-1]["residual_norm"],
            "history": history}
