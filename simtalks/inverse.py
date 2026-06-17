"""Agent-facing calibration schema — the declarative inverse-problem surface.

The forward Scene (`simtalks.schema`) describes *what to simulate*.  A
`CalibrationSpec` describes *what to fit*: which parameters are unknown, which
observables they should reproduce, and (optionally) the measured target values.
It is the agent-native entry point to simtalks's differentiable capability —
`compute_gradient` / `run_calibration` (MCP) consume exactly this object.

Multi-physics scope (G-line + D-line, 2026-06-13): two observable families are
wired, each backed by a proven fixed-point adjoint:
  - `fluidbed_excess_dp` — two-phase CFD-DEM fluidised bed (Case 4b), steady
    excess Δp, calibrating Gidaspow/Ergun coefficients (loop/work/adjoint_steady).
  - `fem_deflection`     — quasi-static FEM body, probe deflection, calibrating
    elastic material (E, ν) (loop_dfem/work/adjoint_fem, symmetric-K CG adjoint).
A family is selected by the observable `type`; parameters and the scene must
match it.  New families plug in through the registries below (one observable
type + one adjoint backend) — anything unregistered fails loudly, never silently.

Design goals mirror `simtalks.schema`: one validated object, machine-discoverable
(`json_schema()`), SI units with field descriptions, field-addressed errors.
"""

import math
import os
from typing import List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# registries — the extensibility seams (observable family, parameter slot, scene)
# ---------------------------------------------------------------------------

# parameter target -> (observable family, local theta index within that family)
PARAM_REGISTRY = {
    "gidaspow_viscous":  ("fluidbed_excess_dp", 0),   # two_phase.params[0]=150 Ergun viscous
    "gidaspow_inertial": ("fluidbed_excess_dp", 1),   # two_phase.params[1]=1.75 Ergun inertial
    "youngs_modulus":    ("fem_deflection", 0),        # FEM (E, nu) leaf -> E
    "poisson_ratio":     ("fem_deflection", 1),        # FEM (E, nu) leaf -> nu
    "sliding_friction":  ("dem_repose", 0),            # DEM (mu_s, mu_r, e) leaf -> mu_s
    "rolling_friction":  ("dem_repose", 1),            # DEM leaf -> mu_r
    "restitution":       ("dem_repose", 2),            # DEM leaf -> e
    "terrain_kn":        ("mbd_sinkage", 0),           # MBD ground (kn,mu,mu_r) leaf -> kn (v0)
}
# v0 scope: only terrain_kn is wired for mbd_sinkage — the kn axis is sign-exact
# (reduced-1-DOF IFT, Bekker, production golden all NEG). terrain_mu/mu_r (cone
# axes) are deferred behind the granular-J regularization + D's equilibrium fix.

# observable type -> human description
OBSERVABLE_TYPES = {
    "fluidbed_excess_dp": "steady inlet excess pressure drop, p_face - rho_f*g*L [Pa]",
    "fem_deflection": "quasi-static probe-node deflection of a loaded FEM body [m]",
    "dem_repose": "static-heap angle of repose [rad], ensemble-mean over seeds "
                  "(chaotic transient: sign-stable, magnitude-attenuated ~0.2-0.9x FD)",
    "mbd_sinkage": "static wheel sinkage [m] on a granular bed, given-contact-set "
                   "adjoint (v0: kn axis, sign-anchored by physics+production golden; "
                   "magnitude/cone deferred — D's equilibrium is marginal)",
}

# observable family -> which CalibrationSpec scene field it consumes
FAMILY_SCENE = {"fluidbed_excess_dp": "fluidbed", "fem_deflection": "solid",
                "dem_repose": "particle", "mbd_sinkage": "terrain"}

# backward-compatible alias: the fluidbed parameter -> two_phase.params index map
PARAM_TARGETS = {t: i for t, (fam, i) in PARAM_REGISTRY.items()
                 if fam == "fluidbed_excess_dp"}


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


class SolidScene(BaseModel):
    """Declarative Tet4 elastic column for FEM material calibration (D-line).

    A column fixed at the bottom, a downward load distributed on the top nodes;
    the observable is the top-centre node deflection.  Geometry generates the
    canonical `fem_diff.d1_scene` dict; the adjoint (symmetric-K CG) is
    geometry-general, so any size is valid (unlike the fluidbed family)."""
    width: float = Field(0.04, gt=0, description="m; column cross-section side a")
    height: float = Field(0.08, gt=0, description="m; column height H")
    n_axial: int = Field(8, ge=1, description="axial element layers")
    rho: float = Field(1000.0, gt=0, description="kg/m^3; density (inertia only, quasi-static L)")
    youngs_modulus: float = Field(1.0e7, gt=0, description="Pa; init E (overridden by a param)")
    poisson_ratio: float = Field(0.0, ge=0, lt=0.5, description="init nu (overridden by a param)")
    device: Literal["cpu", "cuda"] = Field("cpu", description="solver device")

    def scene_dict(self, load: float) -> dict:
        """Build the fem_diff scene dict at a given applied load (N)."""
        from simtalks.solid.fem_diff import d1_scene
        return d1_scene(a=self.width, H=self.height, nz=self.n_axial,
                        F=float(load), rho=self.rho,
                        device=None if self.device == "cpu" else self.device)


class ParticleContactScene(BaseModel):
    """Declarative granular heap for DEM contact-parameter calibration (D-line
    family #3).  The observable (angle of repose) is a CHAOTIC transient w.r.t.
    the contact parameters, so gradients are ENSEMBLE-MEANED over `seeds`
    (chaos cancels in the mean): the sign is the stable invariant; magnitude is
    attenuated (B/E-14 finding).  Baseline (mu_s, mu_r, e) are overridden by any
    declared calibration parameter."""
    kind: Literal["heap"] = Field("heap", description="granular configuration")
    scale: Literal["tiny", "full"] = Field("tiny", description="grain count tier")
    ensemble_seeds: List[int] = Field([42, 7, 123, 2024],
                                      description="seeds averaged to cancel chaos")
    mu_s: float = Field(0.5, ge=0, description="init sliding friction")
    mu_r: float = Field(0.4, ge=0, description="init rolling friction")
    e: float = Field(0.5, gt=0, le=1.0, description="init restitution")
    device: Literal["cpu", "cuda"] = Field("cpu", description="solver device")


class TerrainScene(BaseModel):
    """Declarative granular bed + wheel for terramechanics calibration (D-line
    family #4, v0).  Static wheel sinkage on a settled bed; the gated axis is
    `terrain_kn` (grain normal stiffness), sign-exact via a reduced-1-DOF IFT
    adjoint.  Baseline (kn, mu, mu_r) become GroundParams; only kn is calibrated
    in v0 (mu/mu_r cone axes deferred — see OBSERVABLE_TYPES note)."""
    kn: float = Field(2.0e4, gt=0, description="init grain normal stiffness N/m")
    mu: float = Field(0.6, ge=0, description="grain sliding friction (fixed in v0)")
    mu_r: float = Field(0.15, ge=0, description="grain rolling friction (fixed in v0)")
    device: Literal["cpu", "cuda"] = Field("cpu", description="solver device")


class CalibrationParameter(BaseModel):
    """One unknown coefficient to fit."""
    name: str = Field(..., description="human label, e.g. 'Ergun viscous'")
    target: str = Field(..., description=f"calibration slot; one of {list(PARAM_REGISTRY)}")
    init: float = Field(..., description="initial guess (forward uses this value)")
    lower: Optional[float] = Field(None, description="optional lower bound")
    upper: Optional[float] = Field(None, description="optional upper bound")

    @model_validator(mode="after")
    def _check(self):
        if self.target not in PARAM_REGISTRY:
            raise ValueError(f"unknown parameter target '{self.target}'; "
                             f"known: {list(PARAM_REGISTRY)}")
        if (self.lower is not None and self.upper is not None
                and self.upper <= self.lower):
            raise ValueError(f"parameter '{self.name}': upper must exceed lower")
        return self


class OperatingPoint(BaseModel):
    """One experimental condition + (for calibration) the measured observable to
    reproduce.  The swept control is family-specific: `u_s` (fluidbed superficial
    velocity) or `load` (fem applied load)."""
    u_s: Optional[float] = Field(None, gt=0,
                                 description="superficial velocity m/s (fluidbed family)")
    load: Optional[float] = Field(None,
                                  description="applied load N (fem_deflection family)")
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
    """Complete declarative inverse problem (simtalks calibration v0.1)."""
    schema_version: Literal["0.1"] = "0.1"
    description: str = ""
    fluidbed: FluidbedScene = FluidbedScene()
    solid: Optional[SolidScene] = None
    particle: Optional[ParticleContactScene] = None
    terrain: Optional[TerrainScene] = None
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
        fam = self.family()                          # single, known family
        for p in self.parameters:
            if PARAM_REGISTRY[p.target][0] != fam:
                raise ValueError(f"parameter '{p.target}' belongs to family "
                                 f"'{PARAM_REGISTRY[p.target][0]}', not the "
                                 f"observable family '{fam}'")
        scene_attr = FAMILY_SCENE[fam]
        if getattr(self, scene_attr) is None:
            raise ValueError(f"observable family '{fam}' needs a '{scene_attr}' scene")
        return self

    def family(self) -> str:
        fams = {o.type for o in self.observables}
        if len(fams) != 1:
            raise ValueError(f"all observables must share one family; got {fams}")
        return fams.pop()

    def param_indices(self) -> List[int]:
        """Local theta indices (within the family) for the unknowns, in order."""
        return [PARAM_REGISTRY[p.target][1] for p in self.parameters]


def json_schema() -> dict:
    """JSON Schema of CalibrationSpec — give this to an agent to learn the
    inverse-problem input space (parallel to simtalks.schema.json_schema)."""
    return CalibrationSpec.model_json_schema()


# ===========================================================================
# fluidbed family (Case 4b) — forward + adjoint backend
# ===========================================================================

def _build_fluid(fb: FluidbedScene, params: np.ndarray, u_s: float):
    """Construct a TwoPhaseFluid3D from the declarative scene at one operating
    point, with the given full params vector loaded."""
    import warp as wp
    from simtalks.fluid.two_phase import TwoPhaseFluid3D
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


# the adjoint-validated configuration (matches loop/work/adjoint_step constants)
VALIDATED_FLUIDBED = dict(rho_f=1000.0, mu_f=1.0e-3, rho_p=2500.0, g=9.81,
                          particle_radius=5.0e-4, spacing=2.1,
                          n_cells=4, rows=8, layers=4, device="cpu")


def _require_supported_geometry(fb: FluidbedScene) -> None:
    """The steady fixed-point adjoint (adjoint_steady) is now geometry-general:
    it derives every array size / kernel dim / physical scalar from the scene
    (Geom.from_scene), so any FluidbedScene the FORWARD model accepts is also
    differentiable.  The only hard limits are the ones the forward solver and
    the GMG hierarchy already impose, re-checked here so an unsupported scene
    fails loudly at the gradient call rather than deep inside warp:

      * n_cells must be a power of two >= 4 (TwoPhaseFluid3D + the GMG cube
        coarsen-to-2 hierarchy);  the FluidbedScene validator already enforces
        this, but a hand-built scene might not.
      * the GPU (cuda) adjoint path is not validated here (CPU fp64 only).

    Geometry that passes these is allowed; the bitwise-validated point remains
    the VALIDATED_FLUIDBED bed (n=4, rows=8, layers=4) and new geometries are
    FD-checked (see tests)."""
    n = fb.n_cells
    if n < 4 or (n & (n - 1)) != 0:
        raise NotImplementedError(
            f"fluidbed adjoint needs n_cells a power of two >= 4 (got {n}); "
            "the projection multigrid coarsens the cube down to 2 per axis.")
    if fb.device != "cpu":
        raise NotImplementedError(
            f"fluidbed adjoint is validated on device='cpu' only (got "
            f"{fb.device!r}); the CPU fp64 path is the verification target.")


# legacy alias (older callers / tests imported the strict name)
_require_validated_geometry = _require_supported_geometry


def _fluidbed_adjoint_grad_fn():
    """Import the proven steady fixed-point adjoint (in-package)."""
    from simtalks.adjoint.adjoint_steady import steady_adjoint_grad
    return steady_adjoint_grad


# legacy alias (kept for callers that imported the old private name)
_adjoint_grad_fn = _fluidbed_adjoint_grad_fn


def _fluidbed_forward(spec, steady_tol, max_steps, check_every) -> dict:
    fb = spec.fluidbed
    params = _full_params(spec)
    out = {}
    for obs in spec.observables:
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


def _fluidbed_jacobian(spec) -> dict:
    fb = spec.fluidbed
    _require_supported_geometry(fb)
    grad_fn = _fluidbed_adjoint_grad_fn()
    pvals = {p.target: p.init for p in spec.parameters}
    t0 = pvals.get("gidaspow_viscous", 150.0)
    t1 = pvals.get("gidaspow_inertial", 1.75)
    idxs = spec.param_indices()                 # subset of {0:viscous, 1:inertial}
    out = {}
    for obs in spec.observables:
        us, vals, tgts, jac = [], [], [], []
        for op in obs.operating_points:
            # pass the declarative scene so the adjoint derives its geometry
            # (sizes / kernel dims / L,h,D,rho_f,...) from THIS bed, not the
            # baked validation bed — geometry-general gradients.
            g0, g1, excess, _info, _hist = grad_fn(t0, t1, u_s=op.u_s, fb=fb)
            full = {0: float(g0), 1: float(g1)}
            us.append(op.u_s)
            vals.append(float(excess))
            tgts.append(op.target)
            jac.append([full[i] for i in idxs])
        out[obs.name] = {"type": obs.type,
                         "parameters": [p.name for p in spec.parameters],
                         "u_s": us, "value": vals, "target": tgts, "jacobian": jac}
    return out


# ===========================================================================
# fem family (D-line) — forward + symmetric-K adjoint backend
# ===========================================================================

def _fem_adjoint_grad_fn():
    """Import the proven symmetric-K FEM adjoint (in-package)."""
    from simtalks.adjoint.adjoint_fem import fem_adjoint_grad
    return fem_adjoint_grad


def _fem_theta(spec):
    sc = spec.solid
    pvals = {p.target: p.init for p in spec.parameters}
    E = pvals.get("youngs_modulus", sc.youngs_modulus)
    nu = pvals.get("poisson_ratio", sc.poisson_ratio)
    return float(E), float(nu)


def _fem_forward(spec) -> dict:
    from simtalks.solid.fem_diff import fem_forward
    sc = spec.solid
    E, nu = _fem_theta(spec)
    out = {}
    for obs in spec.observables:
        loads, vals, tgts = [], [], []
        for op in obs.operating_points:
            fwd = fem_forward(sc.scene_dict(op.load), (E, nu))
            loads.append(op.load)
            vals.append(float(fwd["L"]))
            tgts.append(op.target)
        out[obs.name] = {"type": obs.type, "load": loads, "value": vals, "target": tgts}
    return out


def _fem_jacobian(spec) -> dict:
    grad_fn = _fem_adjoint_grad_fn()
    sc = spec.solid
    E, nu = _fem_theta(spec)
    idxs = spec.param_indices()                 # subset of {0:E, 1:nu}
    out = {}
    for obs in spec.observables:
        loads, vals, tgts, jac = [], [], [], []
        for op in obs.operating_points:
            r = grad_fn(sc.scene_dict(op.load), theta=(E, nu))
            full = {0: float(r["dL_dE"]), 1: float(r["dL_dnu"])}
            loads.append(op.load)
            vals.append(float(r["L"]))
            tgts.append(op.target)
            jac.append([full[i] for i in idxs])
        out[obs.name] = {"type": obs.type,
                         "parameters": [p.name for p in spec.parameters],
                         "load": loads, "value": vals, "target": tgts, "jacobian": jac}
    return out


# ===========================================================================
# dem family (D-line #3) — forward + windowed pathwise ensemble adjoint backend
#
# The angle of repose is a CHAOTIC transient w.r.t. (mu_s, mu_r, e): a clean
# per-trajectory gradient needs the autodiff adjoint, and it is ensemble-meaned
# over seeds (chaos cancels in the mean).  The SIGN is the stable invariant;
# magnitude is attenuated (~0.2-0.9x FD, the 60%-window bias) — so a PURE GN
# step overshoots here (it divides by the too-small slope; observed mu_r
# 0.32 -> -0.31 -> singular JᵀJ).  run_calibration's LM damping + box
# projection is what makes the closed loop converge on this sign-correct-
# but-attenuated gradient (the smooth families need no damping; lambda -> floor).
# ===========================================================================

def _dem_adjoint_grad_fn():
    """Import the windowed pathwise DEM contact ensemble adjoint (in-package)."""
    from simtalks.adjoint.adjoint_dem import dem_adjoint_grad_ensemble
    return dem_adjoint_grad_ensemble


def _dem_theta(spec):
    sc = spec.particle
    pvals = {p.target: p.init for p in spec.parameters}
    return (float(pvals.get("sliding_friction", sc.mu_s)),
            float(pvals.get("rolling_friction", sc.mu_r)),
            float(pvals.get("restitution", sc.e)))


def _dem_forward(spec) -> dict:
    from simtalks.particle.diff import dem_forward_ensemble
    sc = spec.particle
    theta = _dem_theta(spec)
    out = {}
    for obs in spec.observables:
        vals, tgts = [], []
        for op in obs.operating_points:
            r = dem_forward_ensemble(theta, kind=sc.kind, scale=sc.scale,
                                     seeds=tuple(sc.ensemble_seeds))
            vals.append(float(r["L"]))
            tgts.append(op.target)
        out[obs.name] = {"type": obs.type, "value": vals, "target": tgts}
    return out


def _dem_jacobian(spec) -> dict:
    grad_fn = _dem_adjoint_grad_fn()
    sc = spec.particle
    theta = _dem_theta(spec)
    idxs = spec.param_indices()                 # subset of {0:mu_s, 1:mu_r, 2:e}
    out = {}
    for obs in spec.observables:
        vals, tgts, jac = [], [], []
        for op in obs.operating_points:
            r = grad_fn(theta, kind=sc.kind, scale=sc.scale,
                        seeds=tuple(sc.ensemble_seeds))
            full = {0: float(r["dL_dmu_s"]), 1: float(r["dL_dmu_r"]),
                    2: float(r["dL_de"])}
            vals.append(float(r["L"]))
            tgts.append(op.target)
            jac.append([full[i] for i in idxs])
        out[obs.name] = {"type": obs.type,
                         "parameters": [p.name for p in spec.parameters],
                         "value": vals, "target": tgts, "jacobian": jac}
    return out


# ===========================================================================
# mbd family (D-line #4, v0) — static-sinkage given-contact-set adjoint backend
#
# v0 = kn axis only, SIGN-anchored: d(sinkage)/d(kn) < 0 confirmed four ways
# (reduced-1-DOF IFT, full-adjoint sign, Bekker physics, D's production golden).
# NOT FD-double-blind — D's forward equilibrium is marginal (creeps), so the
# common-mode FD is compromised; the anchor is physics + the production golden
# sign, weaker than families ①②③.  Magnitude + mu/mu_r cone axes are deferred
# (granular-J regularization + D's equilibrium fix; see tasks/D_review_*).
# ===========================================================================

def _mbd_adjoint_grad_fn():
    """Import the given-contact-set static-sinkage adjoint (in-package)."""
    from simtalks.adjoint.adjoint_mbd import mbd_sinkage_adjoint_grad
    return mbd_sinkage_adjoint_grad


def _mbd_ground(spec):
    from simtalks.multibody.diff.params import GroundParams
    sc = spec.terrain
    pvals = {p.target: p.init for p in spec.parameters}
    return GroundParams(kn=float(pvals.get("terrain_kn", sc.kn)),
                        mu=float(sc.mu), mu_r=float(sc.mu_r))


def _mbd_forward(spec) -> dict:
    grad_fn = _mbd_adjoint_grad_fn()        # the validated path also yields L (sinkage)
    out = {}
    for obs in spec.observables:
        vals, tgts = [], []
        for op in obs.operating_points:
            r = grad_fn(_mbd_ground(spec), device=spec.terrain.device)
            vals.append(float(r["L"]))
            tgts.append(op.target)
        out[obs.name] = {"type": obs.type, "value": vals, "target": tgts}
    return out


def _mbd_jacobian(spec) -> dict:
    grad_fn = _mbd_adjoint_grad_fn()
    idxs = spec.param_indices()             # v0: only {0: terrain_kn}
    out = {}
    for obs in spec.observables:
        vals, tgts, jac = [], [], []
        for op in obs.operating_points:
            r = grad_fn(_mbd_ground(spec), device=spec.terrain.device)
            full = {0: float(r["dsinkage_dkn"])}   # v0 reduced-1-DOF kn axis (NOT full_dL_dkn)
            vals.append(float(r["L"]))
            tgts.append(op.target)
            jac.append([full[i] for i in idxs])
        out[obs.name] = {"type": obs.type,
                         "parameters": [p.name for p in spec.parameters],
                         "value": vals, "target": tgts, "jacobian": jac}
    return out


# ===========================================================================
# public dispatchers (family-agnostic) — what the MCP tools call
# ===========================================================================

_FORWARD = {"fluidbed_excess_dp": None, "fem_deflection": _fem_forward,
            "dem_repose": _dem_forward, "mbd_sinkage": _mbd_forward}
_JACOBIAN = {"fluidbed_excess_dp": _fluidbed_jacobian, "fem_deflection": _fem_jacobian,
             "dem_repose": _dem_jacobian, "mbd_sinkage": _mbd_jacobian}


def evaluate_observables(spec: CalibrationSpec,
                         steady_tol: float = 1e-9,
                         max_steps: int = 12000,
                         check_every: int = 50) -> dict:
    """Forward model: predict each observable at each operating point (no
    gradients).  Dispatches on the observable family.  Returns
    {observable_name: {'type', <control>: [...], 'value': [...], 'target': [...]}}."""
    fam = spec.family()
    if fam == "fluidbed_excess_dp":
        return _fluidbed_forward(spec, steady_tol, max_steps, check_every)
    return _FORWARD[fam](spec)


def compute_jacobian(spec: CalibrationSpec) -> dict:
    """Exact dObservable/dParameter at the current parameter values, via the
    family's fixed-point adjoint (no finite differencing).  Returns
    {observable_name: {'type','parameters',<control>,'value','target','jacobian'}}
    where jacobian[i] is the gradient row at operating point i, ordered by the
    declared parameters."""
    return _JACOBIAN[spec.family()](spec)


# ===========================================================================
# calibration backend (G2/D3) — declarative scene -> fitted parameters
#
# Gradient-driven Gauss-Newton on the adjoint Jacobian (case4b_invert logic,
# generalised to read parameters/observables/targets from the spec; family-
# agnostic).  Column scaling by parameter magnitude conditions JᵀJ when the
# unknowns span orders of magnitude (viscous ~150 vs inertial ~1.75; E ~1e7).
# ===========================================================================

def run_calibration(spec: CalibrationSpec, verbose: bool = False) -> dict:
    """Fit the unknown parameters to the measured targets by damped
    (Levenberg-Marquardt) Gauss-Newton over the adjoint Jacobian, with box
    projection.  Every operating point must carry a `target`.  Returns
    {parameters, fitted, converged, iterations, residual_norm, history}.

    Why LM and not pure GN: the well-conditioned smooth families (fluidbed,
    fem) have exact O(1)-conditioned gradients and converge in ~1 step — there
    plain GN is fine and LM reduces to it (lambda -> floor).  But the dem_repose
    family's gradient is SIGN-stable yet MAGNITUDE-attenuated (~0.2-0.9x FD, the
    60%-window/ensemble bias): pure GN divides by a too-small slope and
    overshoots (observed mu_r 0.32 -> -0.31 -> singular JᵀJ).  LM damping is the
    trust region that tames the attenuated/noisy gradient; the box projection
    keeps theta inside its declared [lower, upper]; together they make the
    closed loop robust across all four families."""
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
    lo = np.array([p.lower if p.lower is not None else -np.inf
                   for p in spec.parameters], float)
    hi = np.array([p.upper if p.upper is not None else np.inf
                   for p in spec.parameters], float)

    def _eval(th):
        """Residual vector r, Jacobian J and |r| at parameter vector th."""
        for p, val in zip(work.parameters, th):
            p.init = float(val)
        res = compute_jacobian(work)
        rows, resid = [], []
        for obs in spec.observables:
            d = res[obs.name]
            for k, op in enumerate(obs.operating_points):
                rows.append(d["jacobian"][k])
                resid.append(d["value"][k] - op.target)
        return np.array(rows, float), np.array(resid, float), \
            float(np.linalg.norm(resid))

    J, r, rn = _eval(theta)
    lam = 1e-3                                     # LM damping on the scaled system
    history, converged = [], False

    for it in range(spec.max_iters):
        history.append({"iter": it, "theta": theta.tolist(),
                        "residual_norm": rn, "lambda": lam})
        if verbose:
            print(f"  iter {it}: θ={theta.tolist()}  |r|={rn:.3e}  λ={lam:.1e}")
        if rn < spec.tol:
            converged = True
            break
        Js = J * ref                              # dr/d(θ/ref): columns O(1)
        A, g = Js.T @ Js, Js.T @ r
        # LM trust region: damp, step, project to bounds, accept iff |r| drops;
        # reject -> damp harder and retry (also guarantees A+λI is invertible).
        accepted = False
        for _try in range(10):
            step = np.linalg.solve(A + lam * np.eye(nθ), -g)
            theta_try = np.clip(theta + ref * step, lo, hi)
            J_t, r_t, rn_t = _eval(theta_try)
            if rn_t < rn:
                theta, J, r, rn = theta_try, J_t, r_t, rn_t
                lam = max(lam * 0.5, 1e-7)
                accepted = True
                break
            lam = min(lam * 4.0, 1e8)
        if not accepted:                          # no descent direction here
            break

    return {"parameters": [p.name for p in spec.parameters],
            "targets": [p.target for p in spec.parameters],
            "fitted": theta.tolist(),
            "converged": converged,
            "iterations": len(history),
            "residual_norm": history[-1]["residual_norm"],
            "history": history}
