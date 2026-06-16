# Explicit-dynamics impact solver — plan (MPM)

> New direction (Rui, 2026-06-15): a real high-speed-impact solver — projectile
> penetration into continuous media (rod into soil/concrete/metal): large
> deformation, high strain rate, failure/fragmentation, contact. Not "good enough
> for DEM coupling" — a credible penetration capability. No rush; conceive → plan
> → start. Conceived with Codex (cross-model); this is the plan + Phase-0 scaffold.

## Method: MPM (Material Point Method)

**Explicit APIC/MLS-MPM + multi-material grid contact + damage material points.**
Rationale (vs alternatives):

| method | verdict |
|---|---|
| **MPM** | **chosen.** Material points carry history + failure; background grid handles large deformation + contact; no mesh tangling; P2G/G2P maps cleanly onto Warp. Soil/concrete/metal constitutive paths exist. |
| UL-FEM + element erosion | mature (LS-DYNA) but mesh distortion / erosion mass-energy loss / fragment contact / remeshing fight the Warp model. Keep as a *projectile/benchmark/reference* path, not the target主线. |
| SPH | GPU/particle-friendly, natural fracture, but tensile instability + boundary/contact noise + artificial-viscosity tuning make "credible penetration" hard to defend. |
| peridynamics | natural cracks but nonlocal cost + horizon calibration + boundary effects — research-y, not worth it for the engineering main line. |

## Reuse vs new (fits SimTalks)

**Reuse:** Warp kernel style (`sim.py`, `simtalks/solid/fem_explicit.py` — already has
explicit CFL / atomic-free gather / V&V conventions); particle data model
(`x/v/m/mat/flags` arrays → H5/VTK I/O); `wp.Mesh` closest-point + material pair
tables (for a rigid projectile collider); FEM Lamé/diagnostics; the declarative
Scene/agent-native posture (a future `ImpactScene`).
**New:** P2G/G2P transfer + background grid + multi-material grid contact;
finite-strain history (`F`, `Fe/Fp`, `J`, `eqps`, `damage`, stress); high-rate
plasticity/failure (Johnson-Cook / Drucker-Prager cap / tensile cutoff);
damage-driven material separation (not FEM erosion).

## Phased plan (each phase machine-checkable)

- **Phase 0 — verifiable MVP ✅ DONE** (`mpm_impact.py` + `tests/test_mpm_impact.py`,
  7 tests). Explicit MLS-MPM (APIC, quadratic B-spline, Neo-Hookean) in Warp.
  Gates passing: (1) uniform-translation **momentum conservation** (rel drift
  ~6e-8); (2) **elastic wave speed** `c=sqrt((λ+2μ)/ρ)` — with ν=0 (decouples
  lateral confinement → equals bar wave sqrt(E/ρ)) measured within ~2%; (3)
  single-point **J2 radial return** vs NumPy golden. Cross-model reviewed by Codex.
- **Phase 1 — Taylor bar impact.** Rigid wall + metal bar, J2/Johnson-Cook. Gates:
  final length / mushroom radius vs literature golden; plastic work > 0; mass
  conservation; grid convergence.
- **Phase 2 — 2D/axisym rigid projectile penetration** into elastoplastic /
  Drucker-Prager target. Gates: penetration depth-time, residual velocity, impulse
  balance, energy partition (vs stored benchmark — no pretend analytic accuracy).
- **Phase 3 — 3D penetration** (rod into soil/concrete/metal), damage + failed-
  material separation. Gates: penetration depth, crater diameter, residual v, mass
  conservation, grid-refinement trend.
- **Phase 4 — deformable projectile + fragments** (projectile as a 2nd MPM body,
  multi-material contact). Failed points may later convert to DEM fragments — not
  before this phase.

## Hard parts / risks

Single-grid-velocity numerically welds bodies (real penetration needs multi-field
contact); damage softening is grid-dependent (needs characteristic length /
regularization); JC/concrete params are highly material/experiment-specific (no
engineering claims on defaults); cell-crossing noise (APIC/GIMP/CPDI are the
stability upgrades); high sound speed compresses dt (subcycling / sparse grid);
MPM "fracture" is damaged points / free surfaces first, not clean crack faces;
differentiability holds for transfer + smooth constitutive, NOT through
contact/failure (local AD tool only).

## Execution

Autonomous-backlog style ([[project_autonomous_backlog]]): Claude worker ∥ Codex
verifier, branch `auto/12-mpm-impact` + packet, gate = the numerical checks above,
never auto-merge. Phase 0 is the first focused loop session.
