# E-brief — Family #4: MBD Terramechanics Calibration (`mbd_traction` / `mbd_sinkage`)

> Wire a fixed-point **given-contact-set** adjoint for the DEM-MBD single-wheel
> case (D's case3) into the G-line, so `compute_gradient` / `run_calibration`
> reverse-solve terrain/contact parameters from macroscopic wheel observations
> (traction-vs-slip slope, sinkage-vs-load). **Zero framework change** — plugs in
> through the registries A added in D3 (`simtalks/calibration.py`). This brief is
> self-contained; read it cold.

## 0. TL;DR of the pattern reuse

This family is **D2 transplanted to DEM-MBD contact**. The contact
differentiability is the SAME *given-contact-set / frozen-contact-load*
common-mode pattern as D-line D2 (`loop_dfem/spec/D2_preresearch.md` §2/§7 +
`loop_dfem/work/adjoint_fem_d2.py` `build_frozen_load`). The smooth scaffold to
copy is the case4b / D1 fixed-point adjoint (`loop/work/adjoint_steady.py`
BiCGStab, `loop_dfem/work/adjoint_fem.py` symmetric-K CG). E's own DEM-contact
diff playbook governs the contact-force side: dissipative-phase window (E-14),
soft Coulomb / EPSD clamp q=8, `MD_TH3_FLOOR`, √δ `DELTA_FLOOR=1e-3·R`, FD
spot-check discipline (`git show feat/diff:docs/diff_feasibility.md`).

---

## 1. S1 DEPENDENCY — what D MUST expose first (CURRENTLY NOT LANDED)

**Status (checked 2026-06-13): D's MBD-diff S1-prep is NOT in main and NOT on
`feat/mbd`.** `feat/mbd` (commits `56484dc`/`4fb2483`/`7d6371e`, merged main at
`6b9c85c`) carries only the **forward** terramechanics rig + GPU V&V — no diff
layer:
- forward rig: `scripts/showcase/wheel_rig.py` (`build_rig`, `run_rig`,
  `lug_sinkage`), driver `scripts/showcase/case3_wheel.py`
  (`phase_statics` = sinkage-vs-load, `phase_sweep` = drawbar-vs-slip).
- it steps the **production** `DemSim.step` (the in-place, non-differentiable
  path — E-1/E-2/E-3/E-4 in the playbook). There is **no `simtalks/mbd/mbd_diff.py`**,
  no terrain/contact param leaf, no traction/sinkage diff forward, no Codex FD golden.
- `git grep mbd_diff` → empty everywhere. `git log main..feat/mbd` → 3 forward commits only.

**D must deliver an S1-prep that mirrors the two landed S1 templates:**
- `simtalks/dem_diff.py` on main — the closest precedent: a fp64 differentiable
  DEM contact forward with a `params` leaf `theta=(mu_s, mu_r, e)` as a settable
  `wp.array` READ in-kernel (`tests/test_dem_diff.py:36-52`: `dem.params.requires_grad`,
  `dem.set_params(...)`, leaf flows into the observable). Also exposes
  `dem_forward`, `dem_forward_ensemble`, `dem_scene`.
- `simtalks/solid/fem_diff.py` on main — D1/D2 template: `params` leaf `[E, nu]`
  read by `_diff_internal_force` (`fem_diff.py:54-67,198`), `set_params`,
  `fem_forward(scene, theta)`, `d1_scene(...)`, exposed `step()` for the
  state-VJP.

**Concretely, D's MBD S1-prep (call it `simtalks/mbd/mbd_diff.py`) must expose:**
1. **Terrain/contact param leaf** — a fp64 `wp.array` `params` (`requires_grad`
   settable, read in-kernel, NEVER baked to Python float — playbook G-2/E-10).
   Candidate theta (start minimal, all interior-mode-safe under sustained
   contact): `terrain_kn` (normal stiffness, LINEAR `fn=kn·δ`), `terrain_mu`
   (Coulomb), `terrain_mu_r` (rolling resistance / EPSD). NB: today the
   single-material props live as `sim._tab` (`simtalks/sim.py:1215`, a `wp.array`
   already — the leaf hook is half-built), but the production `DemSim.step` path
   is non-differentiable; D's job is a fp64 diff forward that reads this leaf,
   like `dem_diff.py` does for `(mu_s, mu_r, e)`.
2. **Traction / sinkage observable forward** — a fp64, device-side-loss,
   diff-clean forward over the wheel-on-bed rig that returns, for one operating
   point: `DP` (drawbar pull = `<f_ext[wheel]·x>`, the steady mean over the
   dissipative window; cf `wheel_rig.run_rig` rec["fx"], `case3_wheel.phase_sweep`)
   and/or `z` (lug sinkage = `bed_top - (y_wheel - r_lug)`; cf `lug_sinkage`).
   The loss MUST be a smooth sum read into a `wp.array` on-device (playbook G-1/E-9);
   the host-readback steady-mean in the showcase is for diagnostics only.
   The control swept is **slip ratio i** (traction family) or **vertical load W**
   (sinkage family) — analogous to fluidbed `u_s` and fem `load`.
3. **Codex FD golden** — an independent central-FD `dDP/dtheta`, `dz/dtheta` at
   the frozen contact load, h_rel ∈ {1e-2,1e-3,1e-4}, on the SAME fp64 forward
   (mirror `tasks/codex_D0*` + B's ensemble FD `codex_Bdiff01`). Common-mode
   frozen load (see §3) makes load-fidelity errors cancel; the golden gates the
   theta-sensitivity only.

**If D has NOT landed S1 when E starts:** E is blocked on the real adjoint but
can (a) build the frozen-set extraction + adjoint *harness skeleton* against
`dem_diff.py`'s leaf API as a stand-in, (b) write the registry-plugin draft for
A, (c) implement the double-blind FD self-check rig. Do NOT fabricate the forward.

---

## 2. THE OBSERVABLES & PHYSICS ANCHOR

| family            | observable                          | swept control | physics anchor |
|-------------------|-------------------------------------|---------------|----------------|
| `mbd_traction`    | drawbar pull DP (or DP/W coeff)     | slip ratio i  | Wong traction-slip curve (towed→driving, saturating) |
| `mbd_sinkage`     | lug sinkage z below undisturbed bed | vertical load W | Bekker pressure-sinkage power law, n≈0.6–1.1 (sand) |

(case3 doc anchors: `docs/showcase_case3_wheel.md` §"对标锚 Bekker/Wong".)
For **calibration** the residual is `DP_pred(i; theta) - DP_meas(i)` over a slip
sweep (≥ nθ operating points for full rank — `run_calibration` enforces this).
The "traction-vs-slip slope" and "sinkage-vs-load" targets in the prompt are the
*shape* the fitted theta must reproduce, encoded as per-operating-point targets.

---

## 3. ADJOINT RECIPE — given-contact-set, frozen contact load (mirror D2)

**Why D2's verdict transfers (D2_preresearch §2/§7).** Under *sustained* wheel
contact at the steady/dissipative phase, the active contact set, the per-particle
closest-face routing, and stick/slip states are decided by geometry + DEM
material — they are locally constant w.r.t. the calibration theta when theta is a
*force-law coefficient read at a frozen set*. So the total derivative splits
`dL/dθ = dL/dθ|_frozen + Σ_{switching contacts}(load jump)·(crossing rate)`, and
the given-contact-set adjoint computes the first term exactly when no contact is
at the δ=0 / cone-edge / fn=0 boundary (D2_preresearch §2 "exact condition").

**Recipe (step by step, mirroring `adjoint_fem_d2.py`):**
1. **Settle / run to the dissipative window** with the production coupled
   forward (`wheel_rig.run_rig`) to reach a representative quasi-steady state
   x* over E-14's dissipative-phase window (NOT through the chaotic impact /
   acute-avalanche phase — playbook G-7/E-14; pathwise grads there are
   sign-wrong regardless of adjoint correctness).
2. **Freeze the contact set as a constant sparse map** at x*: active particle-
   wheel contacts (exclude grazing |δ| < a few fp ulp), the closest-face index +
   barycentric routing, and stick/slip state (needed because terrain_mu /
   terrain_mu_r ARE cone-axis params — unlike D2's θ=E which needed no
   stick/slip freeze; D2_preresearch §3 freeze recipe, caveat 1). This
   *triple-freeze* is **correctness-necessary here** (not just determinism)
   because the theta touches tangential/cone terms (D2_preresearch §7 caveat 4
   + §2 "θ=μ/kn漏项").
3. **Snapshot the frozen contact load** (the assembled reaction wrench at x*),
   cast fp32→fp64 once, detach. This is the `build_frozen_load` analog: the
   production coupler/`DemSim` is fp32 and used ONLY to produce the load; the
   adjoint forward is a FRESH fp64 diff forward fed this constant load + the
   terrain param leaf (`adjoint_fem_d2.py:61-133`).
4. **Fixed-point adjoint on the frozen-contact diff forward.** Choose the
   operator by symmetry, like the D-line did:
   - if the reduced equilibrium operator is symmetric (quasi-static normal-
     dominated sinkage) → CG + dot-product self-check `<Kv,w>=<v,Kw>` (mirror
     `adjoint_fem.py` `cg` + `sym_rel`).
   - if the linearized contact-MBD step operator is non-symmetric (traction with
     tangential coupling, frozen but asymmetric) → BiCGStab matrix-free, mirror
     `adjoint_steady.py:70 bicgstab` + `steady_adjoint_grad`. Default to
     **BiCGStab** for `mbd_traction` (case4b precedent), CG for `mbd_sinkage` if
     you can show the frozen normal operator is SPD.
   Then `dL/dθ = -λᵀ ∂f_int/∂θ` via a θ-VJP that tapes ONLY the frozen-contact
   force assembly reading the param leaf (NOT the production step) — the D1/D2
   K-VJP discipline (`adjoint_fem.py:_make_adjoint`, fresh buffers + `grad.zero_()`
   every matvec, playbook G-8).
5. **Contact-force differentiability hygiene** (playbook): soft Coulomb cone +
   EPSD clamp with q=8 smoothing on the frozen tangential terms; `MD_TH3_FLOOR`
   if MD stick-fraction is live; √δ → `max(δ, DELTA_FLOOR=1e-3·R)` on any
   fractional-power-of-state factor (E-13 / §2.1: floor only the p<1 trigger
   term, keep linear/integer-power factors exact). Prefer MODEL_LINEAR first to
   isolate the cone kink from the Hertz √δ kink (D2_preresearch §5 #3).

---

## 4. DOUBLE-BLIND GATE (Codex FD golden, common-mode frozen load)

Mirror D2-G2..G6 (`D2_preresearch §6`) and D1's `_check_against_golden`:

| gate | criterion |
|------|-----------|
| **G1 self-consistency** | if CG path: dot-product `<Kv,w>=<v,Kw>` rel < 1e-10 (fp64, proves operator is the assembly K, not the leapfrog J). Note (D2 caveat 2): G1 does NOT validate the θ-path/freeze — don't let it substitute for G2/G4/G6. |
| **G2 golden** | adjoint `dDP/dθ` (and `dz/dθ`) vs Codex central FD on the SAME frozen fp64 load, **rel < 1e-3**, h_rel ∈ {1e-2,1e-3,1e-4} with adjacent rtol < 1e-2. Common-mode: any error in the frozen load value (its fp32 origin, mis-routing) shifts L but cancels in the θ-sensitivity (D2 docstring §COMMON-MODE) — so 1e-3 is the fp64 solver/conditioning floor, NOT fp32 noise, **provided the adjoint forward is fp64** (caveat 3). |
| **G3 secondary axis** | a cross-check axis (e.g. `dDP/d(terrain_kn)` LINEAR) vs FD rel < 1e-3; and an FEM-style cheap self-check if a linear-in-load observable exists. |
| **G4 freeze correctness** | every active contact interior: min|δ| > tol, cone margin `||T|−μ·fn| > tol`, fn > 0 > tol; FD step < min|δ| switch scale; **assert closest-face index consistent** between the two mesh queries (freeze-time correctness, NOT cosmetic — D2 caveat 5: face mismatch silently mis-routes the constant load). |
| **G5 boundary doc** | a marginal scenario (contact at δ≈0 under a load that opens/closes it across a slip step) MUST visibly break the frozen adjoint (FD vs adjoint O(1) mismatch), proving G4 necessary; docstring declares triple-freeze a documented modeling choice. |
| **G6 path purity** | assert: coupling is one-way for the frozen load OR the load is detached-constant; θ = terrain param leaf only; f_ext = detached fp64 const; adjoint runs the fp64 diff forward (NOT production fp32 `DemSim`/coupler); NEVER FD through the fp32 forward (playbook accuracy rule). |
| **Window gate** | the gradient window lies in the dissipative/contracting phase (E-14); report the window's Lyapunov sanity (e.g. forward bitwise determinism + monotone loss settling) as the playbook does for repose-angle PoC-2. |

Self-checks beyond the golden: forward bitwise determinism (cf
`test_dem_diff.py:test_forward_bitwise_deterministic`); param-leaf-flows-into-
observable smoke (each theta component perturbation moves DP/z, sign as expected).

---

## 5. REGISTRY PLUGIN A WILL ADD (`simtalks/calibration.py`)

Exactly four registry edits + one Scene + dispatch entries, mirroring how
`fem_deflection` plugged in at D3 (`calibration.py:35-49,409-410` and the
`SolidScene` + `_fem_forward`/`_fem_jacobian` precedent):

```python
# PARAM_REGISTRY: terrain/contact targets -> (family, local theta index)
PARAM_REGISTRY = {
    ...,
    "terrain_kn":   ("mbd_traction", 0),   # LINEAR normal stiffness
    "terrain_mu":   ("mbd_traction", 1),   # Coulomb friction
    "terrain_mu_r": ("mbd_traction", 2),   # rolling resistance / EPSD
    # sinkage family shares the same theta leaf, different observable:
    "terrain_kn_z": ("mbd_sinkage", 0),    # (or reuse terrain_kn under mbd_sinkage)
}

# OBSERVABLE_TYPES
OBSERVABLE_TYPES = {
    ...,
    "mbd_traction": "steady drawbar pull DP = <f_ext[wheel].x> over a slip sweep [N]",
    "mbd_sinkage":  "lug sinkage below the undisturbed bed surface vs vertical load [m]",
}

# FAMILY_SCENE
FAMILY_SCENE = {..., "mbd_traction": "terrain", "mbd_sinkage": "terrain"}
```

Plus a `TerrainScene(BaseModel)` (sibling of `FluidbedScene`/`SolidScene`) holding
the wheel+bed primitives that reproduce D's case3 rig deterministically: grain
radius `r_p`, density `rho`, box geometry, `bed_top`, `wheel_radius`,
`wheel_width`, `n_grousers`, `grouser_h`, masses, `dt`, `device`, and an initial
`terrain_kn/mu/mu_r` (overridden by params) — with a `scene_dict(slip | load)`
builder that calls D's `mbd_diff` forward (mirror `SolidScene.scene_dict(load)`
→ `fem_diff.d1_scene`). `OperatingPoint` gains a `slip: Optional[float]` control
(alongside the existing `u_s`/`load`); `CalibrationSpec` gains `terrain:
Optional[TerrainScene]`. Dispatch: add `mbd_traction`/`mbd_sinkage` to `_FORWARD`
and `_JACOBIAN` (`calibration.py:409-410`) → `_mbd_forward` / `_mbd_jacobian`
that import D's `mbd_diff` forward and E's adjoint via a lazy `sys.path` import
of `loop_dfem/work` (mirror `_fem_adjoint_grad_fn`, `calibration.py:349-357`).
The validated-geometry guard (`_require_validated_geometry`) pattern applies if
the adjoint is wired to one validated rig configuration first.

A owns these edits (architecture/merge-gating role) — E delivers the adjoint
backend + forward dispatch functions + the golden; A registers them. Anything
unregistered fails loudly (`calibration.py` validators), never silently.

---

## 6. RISKS

- **R1 — D's S1 not landed (HIGH, current state).** No `mbd_diff.py` anywhere;
  feat/mbd is forward-only. E is blocked on the true adjoint until D exposes the
  terrain leaf + traction/sinkage diff forward + golden. Mitigation: build harness
  + registry draft against the `dem_diff.py` leaf API as stand-in; do not fabricate.
- **R2 — Bekker/Wong sign sanity (HIGH).** dDP/d(terrain_mu) > 0 (more friction →
  more thrust, in the driving regime), dz/d(terrain_kn) < 0 (stiffer bed → less
  sinkage). Gate the adjoint sign against these monotonicities like D1 gates
  `dL/dE < 0`; a sign flip means a frozen-set leak or a windowed pathwise error
  (playbook PoC-1 case B: discontinuous force law → tape sign opposite to physics).
- **R3 — contact-set changes under slip (HIGH, the central modeling risk).**
  Higher slip churns the active set / stick↔slip far more than D2's quasi-static
  FEM load. The frozen-set assumption only holds at the dissipative-window steady
  x* with interior contacts; G4 + G5 are load-bearing here, and the traction
  family is intrinsically closer to the cone edge than sinkage. Start with the
  lowest-slip operating point and MODEL_LINEAR; document the marginal-slip
  breakdown (G5).
- **R4 — fp32 seam / path purity (MED).** Same as D2: the production coupler +
  `DemSim` are fp32 and bake material to Python float in places — must NOT be
  differentiated. Confirm the adjoint forward is fp64 reading the leaf before
  reporting any 1e-3 (D2 caveat 3). G6 guards this.
- **R5 — chaotic-window contamination (MED).** Wheel impact / lug-bite avalanches
  are positive-Lyapunov; a gradient window that straddles them is sign-unreliable
  (E-14). Restrict to the dissipative phase; report window determinism.
- **R6 — Hertz √δ vs LINEAR (LOW/MED).** If terrain uses Hertz, the √δ kt term
  needs `DELTA_FLOOR` (E-13); do NOT expose `terrain_kn` under Hertz (the
  stiffness axis becomes E*/e_star, D2_preresearch §3). Prefer LINEAR for v0.
