# E brief — Family #3: DEM contact-parameter calibration adjoint (G-line)

**Goal.** Wire a fixed-point / pathwise adjoint through B's DEM contact forward
so the G-line gains a third observable family `dem_repose`, exactly the way D3
added `fem_deflection`. Zero framework change: A registers the family
(observable type + parameter targets + Scene + dispatch backends); E delivers
the adjoint backend the dispatcher calls. This brief is self-contained — read
the cited files and execute cold.

---

## 0. Status: S1-prep IS in main (B, overnight)

The forward + parameter leaf + observable are merged on `main` (commit `4b937b3`,
also on `feat/particle`). You do NOT need feat/particle; build against `main`.

Module: `simtalks/dem_diff.py`.

- **Parameter leaf** (one calibratable `wp.array`, read in-kernel — the thing
  that makes an adjoint possible): `DiffDemForward.params` =
  `wp.array([mu_s, mu_r, e], dtype=float, requires_grad=...)`,
  `simtalks/dem_diff.py:458-460`. Layout indices `I_MU_S, I_MU_R, I_E = 0,1,2`
  (`:74`). It is read in BOTH force kernels: `pair_forces` reads
  `params[I_E]` (`:140`), `params[I_MU_S]` (`:155`), `params[I_MU_R]` (`:168`);
  `plane_integrate` reads the same (`:202, :232, :243`). Restitution `e` enters
  via the smooth in-kernel map `beta_from_e` (`:81-88`) — so `d(obs)/de` flows
  once you tape. Nothing is a Python float inside the kernel (test asserts this,
  `tests/test_dem_diff.py:36-45`).
- **Observable forward** (deterministic scalar, device-side): three observables
  on `DiffDemForward` — `observable_repose()` (moment-cone repose angle [rad],
  `:527-543`, the STRONG-signal default), `observable_coordination()` (smooth Z,
  `:517-525`), `observable_packing()` (`:545-552`). The convenience entry the
  golden/adjoint share is `dem_forward(scene, theta, observable=...)` →
  `{"L","info","dem"}` (`:590-610`), and `dem_scene(kind, scale, seed)` builds
  the canonical scene (`:558-584`). `step(s)` is double-buffered (write s+1,
  `:489-503`), pair set frozen per `K_REBUILD=10` segment via `_PairTable`
  (`:317-352`) — exactly the tape-ready / given-pair-set structure D1/D2 needed.
- **Ensemble FD golden** (Codex double-blind): `loop_agent/work/bdiff_fd_golden.py`
  → `loop_agent/work/bdiff_fd_golden.json`. Central FD of the *ensemble* observable
  over seeds (42,7,123,2024), 3 step sizes, reports richardson + spread + sign.

**B's KEY finding (read the module docstring `simtalks/dem_diff.py:13-37` and
`tests/test_dem_diff.py:69-95`):** a single settled granular config is CHAOTIC
in theta (finding E-14). Consequences that shape this whole brief:
1. the clean *per-trajectory* gradient is the autodiff adjoint along ONE
   soft-capped trajectory (your S2) — no microstructure resampling;
2. any FD golden MUST be ensemble-averaged (multi-seed) to cancel chaos;
3. the observable must use a FIXED estimator (moment-cone repose is fixed in
   `finalize_alpha`, `:298-305`).
   **Reality check from the merged golden** (`bdiff_fd_golden.json`): even with a
   4-seed ensemble the per-parameter `spread` is 0.47–0.66 (i.e. ±50–65% across
   step sizes). Signs are rock-stable (mu_s +, mu_r +, e −); magnitudes are not.
   This directly sets the gate tolerance (see §3) — do NOT expect rel<1e-3 like
   D1/D2; that is a fp64-solver-floor regime that does NOT exist here.

---

## 1. Adjoint recipe (what to build, grounded in the existing pattern)

### 1a. Pick the backend pattern: pathwise tBPTT adjoint, NOT steady fixed-point

The two registered backends are **steady fixed-point** adjoints:
`adjoint_steady.steady_adjoint_grad` (case4b, BiCGStab on `(I−J^T)`,
`loop/work/adjoint_steady.py:225-245`) and `adjoint_fem.fem_adjoint_grad` (D1/D2,
symmetric-K CG on `K`, `loop_dfem/work/adjoint_fem.py:125-166`). Both solve a
*linear* adjoint system at a converged rest state x* because the forward reaches
a true static equilibrium with a symmetric/known Jacobian.

**The DEM heap does not fit that mold.** A gravity-driven avalanche is a
*trajectory* through a chaotic transient, not a smooth fixed point with a
tractable `(I−J^T)`. The proven recipe for it is case4a / E-PoC-2: a **windowed
pathwise reverse-mode adjoint** (`wp.Tape` over the dissipative tail), exactly
what `scripts/showcase/_repose_sim.py:run_repose(..., grad_of="alpha",
tape_window=W)` already does (`:410-514`). So Family #3's backend is a NEW
module, structurally like `_repose_sim.run_repose`'s backward, NOT a copy of
adjoint_steady/adjoint_fem. Name it to match the family convention, e.g.
`loop_agent/work/adjoint_dem.py` with entry `dem_adjoint_grad(scene, theta)`
returning a D1-shaped dict `{"dL_dmu_s","dL_dmu_r","dL_de","L", ...selfchecks}`.

### 1b. The E-14 playbook (your own, from feat/diff `docs/diff_feasibility.md`)

`git show feat/diff:docs/diff_feasibility.md` §5 (PoC-2) is the validated recipe.
Apply verbatim — B's `DiffDemForward` was built to honor every hook:

- **Dissipative-phase tape window (E-14, G-7).** Do NOT tape the full trajectory.
  Run `steps − W` steps forward un-taped, then `wp.Tape()` only the last `W`
  steps + the observable launch. PoC-2 window sweep (diff_feasibility §5 Gate C):
  ratio-to-FD = +0.02/+0.08/+0.24/**+0.50**/+5.3/**−249** at 12/25/40/**60**/80/100%.
  Both ends are pathological (signal-starved short / chaos-amplified long).
  **Use W = 0.60·steps** as case4a does (`case4a_calibrate.py:83`,
  `TAPE_FRAC=0.6` in `_repose_sim.py:50`). The window is a correctness selector,
  not a memory trick.
- **Soft Coulomb/EPSD clamp q=8 (G-4).** Already in B's kernels: `cap_scale(mag,
  cap, q)` (`dem_diff.py:91-107`), the overflow-stable smooth-min
  `(1+t^q)^(−1/q)` applied to tangential (`:155`) and rolling (`:168`) caps;
  `SOFT_Q=8.0` (`:70`). PoC-2 Gate C: q=8 restores gradient magnitude to ~0.92×
  the FD envelope with ≤0.05° physical bias (q=4 already drifts 1.8°). Keep q=8.
- **√δ FLOOR (E-13, G-4 corollary).** `DELTA_FLOOR=1e-3·R` already floors the
  bare-scalar overlap in kt/damping (`:147, :149, :213-214, :224, :226`); this is
  the per-event-necessary floor (diff_feasibility §2.1). Do NOT remove it; do NOT
  floor the elastic δ^1.5 term (it's naturally bounded). It is the difference
  between a bounded adjoint and a δ^(−1/2) spike.
- **Multiplicative spring projection, not force-reconstruction (E-12, G-6).**
  B already writes the history update as `xi_new = xi*sc` / `th_new = th*scr`
  (`:158/:170`, `:234/:245`) — the adjoint-benign form. The pathological
  `xi=-ft/kt` form (1/kt² blow-up) is absent. Nothing to do; just don't
  "improve" it.
- **given-pair-set / frozen topology (E-3/E-4, the contact-discontinuity
  handle).** Pair membership is the discrete `_PairTable` held fixed across each
  `K_REBUILD=10` segment (`:317-352`, docstring `:319-321`). The adjoint
  differentiates *within* the given pair set — same philosophy as D2's
  given-contact-set (`loop_dfem/spec/D2_preresearch.md` §2). You do NOT need a
  face-freeze module (D2's from-scratch risk): there are no FEM mesh faces here,
  the contacts are sphere-sphere + analytic plane/wall, and the pair set is
  already a frozen-per-segment integer table the tape never differentiates. This
  is the cheaper end of the contact-discontinuity problem.
- **Explicit grad hygiene on workspace reuse (G-8).** `_repose_sim.Workspace.reset`
  zeros ALL `requires_grad` arrays' `.grad` before each run (`:399-407`); the
  fixed-point backends do the same (`adjoint_steady.py:161-164`,
  `adjoint_fem.py:81-82`). `DiffDemForward` allocates fresh arrays per instance
  (`:447-460`) so a fresh instance per theta-eval is the clean path; if you reuse,
  zero every `.grad` first.

### 1c. Tape-readiness gap to close

B's `DiffDemForward.step()` is double-buffered and reads the params leaf, BUT it
was delivered for the FORWARD + FD golden, so `requires_grad` defaults False and
there is no backward driver. Your S2 work:
1. Allocate `DiffDemForward(..., requires_grad=True)` (the flag threads into all
   state arrays + the params leaf, `:446-460`).
2. Run `steps−W` un-taped via `step(s)`; then tape the last W `step(s)` calls +
   the chosen observable launch (mirror `_repose_sim.run_repose:475-485`).
   Caveat: `step()` calls `_rebuild(s)` every K_REBUILD which does a host
   readback (`self.x.numpy()[s]`, `:476`) — that is fine *between* taped launches
   (it only rebuilds the integer pair table, not a differentiated quantity), but
   keep it OUTSIDE the `with tape:` force/integrate launches just as PoC-2 does
   (rebuild is called at segment start, the launches are taped). Confirm the
   margin assertion (`:480-483`) still holds in the windowed run.
3. `tape.backward(loss=<observable wp.array>)`; read `dem.params.grad.numpy()` →
   `[dL/dmu_s, dL/dmu_r, dL/de]`. The repose observable currently returns a host
   float via `.numpy()[0]` (`:543`); for the tape you need the loss to terminate
   in a `wp.array` you can pass to `tape.backward(loss=...)` — `finalize_alpha`
   already writes `alpha_out[0]` device-side (`:298-305`), so backward off that
   array (do NOT read `.numpy()` inside the tape — G-1).

### 1d. Which observable is most differentiable

**Default = `repose` (moment-cone).** B's honest finding (`dem_diff.py:13-28`):
repose is "definition-sensitive" but has STRONG theta-signal, so its windowed
gradient is clean; Z and phi are "definition-robust but WEAK-signal" → their
single-config gradient is microstructure noise. The strong signal is what makes
the adjoint usable. case4a calibrated mu_r off exactly this observable
(`case4a_calibrate.py`), and the test pins it physical (`test_dem_diff.py:59-66`,
~24°±12°). Wire `dem_repose` first; leave Z/phi as documented weak-signal
alternatives (do NOT register them until/unless a use-case needs them).

---

## 2. Registry plugin (A adds — stated here so the backend matches the seam)

A will add to `simtalks/calibration.py`, mirroring the `fem_deflection` D3 wiring
(`calibration.py:38-39, 46, 49, 118-138, 349-402, 409-410`):

```python
# PARAM_REGISTRY (calibration.py:35) — three contact-parameter targets
"sliding_friction":  ("dem_repose", 0),   # dem_diff params[0] = mu_s
"rolling_friction":  ("dem_repose", 1),   # dem_diff params[1] = mu_r
"restitution":       ("dem_repose", 2),   # dem_diff params[2] = e

# OBSERVABLE_TYPES (calibration.py:43)
"dem_repose": "static-heap angle of repose [rad], moment-cone estimator",

# FAMILY_SCENE (calibration.py:49)
"dem_repose": "particle",

# new Scene block (mirror SolidScene, calibration.py:118) — wraps dem_scene
class ParticleContactScene(BaseModel):
    kind:  Literal["heap"] = "heap"          # repose family fixes heap
    scale: Literal["tiny","full"] = "tiny"
    seed:  int = 42                          # single-trajectory adjoint seed
    ensemble_seeds: List[int] = [42,7,123,2024]   # for the FD gate / robustness
    device: Literal["cpu","cuda"] = "cpu"
    def scene_dict(self) -> dict:
        from simtalks.dem_diff import dem_scene
        return dem_scene(self.kind, self.scale, seed=self.seed)

# CalibrationSpec gets: particle: Optional[ParticleContactScene] = None
# OperatingPoint already has `target`; the swept control for repose is the
#   scene itself (no per-point control) — a single operating point per observable
#   carrying the measured repose target. (Unlike fluidbed u_s / fem load, the
#   repose family has NO continuous sweep control; A: either add an optional
#   `seed`/`scale` control on OperatingPoint, or treat one op-point = one target
#   angle on the default scene. Flag for A.)

# dispatchers (calibration.py:409-410): both NON-None now
_FORWARD  = {..., "dem_repose": _dem_forward}
_JACOBIAN = {..., "dem_repose": _dem_jacobian}
```

`_dem_forward` / `_dem_jacobian` (A writes, calling YOUR backend — mirror
`_fem_forward`/`_fem_jacobian` `:368-402`): build theta `(mu_s, mu_r, e)` from
the spec params over the scene defaults, call `dem_forward` for the value and
`dem_adjoint_grad` for the jacobian row, slice by `spec.param_indices()`.
**Geometry guard (mirror fluidbed `_require_validated_geometry`,
`calibration.py:272-287`):** the windowed-adjoint recipe is validated at the
tiny-heap config; gate other scales/kinds with a `NotImplementedError` so
`compute_gradient` degrades to `{"error": ...}` (mcp_server.py:170-173) rather
than returning an unvalidated gradient. The forward `evaluate_observables` may run
at any scene; the adjoint is the guarded surface.

---

## 3. Acceptance gate (D-family style, double-blind vs Codex)

D1/D2 gate adjoint vs Codex central-FD at rel<1e-3 because both run fp64 at a
true rest state (`adjoint_fem.py:203`, `adjoint_fem_d2.py:194`). **That regime
does NOT exist for the chaotic DEM heap.** Design the gate to B's reality:

**G-D3.1 — forward determinism.** Double-run `dem_forward` bitwise-identical
(already gated, `test_dem_diff.py:23-33`). Re-assert in the family gate.

**G-D3.2 — sign agreement (PRIMARY).** Adjoint `(dL/dmu_s, dL/dmu_r, dL/de)`
signs == the ensemble-FD golden signs `(+, +, −)` (`bdiff_fd_golden.json`,
`test_dem_diff.py:91-93`). Signs are the stable invariant; this is the load-
bearing check. Adjoint computed on the SAME single seed used for the golden's
per-seed members, then assert the ENSEMBLE-mean adjoint sign matches.

**G-D3.3 — ensemble magnitude band (SECONDARY, loose).** Ensemble-mean adjoint
(average the windowed pathwise gradient over `ensemble_seeds` — chaos cancels in
the mean exactly as it does for FD) vs golden richardson, **rel < golden spread**
(0.47–0.66 in `bdiff_fd_golden.json`), i.e. agree to within the FD's OWN
multi-step-size scatter. Stating it relative to the measured spread is honest and
non-circular: you cannot beat the reference's own consistency. PoC-2's
ratio-to-FD at the 60% window was ~0.5–0.9 — that is the realistic band, NOT 1e-3.

**G-D3.4 — windowed-gradient self-checks (no FD).** (a) full-window tape vs 60%
window: confirm sign flip / blow-up at 100% (reproduces E-14, proves the window
is necessary — mirror D2-G5 "boundary documentation", `adjoint_fem_d2.py` /
D2_preresearch §6). (b) zero-signal check: at a theta where the observable is
insensitive, gradient → ~0 (PoC-1 Case A discipline). (c) NaN-free: assert all
three gradients finite (the √δ FLOOR / q=8 guarantee).

**G-D3.5 — closed loop (the demo).** `run_calibration` on a self-consistent
target (the angle the true mu_r generates) recovers it, mirroring case4a
(`case4a_calibrate.py:255` target, recovery to err<0.0003). This is the G-line
end-to-end proof and what makes the family worth registering.

**Codex double-blind protocol.** Codex does NOT read your adjoint; it only runs
`dem_forward_ensemble` to produce/refresh the golden (`bdiff_fd_golden.py` is
already that black-box). The golden is at `theta0=(0.5,0.4,0.5)`; gate your
adjoint at the same theta0. If 4-seed spread is too loose to be convincing,
raise `ensemble_seeds` (8–16 seeds) — cost is O(seeds) forwards, ~4min/4seeds on
CPU (`wall_s=233` for 19 calls), and tighter ensemble mean tightens G-D3.3.

---

## 4. Risks (ranked)

1. **Chaos / ensemble (HIGHEST).** Single-trajectory adjoint is clean per-path,
   but the *physical* sensitivity is an ensemble property; per-seed gradients
   scatter (PoC-2 Gate A: +0.5/+0.22/+7.5 across mu_r points; golden spread
   0.47–0.66). Mitigation: ensemble-mean the adjoint (it averages just like FD),
   gate on signs (G-D3.2) + a spread-relative band (G-D3.3), never a tight rel.
   This is physics, not a bug — fp64 will NOT fix it (diff_feasibility G-7).
2. **Window selection (HIGH).** Wrong W = wrong gradient (−249× at 100%, +0.02
   starved at 12%). Mitigation: fix W=0.6·steps (validated); add G-D3.4(a) to
   prove the choice; consider KE-adaptive windowing only as a documented future
   improvement (PoC-2 noted mu_r=0.05 needs a shorter window).
3. **Non-smooth observable / estimator sensitivity (MED).** Repose is
   definition-sensitive (case4a lesson). Mitigation: the moment-cone estimator is
   FIXED in-kernel (`finalize_alpha`), and the calibration target is generated by
   the SAME estimator (self-consistent) so estimator bias cancels — keep that
   discipline; do NOT swap estimators between target-generation and fitting.
4. **fp precision (MED).** B's kernels are fp32 (`DiffDemForward` allocates
   `dtype=float`/vec3 ≈ fp32, `:446-460`); D-line learned fp64 matters for
   adjoints (G-5, E-8). PoC-2 showed fp32 tape gradient noise is BELOW FD
   small-step noise at this scale, so fp32 is acceptable for the SIGN gate, but
   if G-D3.3 is marginal, expose an fp64 dtype path (B left dtype implicit; you
   may need to widen state arrays). Decide empirically; don't assume.
5. **Tape memory / cost (LOW-MED).** Windowed tape over 0.6·4000 steps × few-
   hundred particles × ensemble is the dominant cost. Mitigation: window already
   caps it; per-seed serial is fine on CPU; CUDA path optional.
6. **Geometry generality (LOW, scoped out).** Like fluidbed, gate the adjoint to
   the validated tiny-heap scene; forward stays geometry-general. Don't promise a
   geometry-general DEM adjoint in v1.

---

## 5. Deliverables checklist (so A can wire the family)

- [ ] `loop_agent/work/adjoint_dem.py` with `dem_adjoint_grad(scene, theta) ->
      {"dL_dmu_s","dL_dmu_r","dL_de","L","window","ensemble_mean?",selfchecks}`,
      windowed pathwise tape over `DiffDemForward(requires_grad=True)`, W=0.6,
      q=8, DELTA_FLOOR honored, grads zeroed per seed.
- [ ] Ensemble-mean wrapper (average the per-seed adjoint over `ensemble_seeds`).
- [ ] `loop_agent/gate/check_G_dem.py` implementing G-D3.1..5 vs
      `bdiff_fd_golden.json`; reuse `bdiff_fd_golden.compute_golden` for refresh.
- [ ] Confirm `step()` windowed-tape integration (rebuild outside tape, margin
      assertion holds, loss terminates in a `wp.array`).
- [ ] Hand A: the exact `dem_adjoint_grad` signature + return keys so
      `_dem_jacobian` slices `[dL/dmu_s, dL/dmu_r, dL/de]` by `param_indices()`.

**One-line verdict.** Family #3 is case4a/PoC-2's windowed pathwise contact
adjoint (NOT a steady fixed-point like the two registered backends), built on B's
already-tape-ready `DiffDemForward` + (mu_s,mu_r,e) leaf; gated on sign agreement
+ a spread-relative ensemble magnitude band vs Codex's ensemble FD (NOT rel<1e-3,
which the chaotic heap cannot support); the only real engineering work is the
windowed backward driver + ensemble averaging — every hard contact-diff problem
(E-12/13/14, given-pair-set) is already solved in B's kernels.
