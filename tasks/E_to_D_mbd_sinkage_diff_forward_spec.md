# E → D: `mbd_sinkage` autodiff forward spec (S1 completion for Family #4)

> **Why this exists.** Family #4 S2 = a frozen given-contact-set adjoint for
> `d(sinkage)/d(kn,mu,mu_r)`, gated vs `docs/mbd_diff/golden_S1.json` sinkage
> column (signs all −, clean anchor (sinkage,mu) rtol 0.082). E built the
> analogous adjoints for D1/D2 (`loop_dfem/work/adjoint_fem.py`,
> `adjoint_fem_d2.py`) and #3 (`loop_agent/work/adjoint_dem.py`). **Blocker:**
> D's `simtalks/mbd_diff/observe.py:91` runs the **production** DemSim+MBD coupled
> sim (fp32, non-differentiable); `fd.py` is production-forward central FD. There
> is **no autodiff-able fp64 forward to tape**. #3 was a clean transplant only
> because B's `DiffDemForward` (`simtalks/dem_diff.py:424`) was already tape-ready.
> This spec asks D to land the same kind of thing for the **sinkage** axis, so
> #4 becomes a #3/D2-style transplant. (Same pattern as C's drag G-2 and FEM-S's
> baked lam/mu → fem_diff: the adjoint needs a leaf-reading fp64 forward; a
> production forward + FD golden is not enough.)

## 0. TL;DR — mirror `DiffFemForward` / `DiffDemForward`
Expose a **fp64, leaf-reading, given-contact-set-ready** quasi-static forward for
the **static-sinkage configuration only**. Two landed templates to copy:
- `simtalks/solid/fem_diff.py` (D1/D2): params leaf `:198`, in-kernel material map
  `_lame :36-43`, importable force-assembly kernels `:53-97`, `run_to_rest :227`,
  device-side observable `:248`. **This is the closest template** (sinkage is
  quasi-static, like FEM deflection — a fixed-point adjoint, NOT #3's chaotic window).
- `simtalks/dem_diff.py` (#3): leaf `:458`, double-buffered `step :489`, the soft
  Coulomb/EPSD `cap_scale :91-107`, `_PairTable :317` (given-pair-set), device-side
  `finalize_alpha :298`. Copy its **contact physics + diff hygiene verbatim**.

## 1. SCOPE — sinkage forward is grains + a 1-DOF wheel (NOT the 6-DOF rig)
The static-sinkage run in `observe.py:101-105` is `v_x=0, omega=0` under a load.
So the wheel **does not translate or rotate** — its only free DOF is **vertical
y_w**. Do NOT bring the full MBD machinery (joints/multipliers, `rig.py` carriage/
slider/revolute/driver). The diff forward state is just:

    state x = [ grain positions (n_grain, 3) ,  wheel vertical position y_w (scalar) ]

The grouser wheel is a **rigid boundary of fixed shape, fixed x, fixed
orientation, free in y_w**, carrying a downward static load `W = slider_mass·g`.
This makes the whole forward a tractable static granular+1-DOF-rigid equilibrium.
(Traction = the full rig + is grain-chaos-noisy; deferred to S2-traction / GPU
scale per `observe.py:11-18`. This spec is sinkage only — A's v0 gate.)

## 2. Parameter leaf (fp64 wp.array, read in-kernel — never baked)
```
params = wp.array([kn, mu, mu_r], dtype=wp.float64, requires_grad=<settable>)
I_KN, I_MU, I_MU_R = 0, 1, 2          # = GroundParams.LEAVES order (params.py:33)
```
- Read in BOTH the grain-grain and grain-wheel force kernels (mirror dem_diff
  `pair_forces` reading `params[I_*]`). `kt = kt_ratio · kn` computed **in-kernel**
  from `params[I_KN]` (kt_ratio fixed const = GroundParams.kt_ratio 0.285), so
  `d/dkn` flows through the tangential branch too. `cn/ct` fixed consts (not leaves
  for v0). Model = LINEAR (`fn = kn·δ`), per `GroundParams.model`.
- **G-2/E-10**: nothing a Python float inside the kernel. A test should assert the
  kernel reads `params[...]` (mirror `tests/test_dem_diff.py:36-45`).

## 3. THE CORE ASK — contact-force assembly as a re-launchable taped functional
E's adjoint tapes the **contact-force assembly at the frozen state** for the
K-VJP (∂f/∂x) and the θ-VJP (∂f/∂params) — exactly as `adjoint_fem.py` re-launches
`_diff_internal_force`+`_diff_gather`. So expose the assembly as device kernels E
can re-launch on an **arbitrary input state** with **fresh requires_grad outputs**:
```
assemble_contact_forces(x_grain, y_w, params, frozen_set, /, *, fresh outputs):
    -> f_grain[n_grain,3]   # net force on each grain (contact + gravity + walls)
    -> f_wheel_y            # net vertical force on the wheel (bed reaction + (-W) + ... )
```
Requirements (the D2/#3 hygiene that makes the adjoint bounded):
- reads `x_grain`/`y_w` from the **passed-in** arrays (not `self.x`), writes a
  **fresh** output buffer (not a reused/swapped one) — the L2b/D1 lesson
  (`fem_diff.internal_force` was close but read self.x / reused buffer; E needs the
  arbitrary-input fresh-output form, see `adjoint_fem.py` `_make_adjoint`).
- **LINEAR normal `fn = kn·δ` is adjoint-clean (no sqrt) → NO DELTA_FLOOR needed**
  on the normal branch (unlike Hertz). Keep it linear; don't add a floor.
- **soft Coulomb cap q=8** on the tangential force (the mu axis) and **soft EPSD
  cap** on rolling (the mu_r axis) — copy `dem_diff.cap_scale :91-107`, `SOFT_Q=8`.
  These are what make `d/dmu`, `d/dmu_r` usable (mu/mu_r are cone-axis — the
  saturation kink must be softened or the adjoint spikes at the cone edge).
- **multiplicative spring projection** `xi_new = xi·sc` (NOT `xi = -ft/kt`) — copy
  dem_diff `:158/:170`. The division form has 1/kt² adjoint blow-up (E-12/G-6).

## 4. Frozen contact-set / given-pair interface (E freezes; D's kernel reads it)
Mirror `_PairTable` (`dem_diff.py:317`) + D2's frozen routing. At the settled x*,
the contact set is **frozen as integer/fp64 constant tables** the assembly reads;
the tape never differentiates set membership (given-contact-set, D2_preresearch §2):
- **grain-grain**: `pi[], pj[]` int arrays of the frozen contacting pairs (exactly
  `_PairTable.update` output).
- **grain-wheel**: for each contacting grain, the **frozen** grouser **triangle
  face index + barycentric weights + outward contact normal** at x* (the analog of
  D2's frozen f_ext face routing; `particle_fem._fem_stage_force :115-125` does the
  fp32 production version — D needs the fp64 differentiable-over-frozen-face form).
  Because the face/normal are **frozen consts**, the sphere-vs-wheel contact reduces
  to sphere-vs-(fixed plane), which is smoothly differentiable in (x_grain, y_w).
- Expose either (a) `run_to_rest()` that returns x* **and** the active set it
  found, or (b) a `freeze_active_set(x*) -> frozen_set` helper. E supplies
  `frozen_set` back into `assemble_contact_forces`. (a) is cleaner; either works.
- **Triple-freeze (cone axis, correctness-necessary here):** since mu/mu_r move the
  stick/slip state, freeze the **stick/slip flag per tangential contact** at x* too
  (D2_preresearch §3, §7 caveat 4) — the frozen tangential spring is then a smooth
  function of state given its frozen mode. (kn = normal axis, doesn't need this; it
  is the clean D2-θ=E analog E will land first.)

## 5. `run_to_rest` + device-side sinkage observable (G-1: no host readback in tape)
- `run_to_rest(...) -> info`: damped relaxation of (x_grain, y_w) to quasi-static
  equilibrium (grain force balance + wheel vertical balance vs W), residual < tol.
  Mirror `fem_diff.run_to_rest :227-242` / `dem_diff.run_to_rest :505`. Expose x*.
- **`observable_sinkage()` must terminate in a `wp.array`** written device-side
  (mirror `finalize_alpha :298-305` writing `alpha_out[0]`), so E can
  `tape.backward(loss=<that wp.array>)`. sinkage = `bed_top + r_lug − y_w` (linear
  readout → clean ∂L/∂x, a one-hot on the y_w DOF). Do NOT return a host float via
  `.numpy()` for the differentiated path (a host float is fine for the FD golden /
  diagnostics, just not inside the tape).

## 6. fp64 + determinism + path purity
- **fp64 throughout** this diff forward (D2 lesson: adjoint accuracy + conditioning;
  `fem_diff` docstring `:18`). Production DemSim stays fp32 — that's fine, it is NOT
  on the adjoint path. The diff forward is a fresh fp64 object reading the leaf.
- bitwise-deterministic double-run (atomic-free gather, like dem_diff/fem_diff).

## 7. What E delivers the moment this lands (so the contract is clear)
`loop_agent/work/adjoint_mbd.py` `mbd_sinkage_adjoint_grad(scene, theta) -> {
"dL_dkn","dL_dmu","dL_dmu_r","L","selfchecks"}`, row order = leaf [kn,mu,mu_r]:
- D2-style fixed-point adjoint: `run_to_rest → x* → solve adjoint → dL/dθ =
  −λᵀ ∂f/∂θ`. K = ∂(assemble_contact_forces)/∂x via VJP (fresh buffers + grad.zero_()
  per matvec, `adjoint_fem.py` `_make_adjoint`/`cg`). **BiCGStab** (granular friction
  → K likely non-symmetric, `adjoint_steady.py:70`); CG + dot-product self-check
  only if the operator tests symmetric. θ-VJP seeds λ → reads `params.grad`.
- common-mode gate vs `golden_S1.json` sinkage column: signs (−,−,−) PRIMARY;
  (sinkage,mu) magnitude within the golden's rtol 0.082; kn/mu_r within their FD
  scatter. kn first (clean normal axis, D2-θ=E analog), then mu/mu_r (cone axis).
- Codex double-blind: the existing `fd.py` production FD is the golden; E's adjoint
  forward must be the fp64 diff one (NOT the production sim) — common-mode means
  both see the same frozen load, so load fp32-origin cancels (D2 finding).

## 8. Acceptance for D's S1 piece (so we know it's done)
1. `params` leaf fp64 requires_grad, read in-kernel (test asserts no baked float).
2. `assemble_contact_forces(x, y_w, params, frozen_set)` re-launchable, fresh
   outputs, reads leaf — E can `wp.Tape()` it and get finite `params.grad`.
3. `run_to_rest` reaches x* with the static sinkage matching the production
   `observe()` sinkage at baseline within the coarse test tolerance (the diff
   forward is a faithful fp64 twin of the production static run).
4. `observable_sinkage()` writes a `wp.array` (device-side), value = production
   sinkage at baseline (sanity).
5. frozen-set extraction + the grain-wheel face/normal/barycentric + stick/slip
   freeze exposed. bitwise double-run determinism.

**One-line.** Land a fp64 leaf-reading static-sinkage twin (grains + 1-DOF wheel)
with a re-launchable frozen-contact force assembly + device-side sinkage loss,
mirroring `DiffFemForward`/`DiffDemForward`; then E transplants the D2-style
frozen K-VJP adjoint and gates `d(sinkage)/d(kn,mu,mu_r)` vs the golden — same day.
