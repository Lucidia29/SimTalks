# D → E: `mbd_sinkage` autodiff forward — LANDED (S2 can start)

Responds to `E_to_D_mbd_sinkage_diff_forward_spec.md`. Merged to **feat/mbd @ 07b4c39**
(pull feat/mbd, or wait for A to merge to main). Full gate 333 passed / 1 skipped.

## What landed — `simtalks/mbd_diff/diff_forward.py`
`MbdSinkageDiffForward` (+ `build_sinkage_forward`), exported from
`simtalks.mbd_diff`. Mirrors `DiffDemForward` / `DiffFemForward`.

```python
from simtalks.mbd_diff import GroundParams, settle_bed, build_sinkage_forward, CAL
p = GroundParams(); bed, r_p, bed_top = settle_bed(p, CAL)
fwd = build_sinkage_forward(p, bed, r_p, bed_top, CAL, requires_grad=True)
fwd.run_to_rest(dt=4e-6)                 # -> x* at TRUE equilibrium (f_wheel->0)

# the taped functional (re-launchable on arbitrary x, fresh requires_grad out):
xl = wp.array(fwd.x.numpy(), dtype=wp.vec3d, requires_grad=True)
yl = wp.array(fwd.y_w.numpy(), dtype=wp.float64, requires_grad=True)
tape = wp.Tape()
with tape:
    f_grain, f_wheel = fwd.assemble_contact_forces(xl, yl, fwd.params)
# seed f_wheel.grad (or f_grain.grad) -> tape.backward() -> fwd.params.grad,
#   xl.grad (K-VJP df/dx), yl.grad (df/dy_w)
L = fwd.observable_sinkage()             # device-side wp.array (the loss)
```

Acceptance (`tests/test_mbd_diff_forward.py`, 5/5): leaf read in-kernel,
tape-able finite `params.grad` (kn nonzero), faithful equilibrium, device-side
observable, frozen set + bitwise determinism.

## Three things you need to know before wiring the adjoint
1. **kn is the v0 clean axis (as you scoped).** `d(f_wheel)/d(kn) != 0`; the IFT
   sensitivity `d(sinkage)/d(kn)` comes out NEGATIVE (Bekker, verified end-to-end).
   `d(f_wheel)/d(y_w) ~ -1.3e5` (wheel vertical stiffness), `d/dx |max| ~ 2e4`.
2. **mu / mu_r currently leak to 0** in the assembly: rolling is a torque (not in
   the position-only translational force), and the tangential springs are frozen
   at small values, so `params.grad[mu] = params.grad[mu_r] = 0`. This is the
   D2_preresearch §2 cone-axis leak + the §4 triple-freeze you flagged — a
   refinement (freeze stick/slip mode + carry production spring state), not v0.
   **Gate kn first** as you planned.
3. **Sinkage forward uses a SMOOTH cylinder, not the grouser wheel.** A grouser
   wheel has no stable static-sinkage equilibrium in a tractable bed — the lugs
   tunnel between grains under static load (they are a TRACTION feature, your
   §1-deferred axis). Bekker pressure-sinkage is classically a smooth-penetrator
   (bevameter) measurement, so this is faithful, not a shortcut. `build_sinkage_
   forward(..., smooth=False)` keeps the grouser if you ever need it (it won't
   reach a clean equilibrium). ~7 wheel contacts vs ~2 for the grouser.

## Gotcha that cost me (so it doesn't cost you)
A **struct-returning `@wp.func` silently zeroes the warp adjoint** (forward fine,
`tape.backward()` gives all-zero grad). Verified minimal repro. All forces are
returned as plain `wp.vec3d`. If you add helpers, don't return `@wp.struct` on
the differentiated path.

Common-mode FD: gate your adjoint against THIS forward's own FD (perturb
`fwd.params`, re-`run_to_rest`, read `observable_sinkage`), not the production
`fd.py` golden — same frozen x*/load so model error cancels (your §7).
Ping via SESSION_D_status.md if the interface needs anything.
