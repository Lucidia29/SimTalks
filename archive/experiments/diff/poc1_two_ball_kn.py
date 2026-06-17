"""PoC-1: analytic gradient validation for a differentiable two-ball collision.

Two equal spheres, head-on, linear-spring(-dashpot) normal contact with the
same sign convention as simtalks/sim.py (`fn = kn*delta - cn*vn`), no friction,
no gravity, fixed-step symplectic Euler. Forward recorded with wp.Tape.

Three cases, by event-smoothness of the force law:

  A. cn = 0 (pure spring): force is CONTINUOUS at contact start/end.
     loss = final x-position of ball 0. Closed form:
       t_c = pi*sqrt(m*/kn),  x0(T) = -R - U*(T - t0 - t_c)
       d(loss)/d(kn) = -U * (pi/2) * sqrt(m*) * kn^(-3/2)
     Gate: tape == FD (tight) and tape -> analytic as dt -> 0.

  B. cn > 0, plain LSD (simtalks convention, no tensile clamp): the damping
     term JUMPS at contact start (0 -> cn*v0) and end (-cn*v_sep -> 0).
     The discrete loss(kn) is then a staircase: smooth pieces whose slope
     differs from the envelope slope; here they even have OPPOSITE SIGNS.
     The tape computes the (correct) piecewise derivative; the physical
     sensitivity is the envelope, given in closed form by
       e = exp(-gamma*pi/omega_d), loss = -U*e,
       d(loss)/d(kn) = -U * e * gamma * pi / (2 m* omega_d^3).
     Gates: a fine kn-scan confirms  median piecewise slope == tape  and
     envelope fit == analytic, with opposite signs. This is finding E-6 of
     docs/diff_feasibility.md, quantified.

  C. cn > 0 with the damping smoothly ramped in over the first d_ramp of
     overlap (factor min(delta/d_ramp, 1)): force is continuous at both
     events. Gate: FD is stable across step sizes and matches the tape,
     i.e. smoothing restores  pathwise gradient == physical sensitivity
     (compared against the case-B envelope for reference).

Differentiability rules exercised (docs/diff_feasibility.md sec. 2/3):
parameters in wp.arrays with requires_grad (E-10); per-step double-buffered
state rows, no row written twice (E-1); in-kernel loss, zero host readbacks
inside the tape (E-9); fixed step count.
"""

import json
import math
import os
import sys

import numpy as np
import warp as wp

wp.init()

# -- scenario constants ------------------------------------------------------
M = 1.0          # mass per ball [kg]
M_EFF = M / 2.0
R = 0.1          # radius [m]
CN = 10.0        # normal dashpot [N s/m] (cases B/C)
KN0 = 1.0e4      # nominal normal stiffness [N/m]
U = 0.5          # ball 0 initial vx; ball 1 starts at -U [m/s]
GAP = 0.01       # initial surface gap on each side [m]
T_TOTAL = 0.05   # total simulated time [s]; contact ends well before this
DT0 = 1.0e-5     # baseline step
D_RAMP = 1.0e-3  # case C damping ramp depth [m] (~14% of max overlap)

LOSS_V = 0       # loss = v_x of ball 0 at final step
LOSS_X = 1       # loss = x_x of ball 0 at final step


@wp.kernel
def step_lsd(
    x: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    kn: wp.array(dtype=float),
    s: int,
    cn: float,
    d_ramp: float,
    inv_m: float,
    r: float,
    dt: float,
):
    """One symplectic-Euler step, row s -> row s+1, batched over kn values.

    Thread t owns ball (t % 2) of batch (t // 2); columns 2b, 2b+1 hold the
    pair simulated with kn[b]. Each thread evaluates the (antisymmetric)
    pair force from its own side, mirroring simtalks's both-sides pattern."""
    t = wp.tid()
    b = t // 2
    me = t
    other = 2 * b + (1 - (t % 2))
    xi = x[s, me]
    d = xi - x[s, other]
    dist = wp.length(d)
    fi = wp.vec3(0.0, 0.0, 0.0)
    if dist < 2.0 * r:
        n = d / dist                            # other -> me
        delta = 2.0 * r - dist
        vn = wp.dot(v[s, me] - v[s, other], n)  # < 0 while approaching
        damp = float(1.0)
        if d_ramp > 0.0:
            damp = wp.min(delta / d_ramp, 1.0)
        fn = kn[b] * delta - cn * vn * damp     # sim.py:151 convention
        fi = fn * n
    vi = v[s, me] + fi * (inv_m * dt)
    v[s + 1, me] = vi
    x[s + 1, me] = xi + vi * dt


@wp.kernel
def read_loss(x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
              s: int, kind: int, loss: wp.array(dtype=float)):
    if kind == LOSS_V:
        loss[0] = v[s, 0][0]
    else:
        loss[0] = x[s, 0][0]


def _initial_state(n_steps, n_batch):
    x0 = np.zeros((n_steps + 1, 2 * n_batch, 3), dtype=np.float32)
    v0 = np.zeros((n_steps + 1, 2 * n_batch, 3), dtype=np.float32)
    for b in range(n_batch):
        x0[0, 2 * b, 0] = -(R + GAP)
        x0[0, 2 * b + 1, 0] = +(R + GAP)
        v0[0, 2 * b, 0] = +U
        v0[0, 2 * b + 1, 0] = -U
    return x0, v0


def run_batch(kn_vals, dt, n_steps, cn, d_ramp):
    """Forward-only batched run; returns (loss_v, loss_x) arrays per kn."""
    kn_vals = np.asarray(kn_vals, dtype=np.float32)
    nb = len(kn_vals)
    x0, v0 = _initial_state(n_steps, nb)
    x = wp.array(x0, dtype=wp.vec3)
    v = wp.array(v0, dtype=wp.vec3)
    kn = wp.array(kn_vals, dtype=float)
    for s in range(n_steps):
        wp.launch(step_lsd, dim=2 * nb,
                  inputs=[x, v, kn, s, cn, d_ramp, 1.0 / M, R, dt])
    xn = x.numpy()[n_steps]
    vn = v.numpy()[n_steps]
    return vn[0::2, 0].astype(np.float64), xn[0::2, 0].astype(np.float64)


def run_tape(kn_val, dt, n_steps, cn, d_ramp, kind):
    """Recorded single run; returns (loss, d(loss)/d(kn))."""
    x0, v0 = _initial_state(n_steps, 1)
    x = wp.array(x0, dtype=wp.vec3, requires_grad=True)
    v = wp.array(v0, dtype=wp.vec3, requires_grad=True)
    kn = wp.array([kn_val], dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        for s in range(n_steps):
            wp.launch(step_lsd, dim=2,
                      inputs=[x, v, kn, s, cn, d_ramp, 1.0 / M, R, dt])
        wp.launch(read_loss, dim=1, inputs=[x, v, n_steps, kind, loss])
    tape.backward(loss=loss)
    return float(loss.numpy()[0]), float(kn.grad.numpy()[0])


def fd_sweep(kn_val, dt, n_steps, cn, d_ramp, kind,
             h_rels=(1e-1, 1e-2, 1e-3, 1e-4)):
    """Central differences at several relative steps, one batched pass."""
    kns = []
    for h_rel in h_rels:
        h = h_rel * kn_val
        kns += [kn_val + h, kn_val - h]
    lv, lx = run_batch(kns, dt, n_steps, cn, d_ramp)
    losses = lv if kind == LOSS_V else lx
    rows = []
    for q, h_rel in enumerate(h_rels):
        h = h_rel * kn_val
        rows.append({"h_rel": h_rel,
                     "fd": float((losses[2 * q] - losses[2 * q + 1])
                                 / (2.0 * h))})
    return rows


def analytic_a(kn_val):
    """Case A closed form (cn=0): loss = x0(T), and d(loss)/d(kn)."""
    t0 = GAP / U
    t_c = math.pi * math.sqrt(M_EFF / kn_val)
    loss = -R - U * (T_TOTAL - t0 - t_c)
    dloss = -U * (math.pi / 2.0) * math.sqrt(M_EFF) * kn_val ** -1.5
    return loss, dloss


def analytic_b(kn_val):
    """Case B closed form (plain LSD): loss = -U*e, and d(loss)/d(kn)."""
    gamma = CN / (2.0 * M_EFF)
    omega_d = math.sqrt(kn_val / M_EFF - gamma * gamma)
    e = math.exp(-gamma * math.pi / omega_d)
    return -U * e, -U * e * gamma * math.pi / (2.0 * M_EFF * omega_d ** 3)


def rel_err(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-30)


def case_a(out):
    print("\n== case A: cn=0 (event-continuous), loss = x0(T) ==")
    loss_ref, grad_ref = analytic_a(KN0)
    n0 = round(T_TOTAL / DT0)
    loss_t, grad_t = run_tape(KN0, DT0, n0, 0.0, 0.0, LOSS_X)
    fd_rows = fd_sweep(KN0, DT0, n0, 0.0, 0.0, LOSS_X)
    for r in fd_rows:
        r["rel_err_vs_tape"] = rel_err(r["fd"], grad_t)
        print(f"  FD h_rel={r['h_rel']:.0e}: {r['fd']:+.6e}  "
              f"rel_err vs tape = {r['rel_err_vs_tape']:.3e}")
    conv = []
    for dt in (4.0e-5, 2.0e-5, 1.0e-5, 5.0e-6):
        n = round(T_TOTAL / dt)
        lt, gt = run_tape(KN0, dt, n, 0.0, 0.0, LOSS_X)
        conv.append({"dt": dt, "n_steps": n, "grad": gt,
                     "rel_err_grad": rel_err(gt, grad_ref)})
        print(f"  dt={dt:g}: tape={gt:+.6e}  "
              f"err vs analytic={conv[-1]['rel_err_grad']:.3e}")
    # no-signal check: with cn=0 the rebound SPEED is kn-independent (e=1)
    _, gv = run_tape(KN0, DT0, n0, 0.0, 0.0, LOSS_V)
    best_fd = min(fd_rows, key=lambda r: r["rel_err_vs_tape"])
    ok = (best_fd["rel_err_vs_tape"] < 1e-2
          and conv[-1]["rel_err_grad"] < 5e-2
          and conv[-1]["rel_err_grad"] < conv[0]["rel_err_grad"])
    out["case_a"] = {"analytic": {"loss": loss_ref, "grad": grad_ref},
                     "tape": {"loss": loss_t, "grad": grad_t},
                     "fd_sweep": fd_rows, "dt_convergence": conv,
                     "vloss_grad_no_signal": gv, "pass": ok}
    print(f"  analytic={grad_ref:+.6e}  tape(dt0)={grad_t:+.6e}  "
          f"no-signal v-loss grad={gv:+.2e}")
    print(f"  case A -> {'PASS' if ok else 'FAIL'}")
    return ok


def case_b(out):
    print("\n== case B: plain LSD (event jumps), loss = v0(T) ==")
    loss_ref, grad_ref = analytic_b(KN0)
    n0 = round(T_TOTAL / DT0)
    loss_t, grad_t = run_tape(KN0, DT0, n0, CN, 0.0, LOSS_V)
    fd_rows = fd_sweep(KN0, DT0, n0, CN, 0.0, LOSS_V)
    for r in fd_rows:
        print(f"  FD h_rel={r['h_rel']:.0e}: {r['fd']:+.6e}")
    # macro scan of loss(kn): staircase envelope == physical sensitivity
    kn_scan = np.linspace(0.98 * KN0, 1.02 * KN0, 201)
    lv, _ = run_batch(kn_scan, DT0, n0, CN, 0.0)
    d_loss = np.diff(lv) / np.diff(kn_scan)
    piece_slope_med = float(np.median(d_loss))
    envelope = float(np.polyfit(kn_scan, lv, 1)[0])
    jumps = int((np.abs(d_loss - piece_slope_med)
                 > 5.0 * abs(piece_slope_med)).sum())
    print(f"  macro scan[{kn_scan[0]:.0f},{kn_scan[-1]:.0f}] n=201: "
          f"piecewise slope(median)={piece_slope_med:+.6e}  "
          f"envelope(fit)={envelope:+.6e}  jumps={jumps}")
    # micro scan around KN0: fit the smooth piece containing KN0 and compare
    # its LOCAL slope to the tape (the tape differentiates exactly this piece)
    kn_micro = np.linspace(KN0 - 5.0, KN0 + 5.0, 201)
    lv_m, _ = run_batch(kn_micro, DT0, n0, CN, 0.0)
    dm = np.diff(lv_m)
    jump_idx = np.where(np.abs(dm) > 5.0 * np.median(np.abs(dm)))[0]
    i0 = int(np.searchsorted(kn_micro, KN0))
    lo = int(jump_idx[jump_idx < i0].max() + 1) if (jump_idx < i0).any() else 0
    hi = int(jump_idx[jump_idx >= i0].min()) if (jump_idx >= i0).any() \
        else len(kn_micro) - 1
    local_slope = float(np.polyfit(kn_micro[lo:hi + 1],
                                   lv_m[lo:hi + 1], 1)[0])
    print(f"  micro scan piece around kn0: [{kn_micro[lo]:.2f}, "
          f"{kn_micro[hi]:.2f}] ({hi - lo + 1} pts)  "
          f"local slope={local_slope:+.6e}")
    print(f"  tape={grad_t:+.6e}  analytic(envelope)={grad_ref:+.6e}")
    ok = (rel_err(grad_t, local_slope) < 0.15         # tape = local piece slope
          and rel_err(envelope, grad_ref) < 5e-2      # envelope = physics
          and grad_t * grad_ref < 0.0                 # opposite signs (E-6)
          and jumps > 0)
    out["case_b"] = {"analytic_envelope": {"loss": loss_ref, "grad": grad_ref},
                     "tape": {"loss": loss_t, "grad": grad_t},
                     "fd_sweep": fd_rows,
                     "macro_scan": {"kn_lo": float(kn_scan[0]),
                                    "kn_hi": float(kn_scan[-1]), "n": 201,
                                    "piece_slope_median": piece_slope_med,
                                    "envelope_fit": envelope,
                                    "n_jumps": jumps},
                     "micro_scan": {"kn_lo": float(kn_micro[0]),
                                    "kn_hi": float(kn_micro[-1]), "n": 201,
                                    "piece_lo": float(kn_micro[lo]),
                                    "piece_hi": float(kn_micro[hi]),
                                    "local_piece_slope": local_slope},
                     "pass": ok}
    print(f"  case B (pathology confirmed as predicted) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def case_c(out):
    print(f"\n== case C: LSD + damping ramp d_ramp={D_RAMP:g} "
          f"(event-continuous), loss = v0(T) ==")
    _, grad_env = analytic_b(KN0)   # reference physics, unsmoothed
    n0 = round(T_TOTAL / DT0)
    loss_t, grad_t = run_tape(KN0, DT0, n0, CN, D_RAMP, LOSS_V)
    fd_rows = fd_sweep(KN0, DT0, n0, CN, D_RAMP, LOSS_V,
                       h_rels=(1e-1, 1e-2, 1e-3))
    for r in fd_rows:
        r["rel_err_vs_tape"] = rel_err(r["fd"], grad_t)
        print(f"  FD h_rel={r['h_rel']:.0e}: {r['fd']:+.6e}  "
              f"rel_err vs tape = {r['rel_err_vs_tape']:.3e}")
    fds = np.array([r["fd"] for r in fd_rows])
    fd_spread = float(np.std(fds) / abs(np.mean(fds)))
    ok = (min(r["rel_err_vs_tape"] for r in fd_rows) < 1e-2
          and fd_spread < 5e-2)
    out["case_c"] = {"tape": {"loss": loss_t, "grad": grad_t},
                     "fd_sweep": fd_rows, "fd_spread_across_h": fd_spread,
                     "grad_envelope_unsmoothed_ref": grad_env, "pass": ok}
    print(f"  tape={grad_t:+.6e}  unsmoothed envelope ref={grad_env:+.6e}  "
          f"FD spread across h={fd_spread:.3e}")
    print(f"  case C -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    out = {"setup": {"m": M, "r": R, "cn": CN, "kn0": KN0, "u": U,
                     "gap": GAP, "t_total": T_TOTAL, "dt0": DT0,
                     "d_ramp": D_RAMP, "dtype": "fp32",
                     "device": str(wp.get_device())}}
    ok_a = case_a(out)
    ok_b = case_b(out)
    ok_c = case_c(out)
    out["verdict"] = {"case_a": ok_a, "case_b": ok_b, "case_c": ok_c,
                      "all_pass": ok_a and ok_b and ok_c}
    res_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(res_dir, exist_ok=True)
    path = os.path.join(res_dir, "poc1_results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nALL: {'PASS' if out['verdict']['all_pass'] else 'FAIL'}  "
          f"-> {path}")
    return 0 if out["verdict"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
