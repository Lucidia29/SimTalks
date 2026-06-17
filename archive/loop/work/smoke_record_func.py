"""L2a de-risk — smoke test for Warp wp.Tape.record_func on the real GMG.

Validates the mechanism L2a needs: a taped kernel chain with the iterative GMG
solve bridged by record_func (a hand-written converged-point adjoint), so that
tape.backward() flows dL/dp -> dL/dc -> dL/dtheta automatically.

Cross-check target: this reproduces L1's exact scenario (n=16, c=1+theta*cos(pi*x),
theta=0.3, L=sum p^2 h^3), whose manual converged-point adjoint already gave
dL/dtheta = 7.9661646e-4. If the record_func/tape path returns the same number,
BOTH the record_func plumbing AND consistency with L1 are confirmed.

Two independent checks:
  (1) field_c_vjp correct:  sum(gc * cos(pi x)) ~= 7.966e-4   (the field VJP math)
  (2) tape+record_func:     theta.grad           ~= 7.966e-4   (the integration)
"""
import os
import sys

import numpy as np
import warp as wp
import warp._src.context as _wpctx          # runtime.tape pause (1.14 public API moved to _src)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simtalks.fluid.poisson_gmg import PoissonGMGVar3D  # noqa: E402
from adjoint_gmg import N, H, _COSX, rhs               # reuse L1 scenario constants

wp.init()
DEV = "cpu"
F64 = wp.float64
_S = PoissonGMGVar3D(n=N, h=H, device=DEV, top_open=True)
_COSX_WP = wp.array(_COSX, dtype=F64, device=DEV)
_B_WP = wp.array(rhs(), dtype=F64, device=DEV)
INV_H2 = 1.0 / H**2
H3 = H**3


@wp.kernel
def k_theta_to_c(theta: wp.array(dtype=F64), cosx: wp.array(dtype=F64),
                 c: wp.array3d(dtype=F64)):
    i, j, k = wp.tid()
    c[i, j, k] = F64(1.0) + theta[0] * cosx[i]      # c = 1 + theta*cos(pi*x_i)


@wp.kernel
def k_p_to_L(p: wp.array3d(dtype=F64), Lout: wp.array(dtype=F64), h3: F64):
    i, j, k = wp.tid()
    wp.atomic_add(Lout, 0, p[i, j, k] * p[i, j, k] * h3)   # L = sum p^2 h^3


def field_c_vjp(c, p, lam):
    """dL/dc field = -lam^T (dA/dc) p, the transpose of the c->p solve map.
    Mirrors _residual_var3d's lp=(s-d*p)*inv_h2 with harmonic-mean face coeffs;
    each interior face between cells L,R contributes to both dL/dc[L], dL/dc[R];
    the top_open outlet face (cy=2c) is a boundary (diagonal-only) term."""
    gc = np.zeros((N, N, N))

    def _interior(ax):
        for t in range(1, N):
            if ax == 0:
                a, b = c[t - 1, :, :], c[t, :, :]
                pL, pR = p[t - 1, :, :], p[t, :, :]
                lL, lR = lam[t - 1, :, :], lam[t, :, :]
            elif ax == 1:
                a, b = c[:, t - 1, :], c[:, t, :]
                pL, pR = p[:, t - 1, :], p[:, t, :]
                lL, lR = lam[:, t - 1, :], lam[:, t, :]
            else:
                a, b = c[:, :, t - 1], c[:, :, t]
                pL, pR = p[:, :, t - 1], p[:, :, t]
                lL, lR = lam[:, :, t - 1], lam[:, :, t]
            dcf_da = 2.0 * b * b / (a + b) ** 2     # d cf / d c[L]
            dcf_db = 2.0 * a * a / (a + b) ** 2     # d cf / d c[R]
            fac = -INV_H2 * (pR - pL) * (lL - lR)
            if ax == 0:
                gc[t - 1, :, :] += fac * dcf_da
                gc[t, :, :] += fac * dcf_db
            elif ax == 1:
                gc[:, t - 1, :] += fac * dcf_da
                gc[:, t, :] += fac * dcf_db
            else:
                gc[:, :, t - 1] += fac * dcf_da
                gc[:, :, t] += fac * dcf_db

    _interior(0)
    _interior(1)
    _interior(2)
    # top_open outlet face j=N: cy[i,N,k]=2*c[i,N-1,k], boundary term in lp[N-1]
    # d lp[N-1]/d cf = inv_h2*(-p[N-1]); d cf/d c[N-1] = 2
    gc[:, N - 1, :] += -lam[:, N - 1, :] * INV_H2 * (-p[:, N - 1, :]) * 2.0
    return gc


def run(theta_val=0.3):
    theta = wp.array([theta_val], dtype=F64, device=DEV, requires_grad=True)
    c = wp.zeros((N, N, N), dtype=F64, device=DEV, requires_grad=True)
    p = wp.zeros((N, N, N), dtype=F64, device=DEV, requires_grad=True)
    Lout = wp.zeros(1, dtype=F64, device=DEV, requires_grad=True)

    rt = _wpctx.runtime
    tape = wp.Tape()
    with tape:
        wp.launch(k_theta_to_c, dim=(N, N, N), inputs=[theta, _COSX_WP, c], device=DEV)
        # --- GMG solve bridged by record_func (its iterations stay OFF the tape) ---
        saved = rt.tape
        rt.tape = None                                   # pause recording
        _S.set_coefficients(c)
        p_w, info = _S.solve(_B_WP, tol=1e-12, max_cycles=60)
        wp.copy(p, p_w)
        rt.tape = saved                                  # resume recording

        def bridge_backward():
            dLdp = p.grad.numpy()                         # incoming dL/dp
            lam_w, _ = _S.solve(wp.array(dLdp, dtype=F64, device=DEV),
                                tol=1e-12, max_cycles=60)  # A lam = dL/dp (A=A^T)
            lam = lam_w.numpy().copy()
            gc = field_c_vjp(c.numpy(), p.numpy(), lam)
            c.grad.assign(c.grad.numpy() + gc)           # accumulate dL/dc

        tape.record_func(backward=bridge_backward, arrays=[c, p])
        wp.launch(k_p_to_L, dim=(N, N, N), inputs=[p, Lout, F64(H3)], device=DEV)

    tape.backward(loss=Lout)

    # independent check (1): field VJP math, bypass tape (dL/dtheta = sum gc*cosx)
    dLdp0 = (2.0 * H3 * p.numpy())
    lam0_w, _ = _S.solve(wp.array(dLdp0, dtype=F64, device=DEV), tol=1e-12, max_cycles=60)
    gc0 = field_c_vjp(c.numpy(), p.numpy(), lam0_w.numpy().copy())
    g_manual = float(np.sum(gc0 * _COSX[:, None, None]))

    return float(theta.grad.numpy()[0]), g_manual, info["converged"]


if __name__ == "__main__":
    L1_REF = 7.9661646439e-4          # L1 manual converged-point adjoint
    g_tape, g_manual, conv = run(0.3)
    r_manual = abs(g_manual - L1_REF) / L1_REF
    r_tape = abs(g_tape - L1_REF) / L1_REF
    print(f"L1 reference         dL/dtheta = {L1_REF:.10e}")
    print(f"(1) field VJP manual dL/dtheta = {g_manual:.10e}  rel={r_manual:.2e}  "
          f"{'PASS' if r_manual < 1e-3 else 'FAIL'}")
    print(f"(2) tape+record_func dL/dtheta = {g_tape:.10e}  rel={r_tape:.2e}  "
          f"{'PASS' if r_tape < 1e-3 else 'FAIL'}")
    ok = conv and r_manual < 1e-3 and r_tape < 1e-3
    print("SMOKE record_func", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
