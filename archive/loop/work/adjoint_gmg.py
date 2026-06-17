"""L1 — adjoint-at-convergence on the REAL simtalks variable-coefficient GMG.

Single scalar parameter theta; converged-point adjoint of PoissonGMGVar3D.solve.
This is the 1D->3D port of L0 (adjoint_poisson1d.py) onto the production operator
that Case 4b (L2) will use — same class, same top_open outlet construction.

Problem Contract (shared, method-double-blind with the Codex FD reference):
  PoissonGMGVar3D(n=16, h=1/16, device='cpu', top_open=True)
  c(x,y,z;theta) = 1 + theta*cos(pi*x),  x = cell-centre coord along axis 0, theta0=0.3
  b[i,j,k] = sin(pi*x_i)*cos(pi*y_j)   (theta-independent)
  L(p) = sum p_i^2 * h^3       ->  scalar dL/dtheta

Mechanism (manual adjoint orchestration; the iterative V-cycle never enters a tape):
  forward:  A(theta) p = b           via solve() to tol=1e-12
  adjoint:  A lambda = dL/dp = 2 h^3 p   (A = A^T verified -> reuse the SAME solve)
  grad:     dL/dtheta = - lambda^T (dA/dtheta) p     (b independent of theta)
  (dA/dtheta) p mirrors _residual_var3d's stencil with face coefficients replaced
  by their theta-derivatives (harmonic-mean derivative; outlet face 2*dc).

Sign: solve() solves A p = b with A p = lp = (s - d*p)*inv_h2 (poisson_gmg.py:643).
Differentiating A p = b gives dp/dtheta = -A^{-1}(dA/dtheta)p, hence the single minus.
"""

import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from simtalks.fluid.poisson_gmg import PoissonGMGVar3D  # noqa: E402

wp.init()

N = 16
H = 1.0 / N
DEV = "cpu"

_C = (np.arange(N) + 0.5) / N            # cell-centre coords in [0,1] (per axis)
_COSX = np.cos(np.pi * _C)               # dc/dtheta shape g(x_i); also c uses it
_SINX = np.sin(np.pi * _C)
_COSY = np.cos(np.pi * _C)

# one solver instance reused across forward+adjoint (and across theta evals)
_S = PoissonGMGVar3D(n=N, h=H, device=DEV, top_open=True)


def coeff_field(theta):
    c = np.empty((N, N, N))
    c[:] = (1.0 + theta * _COSX)[:, None, None]   # c = 1 + theta*cos(pi*x_i)
    return c


def dc_field():
    d = np.empty((N, N, N))
    d[:] = _COSX[:, None, None]                    # dc/dtheta = cos(pi*x_i)
    return d


def rhs():
    b = np.empty((N, N, N))
    b[:] = _SINX[:, None, None] * _COSY[None, :, None]   # sin(pi*x_i)*cos(pi*y_j)
    return b


def _solve(rhs_np):
    """One GMG solve on the currently-loaded coefficients. Returns p copy + info."""
    p_w, info = _S.solve(wp.array(rhs_np, dtype=wp.float64, device=DEV),
                         tol=1e-12, max_cycles=60)
    return p_w.numpy().copy(), info


def _dfaces(c, dc):
    """theta-derivatives of the harmonic-mean face coefficients, mirroring
    _faces_{x,y,z}_harmonic + _faces_y_top_dirichlet (poisson_gmg.py:519-565)."""
    dcx = np.zeros((N + 1, N, N))
    dcy = np.zeros((N, N + 1, N))
    dcz = np.zeros((N, N, N + 1))
    # interior x-faces i=1..N-1 (wall faces i=0,N stay 0)
    for i in range(1, N):
        a, b = c[i - 1, :, :], c[i, :, :]
        da, db = dc[i - 1, :, :], dc[i, :, :]
        dcx[i, :, :] = 2.0 * b * b / (a + b) ** 2 * da + 2.0 * a * a / (a + b) ** 2 * db
    # interior y-faces j=1..N-1 (wall face j=0 stays 0)
    for j in range(1, N):
        a, b = c[:, j - 1, :], c[:, j, :]
        da, db = dc[:, j - 1, :], dc[:, j, :]
        dcy[:, j, :] = 2.0 * b * b / (a + b) ** 2 * da + 2.0 * a * a / (a + b) ** 2 * db
    dcy[:, N, :] = 2.0 * dc[:, N - 1, :]           # top_open outlet: cy[:,N]=2c -> 2dc
    # interior z-faces k=1..N-1 (wall faces k=0,N stay 0)
    for k in range(1, N):
        a, b = c[:, :, k - 1], c[:, :, k]
        da, db = dc[:, :, k - 1], dc[:, :, k]
        dcz[:, :, k] = 2.0 * b * b / (a + b) ** 2 * da + 2.0 * a * a / (a + b) ** 2 * db
    return dcx, dcy, dcz


def build_dAp(c, dc, p):
    """(dA/dtheta) p, mirroring _residual_var3d's lp=(s - d*p)*inv_h2 exactly
    (poisson_gmg.py:614-644) but with dc-derived face coefficients."""
    dcx, dcy, dcz = _dfaces(c, dc)
    inv_h2 = 1.0 / H**2
    dAp = np.zeros((N, N, N))
    for i in range(N):
        for j in range(N):
            for k in range(N):
                cw, ce = dcx[i, j, k], dcx[i + 1, j, k]
                cs, cn = dcy[i, j, k], dcy[i, j + 1, k]
                cb, ct = dcz[i, j, k], dcz[i, j, k + 1]
                s = 0.0
                if i > 0:
                    s += cw * p[i - 1, j, k]
                if i < N - 1:
                    s += ce * p[i + 1, j, k]
                if j > 0:
                    s += cs * p[i, j - 1, k]
                if j < N - 1:
                    s += cn * p[i, j + 1, k]
                if k > 0:
                    s += cb * p[i, j, k - 1]
                if k < N - 1:
                    s += ct * p[i, j, k + 1]
                d = cw + ce + cs + cn + cb + ct        # all 6 faces (outlet enters diag)
                dAp[i, j, k] = (s - d * p[i, j, k]) * inv_h2
    return dAp


def adjoint_grad(theta):
    """dL/dtheta by converged-point adjoint. Returns (scalar, info)."""
    c = coeff_field(theta)
    b = rhs()
    _S.set_coefficients(wp.array(c, dtype=wp.float64, device=DEV))   # rebuild hierarchy
    p, info_f = _solve(b)                                            # forward A p = b
    L = float(np.sum(p * p) * H**3)
    dL_dp = 2.0 * H**3 * p                                           # dL/dp
    lam, info_a = _solve(dL_dp)              # A^T = A -> SAME solver, coeffs unchanged
    dAp = build_dAp(c, dc_field(), p)
    g = -float(np.sum(lam * dAp))                                    # dL/dtheta
    info = {
        "converged": bool(info_f["converged"] and info_a["converged"]),
        "fwd_cycles": info_f["cycles"],
        "adj_cycles": info_a["cycles"],
        "L": L,
    }
    return g, info


if __name__ == "__main__":
    ok = True
    # forward sanity: constant coeff (theta=0) must converge with finite positive L
    _S.set_coefficients(wp.array(coeff_field(0.0), dtype=wp.float64, device=DEV))
    p0, info0 = _solve(rhs())
    L0 = float(np.sum(p0 * p0) * H**3)
    print(f"[forward c=1] converged={info0['converged']} cycles={info0['cycles']} "
          f"L={L0:.6e}", end="  ")
    if info0["converged"] and L0 > 0.0:
        print("PASS")
    else:
        print("FAIL"); ok = False

    g, info = adjoint_grad(0.3)
    print(f"[adjoint] converged={info['converged']} "
          f"fwd_cycles={info['fwd_cycles']} adj_cycles={info['adj_cycles']} L={info['L']:.6e}")
    print(f"[adjoint] dL/dtheta = {g:.10e}")
    print(f"ADJOINT_L1 dL/dtheta={g:.10e}")
    raise SystemExit(0 if ok else 1)
