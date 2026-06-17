"""L0 — adjoint-at-convergence on a 1D variable-coefficient Poisson.

Demonstrates the principle that L1/L2 will reuse on simtalks's GMG: differentiate
an ITERATIVE linear solve A(theta) p = b by the converged-point adjoint
(implicit-function theorem), NOT by unrolling the iteration.

Problem Contract (shared, double-blind, with the Codex FD reference):
  domain [0,1], N=64 cell-centred CVs, h=1/N, x_i=(i+0.5)h
  c(x;theta)=theta0+theta1*x,  theta=[1.0, 0.5]
  -d/dx( c dp/dx ) = b,  b=sin(2 pi x),  Dirichlet p=0 both ends
  harmonic-mean face coefficients (same as simtalks variable-coeff GMG)
  L(p)=sum_i p_i^2 * h     ->  outputs dL/dtheta0, dL/dtheta1

The operator A is symmetric positive-definite, so the adjoint system
A^T lambda = dL/dp is solved by the SAME CG (A^T = A). This mirrors reusing
poisson_gmg.solve() for the adjoint solve at L1/L2.
"""

import numpy as np

N = 64
H = 1.0 / N
X = (np.arange(N) + 0.5) * H


def cell_c(theta):
    return theta[0] + theta[1] * X


def c_at(theta, xx):
    return theta[0] + theta[1] * xx


def _harmonic(a, b):
    return 2.0 * a * b / (a + b)


def assemble_A(theta):
    """SPD tridiagonal operator for -d/dx(c dp/dx) with Dirichlet p=0."""
    c = cell_c(theta)
    A = np.zeros((N, N))
    for i in range(N - 1):
        cf = _harmonic(c[i], c[i + 1]) / H**2
        A[i, i] += cf
        A[i, i + 1] -= cf
        A[i + 1, i + 1] += cf
        A[i + 1, i] -= cf
    # Dirichlet boundary faces: half-cell distance -> 2*c_bndry/h^2 on the diagonal
    A[0, 0] += 2.0 * c_at(theta, 0.0) / H**2
    A[N - 1, N - 1] += 2.0 * c_at(theta, 1.0) / H**2
    return A


def assemble_dA(theta, k):
    """d A / d theta[k] — same structure, derivative of each face coefficient."""
    c = cell_c(theta)
    if k == 0:
        dc, dc0, dcN = np.ones(N), 1.0, 1.0
    else:
        dc, dc0, dcN = X.copy(), 0.0, 1.0
    dA = np.zeros((N, N))
    for i in range(N - 1):
        a, b, da, db = c[i], c[i + 1], dc[i], dc[i + 1]
        # d/dθ harmonic(a,b) = 2b^2/(a+b)^2 * da + 2a^2/(a+b)^2 * db
        dh = (2.0 * b * b / (a + b) ** 2) * da + (2.0 * a * a / (a + b) ** 2) * db
        cf = dh / H**2
        dA[i, i] += cf
        dA[i, i + 1] -= cf
        dA[i + 1, i + 1] += cf
        dA[i + 1, i] -= cf
    dA[0, 0] += 2.0 * dc0 / H**2
    dA[N - 1, N - 1] += 2.0 * dcN / H**2
    return dA


def b_vec():
    return np.sin(2.0 * np.pi * X)


def cg(A, rhs, tol=1e-12, maxit=20000):
    """Plain CG for SPD A. Host-side residual stop — the loop we deliberately
    do NOT differentiate through (that is the whole point of the adjoint)."""
    p = np.zeros_like(rhs)
    r = rhs - A @ p
    d = r.copy()
    rs = r @ r
    bn = np.sqrt(rhs @ rhs) + 1e-300
    its = 0
    for its in range(1, maxit + 1):
        Ad = A @ d
        alpha = rs / (d @ Ad)
        p += alpha * d
        r -= alpha * Ad
        rsn = r @ r
        if np.sqrt(rsn) / bn < tol:
            break
        d = r + (rsn / rs) * d
        rs = rsn
    return p, its


def solve_forward(theta):
    A = assemble_A(theta)
    p, its = cg(A, b_vec())
    return p, A, its


def objective(theta):
    p, _, _ = solve_forward(theta)
    return float(np.sum(p * p) * H)


def adjoint_grad(theta):
    """dL/dtheta by converged-point adjoint (no unrolling of CG)."""
    theta = np.asarray(theta, dtype=float)
    p, A, _ = solve_forward(theta)
    dL_dp = 2.0 * H * p                 # dL/dp for L = sum p_i^2 h
    lam, _ = cg(A, dL_dp)              # A^T = A  ->  reuse the same CG
    g = np.empty(2)
    for k in range(2):
        dA = assemble_dA(theta, k)
        g[k] = -lam @ (dA @ p)        # b independent of theta
    return g, p


if __name__ == "__main__":
    ok = True
    # forward sanity vs analytic (c=1): p = sin(2 pi x)/(2 pi)^2 — not the golden
    # gradient, just confirms our own solver before trusting the adjoint.
    p1, _, its = solve_forward([1.0, 0.0])
    p_exact = np.sin(2.0 * np.pi * X) / (2.0 * np.pi) ** 2
    rel = np.max(np.abs(p1 - p_exact)) / np.max(np.abs(p_exact))
    print(f"[forward c=1] CG its={its}  max rel err vs analytic = {rel:.3e}", end="  ")
    if rel < 2e-3:
        print("PASS")
    else:
        print("FAIL"); ok = False

    g, _ = adjoint_grad([1.0, 0.5])
    print(f"[adjoint] dL/dtheta0 = {g[0]:.10e}")
    print(f"[adjoint] dL/dtheta1 = {g[1]:.10e}")
    print(f"ADJOINT_L0 dL/dtheta0={g[0]:.10e} dL/dtheta1={g[1]:.10e}")
    raise SystemExit(0 if ok else 1)
