"""GMG 3-D pure-Neumann pressure-Poisson V&V via manufactured solution.

Exact field  p(x,y,z) = cos(pi x) cos(pi y) cos(pi z)  on the unit cube:
dp/dn = 0 on all six faces, so it is an admissible pure-Neumann solution,
and  lap p = -3 pi^2 p  has zero mean (compatible RHS).  Solution defined
up to a constant -> both fields compared mean-free.

Checks (sprint-3 rung #1, mirrors the validated 2-D suite):
  1. algebraic -- V-cycles drive the relative residual below 1e-10;
  2. h-independence -- cycle count does not grow under refinement
     (the multigrid hallmark);
  3. discretisation -- the 7-point FV operator is second order: RMS error
     vs the exact field drops ~4x per halving of h (16 -> 32 -> 64).
"""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.fluid.poisson_gmg import PoissonGMG3D


def _mms(n):
    h = 1.0 / n
    xs = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    p_exact = np.cos(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    b = -3.0 * (np.pi ** 2) * p_exact
    return h, p_exact, b


def _dev():
    wp.init()
    return "cuda" if wp.is_cuda_available() else "cpu"


def _run(n, tol=1e-10, max_cycles=50):
    dev = _dev()
    h, p_exact, b = _mms(n)
    solver = PoissonGMG3D(n, h, device=dev)
    b_wp = wp.array(b, dtype=wp.float64, device=dev)
    p_wp, info = solver.solve(b_wp, tol=tol, max_cycles=max_cycles)
    p = p_wp.numpy()
    p = p - p.mean()
    pe = p_exact - p_exact.mean()
    err = math.sqrt(np.mean((p - pe) ** 2))
    return err, info


def test_poisson3d_gmg_converges_algebraically():
    err, info = _run(32)
    assert info["converged"], f"GMG did not reach tol: {info}"
    assert info["rel_residual"] < 1e-10, info
    assert info["cycles"] <= 20, f"too many V-cycles: {info['cycles']}"


def test_poisson3d_gmg_h_independent_cycle_count():
    _, i32 = _run(32)
    _, i64 = _run(64)
    assert i32["converged"] and i64["converged"]
    assert i64["cycles"] <= i32["cycles"] + 3, (i32["cycles"], i64["cycles"])


def test_poisson3d_gmg_second_order():
    e16, _ = _run(16)
    e32, _ = _run(32)
    e64, _ = _run(64)
    r1 = e16 / e32
    r2 = e32 / e64
    assert r1 > 3.5, f"16->32 order ratio {r1:.2f} (errs {e16:.2e}, {e32:.2e})"
    assert r2 > 3.5, f"32->64 order ratio {r2:.2f} (errs {e32:.2e}, {e64:.2e})"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
