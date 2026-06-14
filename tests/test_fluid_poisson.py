"""GMG pure-Neumann pressure-Poisson V&V via manufactured solution.

Exact field  p(x,y) = cos(pi x) cos(pi y)  on the unit square.  It satisfies
dp/dn = 0 on all four walls (sin(pi*0)=sin(pi*1)=0), so it is an admissible
pure-Neumann solution.  Its Laplacian

    lap p = -2 pi^2 cos(pi x) cos(pi y)

has zero mean -> a compatible right-hand side for the singular operator.  The
solution is unique only up to an additive constant, so both fields are compared
with their mean removed.

Two independent things are checked:
  1. algebraic -- the V-cycle multigrid actually solves the linear system
     (relative residual driven below 1e-10 in a handful of cycles);
  2. discretisation -- the cell-centred FV operator is second order: the RMS
     error against the exact field drops ~4x for each halving of h
     (32 -> 64 -> 128).
"""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.fluid.poisson_gmg import PoissonGMG2D


def _mms(n):
    h = 1.0 / n
    xs = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    p_exact = np.cos(np.pi * X) * np.cos(np.pi * Y)
    b = -2.0 * (np.pi ** 2) * np.cos(np.pi * X) * np.cos(np.pi * Y)
    return h, p_exact, b


def _run(n, tol=1e-10, max_cycles=50):
    wp.init()
    h, p_exact, b = _mms(n)
    solver = PoissonGMG2D(n, h, device="cpu")
    b_wp = wp.array(b, dtype=wp.float64, device="cpu")
    p_wp, info = solver.solve(b_wp, tol=tol, max_cycles=max_cycles)
    p = p_wp.numpy()
    p = p - p.mean()                 # fix gauge
    pe = p_exact - p_exact.mean()
    err = math.sqrt(np.mean((p - pe) ** 2))   # discrete RMS error
    return err, info


def test_poisson_gmg_converges_algebraically():
    err, info = _run(64)
    assert info["converged"], f"GMG did not reach tol: {info}"
    assert info["rel_residual"] < 1e-10, info
    # textbook multigrid for Poisson converges in O(10) cycles, h-independent
    assert info["cycles"] <= 20, f"too many V-cycles: {info['cycles']}"


def test_poisson_gmg_h_independent_cycle_count():
    # the hallmark of a correct multigrid: cycle count to a fixed tol does not
    # grow as the grid is refined.
    _, i64 = _run(64)
    _, i128 = _run(128)
    assert i64["converged"] and i128["converged"]
    assert i128["cycles"] <= i64["cycles"] + 3, (i64["cycles"], i128["cycles"])


def test_poisson_gmg_second_order():
    e32, _ = _run(32)
    e64, _ = _run(64)
    e128, _ = _run(128)
    r1 = e32 / e64
    r2 = e64 / e128
    assert r1 > 3.5, f"32->64 order ratio {r1:.2f} (errs {e32:.2e}, {e64:.2e})"
    assert r2 > 3.5, f"64->128 order ratio {r2:.2f} (errs {e64:.2e}, {e128:.2e})"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
