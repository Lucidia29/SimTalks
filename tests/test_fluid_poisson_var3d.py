"""Variable-coefficient GMG V&V (sprint-3 rung #3a).

div( c grad p ) = b, pure Neumann, on the unit cube -- the operator of the
two-phase (porosity-weighted) pressure projection.

Checks:
  1. constant-coefficient consistency: with c = 1 the discretisation
     reduces EXACTLY to the validated 7-point Laplacian (harmonic mean of
     equal values is the value; wall faces 0 = dropped stencil legs), so
     the MMS error must match PoissonGMG3D to near round-off;
  2. manufactured solution with smoothly varying c:
         p = cos(pi x) cos(pi y) cos(pi z),  c = 1 + 0.3 cos(pi x)
         b = c lap p + dc/dx dp/dx     (analytic, zero mean, dp/dn = 0)
     algebraic convergence + clean second order (16 -> 32 -> 64);
  3. porosity-magnitude stress: c spanning [0.1, 1.9] (19:1 ratio, far
     wider than any physical porosity field) still converges with an
     h-independent cycle count.
"""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.fluid.poisson_gmg import PoissonGMG3D, PoissonGMGVar3D


def _dev():
    wp.init()
    return "cuda" if wp.is_cuda_available() else "cpu"


def _grid(n):
    h = 1.0 / n
    xs = (np.arange(n) + 0.5) * h
    return h, np.meshgrid(xs, xs, xs, indexing="ij")


def _mms_var(n, amp=0.3):
    h, (X, Y, Z) = _grid(n)
    p = np.cos(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    c = 1.0 + amp * np.cos(np.pi * X)
    dpdx = -np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    dcdx = -amp * np.pi * np.sin(np.pi * X)
    b = c * (-3.0 * np.pi ** 2 * p) + dcdx * dpdx
    return h, p, c, b


def _solve_var(n, c, b, h, tol=1e-10, max_cycles=60):
    wp.init()
    s = PoissonGMGVar3D(n, h, device=_dev())
    s.set_coefficients(wp.array(c, dtype=wp.float64, device=_dev()))
    p_wp, info = s.solve(wp.array(b, dtype=wp.float64, device=_dev()),
                         tol=tol, max_cycles=max_cycles)
    return p_wp.numpy(), info


def _err(p_num, p_exact):
    a = p_num - p_num.mean()
    e = p_exact - p_exact.mean()
    return math.sqrt(np.mean((a - e) ** 2))


def test_var3d_constant_coeff_matches_laplacian():
    n = 32
    h, (X, Y, Z) = _grid(n)
    p_exact = np.cos(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    b = -3.0 * np.pi ** 2 * p_exact

    p_var, info_var = _solve_var(n, np.ones((n, n, n)), b, h)
    assert info_var["converged"]

    s_const = PoissonGMG3D(n, h, device=_dev())
    p_const, info_const = s_const.solve(
        wp.array(b, dtype=wp.float64, device=_dev()), tol=1e-10)
    assert info_const["converged"]

    # identical operator -> identical solution to solver-tolerance level
    d = np.abs((p_var - p_var.mean()) - (p_const.numpy()
                                         - p_const.numpy().mean())).max()
    assert d < 1e-9, d
    # and the same discretisation error vs the exact field
    assert abs(_err(p_var, p_exact) / _err(p_const.numpy(), p_exact)
               - 1.0) < 1e-6


def test_var3d_mms_second_order():
    errs = {}
    cycles = {}
    for n in (16, 32, 64):
        h, p_exact, c, b = _mms_var(n)
        p, info = _solve_var(n, c, b, h)
        assert info["converged"], (n, info)
        errs[n] = _err(p, p_exact)
        cycles[n] = info["cycles"]
    r1 = errs[16] / errs[32]
    r2 = errs[32] / errs[64]
    assert r1 > 3.5, f"16->32 ratio {r1:.2f} ({errs})"
    assert r2 > 3.5, f"32->64 ratio {r2:.2f} ({errs})"
    # multigrid hallmark on the variable operator too
    assert cycles[64] <= cycles[16] + 4, cycles


def test_var3d_strong_variation_converges():
    n = 32
    h, p_exact, c, b = _mms_var(n, amp=0.9)        # c in [0.1, 1.9]
    p, info = _solve_var(n, c, b, h)
    assert info["converged"], info
    assert info["rel_residual"] < 1e-10
    assert info["cycles"] <= 30, info["cycles"]
    # still second-order accurate at this resolution (sanity magnitude)
    assert _err(p, p_exact) < 5e-3


def test_var3d_requires_coefficients():
    s = PoissonGMGVar3D(8, 1.0 / 8, device=_dev())
    b = wp.zeros((8, 8, 8), dtype=wp.float64, device=_dev())
    with pytest.raises(RuntimeError):
        s.solve(b)


def test_var3d_top_open_dirichlet_mms():
    """Open-outlet variant: p = 0 on the y = 1 face (Dirichlet), zero flux
    elsewhere.  Exact field p = cos(pi x) cos(pi y / 2) cos(pi z) satisfies
    exactly these BCs; lap p = -(9 pi^2 / 4) p.  The system is non-singular,
    so no gauge fixing -- the ABSOLUTE solution must match, second order."""
    errs = {}
    for n in (16, 32, 64):
        h, (X, Y, Z) = _grid(n)
        p_exact = (np.cos(np.pi * X) * np.cos(0.5 * np.pi * Y)
                   * np.cos(np.pi * Z))
        b = -(9.0 * np.pi ** 2 / 4.0) * p_exact
        wp.init()
        s = PoissonGMGVar3D(n, h, device=_dev(), top_open=True)
        s.set_coefficients(wp.array(np.ones((n, n, n)), dtype=wp.float64,
                                    device=_dev()))
        p_wp, info = s.solve(wp.array(b, dtype=wp.float64, device=_dev()),
                             tol=1e-10, max_cycles=60)
        assert info["converged"], (n, info)
        # absolute comparison -- no mean removal (non-singular system)
        errs[n] = math.sqrt(np.mean((p_wp.numpy() - p_exact) ** 2))
    r1, r2 = errs[16] / errs[32], errs[32] / errs[64]
    assert r1 > 3.5, f"16->32 ratio {r1:.2f} ({errs})"
    assert r2 > 3.5, f"32->64 ratio {r2:.2f} ({errs})"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
