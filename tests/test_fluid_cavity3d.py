"""MAC 3-D solver V&V (sprint-3 rung #2).

Two-stage verification, no external reference data needed:

1. z-invariant cross-verification (the hard gate).  With free-slip
   spanwise walls, a z-invariant 2-D cavity flow is an EXACT solution of
   the 3-D problem; the discrete steady state of the 3-D solver must then
   reproduce the validated 2-D solver (mac2d, Ghia-verified in sprint-2)
   plane by plane.  The steady state of the scheme is dt-independent
   (dt cancels from predictor+corrector at stationarity), so the two
   solvers are compared at their own steady states.  This checks every
   3-D mechanism -- predictors, 3-D projection, correctors -- against a
   trusted target at discretisation-identity level, far tighter than any
   published-table comparison.

2. full no-slip cubic cavity, physics assertions (no trusted digits from
   memory): the mid-plane circulation stays close to the 2-D solution
   (measured ~1.5% apart at Re=100 / 32^3 -- the end-wall effect is small
   at this Re and its SIGN is not a safe gate, so only proximity is
   asserted), the solution is mirror-symmetric about the mid-plane
   z = 1/2 (an exact property of the equations + BCs), and a genuine
   secondary spanwise flow w != 0 exists (it vanishes identically in the
   free-slip mode).  Published-table anchors (Ku 1987 /
   Albensoeder-Kuhlmann) can be added later through the Codex
   APPROX-then-verify channel.
"""

import numpy as np
import pytest

from simtalks.fluid.mac2d import MACSolver2D
from simtalks.fluid.mac3d import MACSolver3D

N = 32
RE = 100.0


@pytest.fixture(scope="module")
def solved_2d():
    s2 = MACSolver2D(N, RE)
    s3_dt = MACSolver3D(N, RE, spanwise="freeslip").dt
    s2.dt = s3_dt                     # same dt as the 3-D runs (cosmetic;
    info = s2.run_to_steady(steady_tol=1e-6)   # steady state is dt-free)
    assert info["residual"] < 1e-6
    return s2


@pytest.fixture(scope="module")
def solved_3d_freeslip():
    s3 = MACSolver3D(N, RE, spanwise="freeslip")
    info = s3.run_to_steady(steady_tol=1e-6)
    assert info["residual"] < 1e-6
    return s3


def test_3d_freeslip_reproduces_2d(solved_2d, solved_3d_freeslip):
    s2, s3 = solved_2d, solved_3d_freeslip
    u2 = s2.u.numpy()                  # (n+1, n)
    v2 = s2.v.numpy()                  # (n, n+1)
    u3 = s3.u.numpy()                  # (n+1, n, n)
    v3 = s3.v.numpy()                  # (n, n+1, n)
    w3 = s3.w.numpy()                  # (n, n, n+1)

    # no spanwise flow is generated from the z-invariant data
    assert float(np.abs(w3).max()) < 1e-9, np.abs(w3).max()

    # every z-plane carries the same 2-D field...
    for k in (0, N // 2, N - 1):
        du = float(np.abs(u3[:, :, k] - u2).max())
        dv = float(np.abs(v3[:, :, k] - v2).max())
        assert du < 2e-4 and dv < 2e-4, (k, du, dv)

    # ...and the planes agree with each other even tighter
    spread_u = float(np.abs(u3.max(axis=2) - u3.min(axis=2)).max())
    assert spread_u < 1e-9, spread_u


@pytest.fixture(scope="module")
def solved_3d_noslip():
    s3 = MACSolver3D(N, RE, spanwise="noslip")
    info = s3.run_to_steady(steady_tol=2e-6)
    assert info["residual"] < 2e-6
    return s3


def test_3d_noslip_physics(solved_2d, solved_3d_noslip):
    s2, s3 = solved_2d, solved_3d_noslip
    _, u_mid_3d = s3.centerline_u()
    _, u_2d = s2.centerline_u()
    umin3, umin2 = float(u_mid_3d.min()), float(u_2d.min())

    # mid-plane circulation close to 2-D (end-wall effect is ~1-2% at
    # Re=100; direction not asserted -- see module docstring)
    assert umin3 < 0.0
    assert abs(umin3 - umin2) < 0.05 * abs(umin2), (umin2, umin3)

    # mirror symmetry about z = 1/2 (u and v even, w odd)
    u3 = s3.u.numpy()
    w3 = s3.w.numpy()
    sym_u = float(np.abs(u3 - u3[:, :, ::-1]).max())
    asym_w = float(np.abs(w3 + w3[:, :, ::-1]).max())
    assert sym_u < 1e-6, sym_u
    assert asym_w < 1e-6, asym_w

    # genuine secondary spanwise flow exists under no-slip
    assert float(np.abs(w3).max()) > 1e-3


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
