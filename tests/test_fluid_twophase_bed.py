"""T0-15: two-phase transient solver -- 3-D fixed bed vs Ergun, and Umf.

Sprint-3 rung #3b.  A porosity slab (eps = 0.45 bed with smooth tanh edges,
eps = 1 above/below) sits in the column; the transient two-phase solver
(TwoPhaseFluid3D: FTCS + Patankar point-implicit drag + variable-coefficient
projection with open outlet) is marched to steady state and compared against
quasi-1D references that share only the closure FORMULA, not the solver path:

  - the exact quasi-1D solution of the model:  eps(y) v(y) = u_s, u = w = 0,
    dp/dy = -rho_f g - beta(eps) v / eps,  p(outlet) = 0 -- integrated by
    fine-grid quadrature on the analytic porosity profile;
  - the fluidisation criterion: Delta-p_excess(Umf) = (rho_p - rho_f) g
    int(1-eps) dy.  The solver's Delta-p(u_s) is fitted with the (exact)
    two-point quadratic form A u + B u^2 and its Umf root is compared with
    the quadrature+bisection reference.

The Patankar treatment is genuinely exercised: dt sits ORDERS above the
explicit drag stability scale rho_f eps / beta (asserted), which an explicit
source term could not survive.
"""

import math

import numpy as np
import pytest

from simtalks.fluid.two_phase import TwoPhaseFluid3D

RHO_F = 1000.0
MU_F = 1.0e-3
RHO_P = 2500.0
D_P = 5.0e-4
G = 9.81
EPS_BED = 0.45
N = 16
L = 1.0


def eps_profile(y, width=0.08):
    """Smooth slab: eps=1 outside [0.3, 0.7], EPS_BED inside."""
    s = 0.5 * (np.tanh((y - 0.3) / width) - np.tanh((y - 0.7) / width))
    return 1.0 - (1.0 - EPS_BED) * s


# the inlet pins the INTERSTITIAL velocity v = u_s; the column then carries
# the superficial flux q = eps(inlet cell) * u_s (the tanh tail makes the
# inlet cell porosity 0.9994, not exactly 1).  All references below use q
# so they are self-consistent with the solver's actual throughput.
def _q_inlet(u_s):
    return float(eps_profile(0.5 * (L / N))) * u_s


def beta_ergun(eps, speed):
    return (150.0 * (1.0 - eps) ** 2 * MU_F / (eps * D_P * D_P)
            + 1.75 * (1.0 - eps) * RHO_F * speed / D_P)


def _reference_pressure(u_s, ny=4000):
    """Fine-grid quadrature of the exact quasi-1D steady model."""
    q = _q_inlet(u_s)
    y = (np.arange(ny) + 0.5) * (L / ny)
    eps = eps_profile(y)
    v = q / eps
    dpdy = -RHO_F * G - beta_ergun(eps, v) * v / eps
    # integrate downward from p(L) = 0
    p = -np.cumsum(dpdy[::-1])[::-1] * (L / ny)
    return y, p


def _excess_dp_reference(u_s, ny=4000):
    q = _q_inlet(u_s)
    y = (np.arange(ny) + 0.5) * (L / ny)
    eps = eps_profile(y)
    v = q / eps
    return float(np.sum(beta_ergun(eps, v) * v / eps) * (L / ny))


def _excess_dp_discrete(s, u_s):
    """Discrete-consistent reference: rebuild the solver's own steady force
    balance (face porosities, face-averaged beta from cell speeds) in
    float64 numpy.  Tests the momentum/drag/projection MACHINERY at
    near-round-off level, independent of how well n cells resolve the
    porosity profile (that part is covered by the analytic quadrature with
    a resolution-limited tolerance)."""
    ey = s.eps_y.numpy()[0, :, 0]               # (n+1,) uniform in x,z
    ec = s.eps.numpy()[0, :, 0]                 # (n,)
    q = ey[0] * u_s
    n = s.n
    # cell-centred speed exactly as _beta_gidaspow sees it (face average)
    v_face = q / ey
    speed_c = 0.5 * (v_face[:-1] + v_face[1:])
    beta_c = beta_ergun(ec, speed_c)
    dp = 0.0
    for j in range(1, n):                       # interior y-faces
        beta_f = 0.5 * (beta_c[j - 1] + beta_c[j])
        dp += s.h * beta_f * q / ey[j] ** 2
    return float(dp)


def _bed_solver(u_s):
    s = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D_P, u_s, g=G)
    yc = (np.arange(N) + 0.5) * s.h
    eps_1d = eps_profile(yc)
    eps_3d = np.broadcast_to(eps_1d[None, :, None], (N, N, N)).copy()
    s.set_porosity(eps_3d)
    return s


@pytest.fixture(scope="module")
def steady_bed():
    u_s = 0.002                                  # below Umf (~3.9 mm/s)
    s = _bed_solver(u_s)
    info = s.run_to_steady(steady_tol=1e-7, max_steps=20000, check_every=50)
    assert info["residual"] < 1e-7, info
    return s, u_s


def test_t0_15_patankar_regime(steady_bed):
    s, u_s = steady_bed
    beta_bed = beta_ergun(EPS_BED, u_s / EPS_BED)
    tau_drag = RHO_F * EPS_BED / beta_bed
    assert s.dt / tau_drag > 10.0, (s.dt, tau_drag)


def test_t0_15_quasi_1d_exactness(steady_bed):
    s, u_s = steady_bed
    # no transverse flow appears (bar = fp64 round-off floor: the pressure
    # field is O(1e4) Pa, so gradient-difference noise lands at ~1e-12 m/s)
    assert float(np.abs(s.u.numpy()).max()) < 1e-8 * u_s
    assert float(np.abs(s.w.numpy()).max()) < 1e-8 * u_s
    # mass: superficial flux eps*v constant through the whole column at the
    # inlet throughput q (projection-enforced, so this is tight)
    flux = s.superficial_flux_profile()
    q = _q_inlet(u_s)
    # projection-enforced conservation; bar = same fp64 round-off floor
    assert float(np.abs(flux - q).max()) < 1e-7 * u_s, flux


def test_t0_15_pressure_profile_vs_quadrature(steady_bed):
    s, u_s = steady_bed
    p_num = s.pressure_profile()
    y_ref, p_ref = _reference_pressure(u_s)
    yc = (np.arange(N) + 0.5) * s.h
    p_ref_c = np.interp(yc, y_ref, p_ref)
    scale = p_ref.max() - p_ref.min()            # ~ full column drop
    err = float(np.abs(p_num - p_ref_c).max()) / scale
    assert err < 0.02, f"pressure profile max dev {err:.4f} of column drop"


def test_t0_15_umf_against_quadrature_bisection():
    # two-point exact fit of dp_excess(u) = A u + B u^2 from the solver
    us_lo, us_hi = 0.0015, 0.0035
    dps = []
    for u_s in (us_lo, us_hi):
        s = _bed_solver(u_s)
        info = s.run_to_steady(steady_tol=1e-7, max_steps=20000,
                               check_every=50)
        assert info["residual"] < 1e-7, info
        p_in = float(s.pressure_profile()[0])
        # remove hydrostatic part (column of fluid, inlet centre to outlet)
        hydro = RHO_F * G * (L - 0.5 * s.h)
        dp_x = p_in - hydro
        # machinery check: the solver's excess drop must match its OWN
        # discrete force balance to high accuracy
        dp_disc = _excess_dp_discrete(s, u_s)
        assert abs(dp_x - dp_disc) < 3e-3 * dp_disc, (dp_x, dp_disc)
        dps.append(dp_x)
    M = np.array([[us_lo, us_lo ** 2], [us_hi, us_hi ** 2]])
    A_fit, B_fit = np.linalg.solve(M, np.array(dps))

    # weight criterion and references on the same analytic profile
    ny = 4000
    y = (np.arange(ny) + 0.5) * (L / ny)
    w_excess = (RHO_P - RHO_F) * G * float(
        np.sum(1.0 - eps_profile(y)) * (L / ny))

    # solver-fitted Umf
    umf_fit = (-A_fit + math.sqrt(A_fit ** 2 + 4.0 * B_fit * w_excess)) / (
        2.0 * B_fit)

    # independent reference: bisection on the quadrature of the closure
    lo, hi = 1e-5, 0.1
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _excess_dp_reference(mid) > w_excess:
            hi = mid
        else:
            lo = mid
    umf_ref = 0.5 * (lo + hi)

    # n=16 resolves the tanh bed edges with ~1.3 cells, which biases the
    # excess drop by ~4%; the bar below is resolution-limited, NOT solver
    # accuracy (machinery is pinned to 0.3% by the discrete-consistent
    # check above, and the operator itself is grid-convergent per the
    # var-GMG second-order MMS)
    assert abs(umf_fit - umf_ref) < 0.06 * umf_ref, (umf_fit, umf_ref)
    # magnitude sanity: hundreds-of-microns glass beads in water fluidise
    # at a few mm/s
    assert 1e-3 < umf_ref < 1e-2, umf_ref


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
