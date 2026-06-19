"""T0-17: two-way unresolved CFD-DEM closure (rung #4 / MVP).

Three independent rungs, no external data:

  1. P2G correctness + determinism: on a frozen simple-cubic lattice the
     hash-grid-gather porosity is EXACT per cell (8 particles per fluid
     cell by construction), and two independent builds agree bit-for-bit
     (deterministic gather order -- the atomic-free redline);
  2. single-sphere suspension (dilute limit, analytic): an upflow at the
     Schiller-Naumann terminal velocity suspends a free sphere -- in the
     eps -> 1 limit the Gidaspow Wen-Yu branch reduces analytically to the
     standalone SN single-sphere drag validated in T0-13, and the pressure
     -gradient force supplies exactly the hydrostatic buoyancy.  The full
     two-way chain (P2G -> fluid step -> G2P -> DEM motion) must keep the
     sphere hovering;
  3. small fluidised bed (the "particles really fluidise" anchor): a 512-
     sphere bed at u_s ~ 2 Umf must mobilise (particles displace), and the
     time-averaged excess pressure drop must equal the bed's buoyant
     weight per unit area -- the defining force balance of fluidisation
     (Ergun-independent: it is a global momentum audit).
"""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver, WALLS_ALL, FIX_TRANSLATION, FIX_ROTATION
from simtalks.fluid.two_phase import TwoPhaseFluid3D
from simtalks.coupling import FluidDEMCoupling

RHO_F = 1000.0
MU_F = 1.0e-3
RHO_P = 2500.0
G = 9.81


def _device():
    """Run on the GPU when present (so the GPU gate actually exercises the
    P2G / G2P / two-phase kernels), else CPU.  Two-way coupling requires
    sim and fluid on the SAME device (FluidDEMCoupling.register_fields
    guards this), so every constructor here takes the same value -- the
    same device-adaptive pattern as tests/test_mbd_coupling.py."""
    wp.init()
    return "cuda" if wp.is_cuda_available() else "cpu"


def _mass(r, rho=RHO_P):
    return 4.0 / 3.0 * math.pi * r ** 3 * rho


# -------------------------------------------------------------------------
# 1. P2G exactness + bit-level determinism
# -------------------------------------------------------------------------

def _lattice_setup():
    """8x8x8 fluid grid, h = 2 mm; SC particle lattice a = 1 mm -> exactly
    8 particle centres per fluid cell."""
    n, L = 8, 0.016
    r = 4.0e-4                                  # a = 2.5 r, no contacts
    xs = []
    for i in range(16):
        for j in range(16):
            for k in range(16):
                xs.append([(i + 0.5) * 1e-3, (j + 0.5) * 1e-3,
                           (k + 0.5) * 1e-3])
    dev = _device()
    sim = DEMSolver(n=len(xs), radius=r, mass=_mass(r),
                 box_lo=(0, 0, 0), box_hi=(L, L, L),
                 model="linear", kn=1e3, cn=0.0, mu=0.0,
                 open_faces=WALLS_ALL, gravity=(0.0, 0.0, 0.0), device=dev)
    sim.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * len(xs),
                  flags=[FIX_TRANSLATION | FIX_ROTATION] * len(xs))
    fluid = TwoPhaseFluid3D(n, L, RHO_F, MU_F, 2 * r, u_superficial=0.0,
                            g=G, device=dev)
    coup = FluidDEMCoupling(fluid, n_sub=1)
    sim.attach_plugin(coup)
    sim.step(1e-5)                              # one step -> one P2G+CFD
    return sim, fluid, coup, r


def test_t0_17_p2g_exact_and_deterministic():
    sim1, fluid1, coup1, r = _lattice_setup()
    eps1 = fluid1.eps.numpy()
    eps_exact = 1.0 - 8.0 * (4.0 / 3.0 * math.pi * r ** 3) / (2e-3) ** 3
    # rtol at fp32 accumulation precision (DEM state is fp32); the
    # determinism assertion below is the bit-level one
    assert np.allclose(eps1, eps_exact, rtol=1e-6), (
        eps1.min(), eps1.max(), eps_exact)
    assert coup1.clamp_count() == 0
    # frozen, zero-velocity lattice -> particle-velocity field is zero
    assert float(np.abs(fluid1.vp_cy.numpy()).max()) == 0.0

    # bit-level determinism across two independent builds
    sim2, fluid2, _, _ = _lattice_setup()
    assert np.array_equal(eps1, fluid2.eps.numpy())


# -------------------------------------------------------------------------
# 2. single-sphere suspension at the SN terminal velocity
# -------------------------------------------------------------------------

def _sn_terminal_bisection(r, rho_p, rho_f, mu):
    d = 2.0 * r
    weight = 4.0 / 3.0 * math.pi * r ** 3 * (rho_p - rho_f) * G

    def residual(v):
        re = rho_f * d * v / mu
        return 3.0 * math.pi * mu * d * v * (1.0 + 0.15 * re ** 0.687) \
            - weight

    lo, hi = 1e-9, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_t0_17_single_sphere_suspension():
    r = 1.0e-4                                   # d = 200 um (T0-13 case)
    v_t = _sn_terminal_bisection(r, RHO_P, RHO_F, MU_F)   # ~0.023 m/s

    n, L = 8, 0.02
    dev = _device()
    fluid = TwoPhaseFluid3D(n, L, RHO_F, MU_F, 2 * r, u_superficial=v_t,
                            g=G, device=dev)
    # spin the fluid up to its steady upflow before coupling
    info = fluid.run_to_steady(steady_tol=1e-7, max_steps=20000,
                               check_every=50)
    assert info["residual"] < 1e-7

    sim = DEMSolver(n=1, radius=r, mass=_mass(r),
                 box_lo=(0, 0, 0), box_hi=(L, L, L),
                 model="linear", kn=1e3, cn=0.0, mu=0.0,
                 open_faces=WALLS_ALL, gravity=(0.0, -G, 0.0), device=dev)
    y0 = 0.5 * L
    sim.set_state(x=[[0.5 * L, y0, 0.5 * L]], v=[[0.0, 0.0, 0.0]])
    coup = FluidDEMCoupling(fluid, n_sub=20)
    sim.attach_plugin(coup)

    dt = 1e-4                                    # tau_p ~ 5.6e-3 s >> dt
    for _ in range(3000):                        # 0.3 s
        sim.step(dt)

    vel = sim.v.numpy()[0]
    pos = sim.x.numpy()[0]
    d = 2.0 * r
    # hovers: residual velocity well below the terminal scale, drift
    # bounded by a couple of diameters over 0.3 s (PCM porosity bias is
    # ~1% of v_t at this cell loading)
    assert abs(vel[1]) < 0.05 * v_t, (vel, v_t)
    assert abs(pos[1] - y0) < 3.0 * d, (pos[1] - y0, d)
    assert abs(vel[0]) < 0.02 * v_t and abs(vel[2]) < 0.02 * v_t
    # the dilute-limit Reynolds diagnostic matches the SN reference
    re_ref = RHO_F * d * v_t / MU_F
    assert abs(coup.reynolds(sim)[0] - re_ref) < 0.1 * re_ref


# -------------------------------------------------------------------------
# 3. small fluidised bed: motion + global force balance
# -------------------------------------------------------------------------

def test_t0_17_small_bed_fluidises():
    n, L = 8, 0.0168
    h = L / n                                    # 2.1 mm
    r = 5.0e-4                                   # d = 1 mm glass
    a = 1.05e-3                                  # SC spacing, eps ~ 0.55
    xs = []
    for j in range(8):                           # 8 layers -> 512 spheres
        for i in range(16):
            for k in range(16):
                xs.append([(i + 0.5) * a, (j + 0.5) * a, (k + 0.5) * a])
    n_p = len(xs)
    vol_p = 4.0 / 3.0 * math.pi * r ** 3

    # Umf from the Ergun balance at the lattice porosity
    eps_bed = 1.0 - vol_p / a ** 3

    def ergun_balance(u):
        return (150.0 * MU_F * (1.0 - eps_bed) ** 2 * u
                / (eps_bed ** 3 * (2 * r) ** 2)
                + 1.75 * RHO_F * (1.0 - eps_bed) * u ** 2
                / (eps_bed ** 3 * 2 * r)) \
            - (1.0 - eps_bed) * (RHO_P - RHO_F) * G

    lo_u, hi_u = 1e-6, 1.0
    for _ in range(100):
        mid = 0.5 * (lo_u + hi_u)
        if ergun_balance(mid) > 0.0:
            hi_u = mid
        else:
            lo_u = mid
    umf = 0.5 * (lo_u + hi_u)
    u_s = 2.0 * umf

    dev = _device()
    fluid = TwoPhaseFluid3D(n, L, RHO_F, MU_F, 2 * r, u_superficial=u_s,
                            g=G, device=dev)
    # frictionless particles: in a column only ~16 d wide, friction routes
    # a Janssen-style share of the bed weight into the side walls (measured
    # ~35% at mu=0.3), which is real physics but contaminates THIS anchor's
    # purpose -- a clean global momentum audit where the fluid must carry
    # the full buoyant weight
    sim = DEMSolver(n=n_p, radius=r, mass=_mass(r),
                 box_lo=(0, 0, 0), box_hi=(L, L, L),
                 model="linear", kn=1e3, cn=0.02, mu=0.0,
                 open_faces=WALLS_ALL, gravity=(0.0, -G, 0.0), device=dev)
    sim.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * n_p)
    coup = FluidDEMCoupling(fluid, n_sub=40, eps_min=0.30)
    sim.attach_plugin(coup)

    x0 = np.array(xs)
    dt = 5e-6
    n_steps = 50000                              # 0.25 s
    sample_every = 500
    p_excess = []
    v_bed = []
    # excess pressure AT THE INLET FACE: the first cell centre sits h/2
    # INSIDE the bed, so p[0] misses half a cell of bed pressure drop
    # (~12% here) -- extrapolate to the face (second order; the in-bed
    # gradient is uniform), and subtract the full-column hydrostatic head
    hydro_face = RHO_F * G * L
    for s_i in range(n_steps):
        sim.step(dt)
        if s_i % sample_every == 0 and s_i > 0.5 * n_steps:
            prof = fluid.pressure_profile()
            p_face = 1.5 * float(prof[0]) - 0.5 * float(prof[1])
            p_excess.append(p_face - hydro_face)
            v_bed.append(float(sim.v.numpy()[:, 1].mean()))

    # fluidised, not packed: above Umf the bed EXPANDS toward its
    # equilibrium height (the time series of the mean particle velocity
    # decelerates smoothly through zero as the suspension equilibrates --
    # the steady fluidised state hovers, it does not keep rising), so the
    # super-Umf signatures are the risen bed top and real displacements;
    # the sub-Umf control below shows neither
    y95 = float(np.percentile(sim.x.numpy()[:, 1], 95))
    y95_0 = float(np.percentile(x0[:, 1], 95))
    assert y95 > y95_0 + 2e-4, (y95, y95_0)      # bed top rose >= 0.2 mm
    # uniform-expansion displacement field: ~0 at the distributor, largest
    # at the bed top (measured 24 um -> 570 um bottom-to-top in 0.25 s)
    disp = np.linalg.norm(sim.x.numpy() - x0, axis=1)
    assert float(disp.max()) > r, disp.max()
    print(f"bed top {y95_0*1e3:.2f} -> {y95*1e3:.2f} mm; "
          f"v_bed first/last {v_bed[0]:+.4f}/{v_bed[-1]:+.4f} m/s")

    # global force balance: time-averaged excess pressure drop carries the
    # bed's buoyant weight (the defining fluidisation criterion)
    w_over_a = n_p * vol_p * (RHO_P - RHO_F) * G / (L * L)
    dp_mean = float(np.mean(p_excess))
    assert abs(dp_mean - w_over_a) < 0.10 * w_over_a, (dp_mean, w_over_a)

    # bed did not collapse through the floor / blow out of the box
    y = sim.x.numpy()[:, 1]
    assert y.min() > 0.0 and y.max() < L
    # porosity clamping is LOUD (I-3) and statistically rare: PCM cells at
    # h ~ 2d hold ~8 particles, so settling/fluidising fluctuations dip a
    # small fraction of cell-steps under the floor -- bounded, never silent
    n_p2g = n_steps // 40 + 1
    frac = coup.clamp_count() / (n_p2g * n ** 3)
    print(f"porosity clamps: {coup.clamp_count()} ({frac:.2%} of cell-steps)")
    assert frac < 0.01, frac

    # ---- control: the same bed BELOW Umf stays packed -------------------
    fluid2 = TwoPhaseFluid3D(n, L, RHO_F, MU_F, 2 * r,
                             u_superficial=0.4 * umf, g=G, device=dev)
    sim2 = DEMSolver(n=n_p, radius=r, mass=_mass(r),
                  box_lo=(0, 0, 0), box_hi=(L, L, L),
                  model="linear", kn=1e3, cn=0.02, mu=0.0,
                  open_faces=WALLS_ALL, gravity=(0.0, -G, 0.0), device=dev)
    sim2.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * n_p)
    coup2 = FluidDEMCoupling(fluid2, n_sub=40, eps_min=0.30)
    sim2.attach_plugin(coup2)
    p2 = []
    for s_i in range(20000):                     # 0.1 s
        sim2.step(dt)
        if s_i % sample_every == 0 and s_i > 10000:
            prof = fluid2.pressure_profile()
            p2.append(1.5 * float(prof[0]) - 0.5 * float(prof[1])
                      - hydro_face)
    v_mean2 = float(sim2.v.numpy()[:, 1].mean())
    assert abs(v_mean2) < 2e-4, v_mean2          # packed: no net motion
    # packed bed top does NOT rise (it settles slightly into the gaps)
    y95_2 = float(np.percentile(sim2.x.numpy()[:, 1], 95))
    assert y95_2 <= y95_0 + 1e-5, (y95_2, y95_0)
    # sub-Umf drop is well below the bed weight (Ergun fixed-bed regime)
    assert float(np.mean(p2)) < 0.75 * w_over_a, (np.mean(p2), w_over_a)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
