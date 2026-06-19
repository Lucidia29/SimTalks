"""T0-9/T0-10: parallel-bond model (Potyondy & Cundall 2004).

T0-9  bonded cantilever static deflection vs Euler-Bernoulli.
      A chain of N spheres (segment length 2R) bonded in a line, root fixed,
      loaded by gravity. Discrete-joint beam with joint stiffness
      k_theta = bond_kn * I_b maps to continuum EI = bond_kn * I_b * 2R.
      Tip deflection (uniform load): delta = q L^4 / (8 EI).

T0-10 tensile failure exactness: two bonded spheres pulled apart break when
      sigma = Fn/A reaches bond_sigma_c; measured break force within a few %
      of sigma_c * A (tolerance covers one-step overshoot at loading rate).
      Plus: overloaded cantilever breaks at the root (max bending stress).
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import (DEMSolver, FIX_TRANSLATION, FIX_ROTATION, BOND_BROKEN,
                         stable_timestep)

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
G = 9.81


def _chain(n_seg, bond_kn, sigma_c=1e30, tau_c=1e30, damping=40.0,
           gravity=(0.0, -G, 0.0)):
    """Horizontal bonded chain along +x, first sphere fully fixed."""
    n = n_seg
    x = np.zeros((n, 3))
    x[:, 0] = 0.1 + np.arange(n) * 2.0 * R
    x[:, 1] = 0.5
    x[:, 2] = 0.1
    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=1e4,
                 cn=2.0 * 0.3 * math.sqrt(1e4 * MASS / 2.0),
                 bond_kn=bond_kn, bond_ks=0.4 * bond_kn,
                 bond_sigma_c=sigma_c, bond_tau_c=tau_c,
                 global_damping=damping, gravity=gravity)
    flags = np.zeros(n, dtype=np.int32)
    flags[0] = FIX_TRANSLATION | FIX_ROTATION
    sim.set_state(x=x, v=np.zeros((n, 3)), flags=flags)
    nb = sim.bond_particles(gap_factor=0.05)
    assert nb == n - 1, f"expected {n-1} bonds, created {nb}"
    return sim, x


def test_t0_9_bonded_cantilever_euler_bernoulli():
    n_seg = 11                     # 1 fixed root + 10 free segments
    bond_kn = 2e9                  # Pa/m
    i_b = 0.25 * math.pi * R**4
    ei = bond_kn * i_b * 2.0 * R   # continuum bending stiffness
    # free length: tip-center minus root-center
    length = (n_seg - 1) * 2.0 * R
    q = MASS * G / (2.0 * R)       # weight per unit length
    delta_eb = q * length**4 / (8.0 * ei)

    sim, x0 = _chain(n_seg, bond_kn)
    k_ax = bond_kn * math.pi * R * R
    dt = 0.15 * math.sqrt((MASS / 2.0) / k_ax)
    # relax to statics under strong global damping
    prev_tip = None
    for cycle in range(200):
        for _ in range(2000):
            sim.step(dt)
        tip = sim.get_state()[0][-1][1]
        if prev_tip is not None and abs(tip - prev_tip) < 1e-7:
            break
        prev_tip = tip
    ke = sim.energy()["ke"]
    assert ke < 1e-9, f"not static, KE={ke:.2e}"

    delta_sim = x0[-1][1] - sim.get_state()[0][-1][1]

    # exact reference for the DISCRETE joint-spring chain (what the code
    # implements): joint j carries moment M_j = m g R s^2 (s = joints to tip),
    # rotation M_j / k_theta, tip drop = sum theta_j * lever; plus shear
    # spring compliance. Derived in closed form:
    s = np.arange(1, n_seg)
    k_theta = bond_kn * i_b
    delta_disc = (MASS * G * R**2 / k_theta) * float(np.sum(s**2 * (2*s - 1)))
    delta_disc += MASS * G * float(np.sum(s)) / (0.4 * bond_kn * math.pi * R**2)
    err_disc = abs(delta_sim - delta_disc) / delta_disc
    assert err_disc < 0.02, (
        f"tip deflection {delta_sim*1e3:.3f} mm vs discrete-exact "
        f"{delta_disc*1e3:.3f} mm ({err_disc*100:.1f}%)")

    # continuum Euler-Bernoulli reference differs by O(1/N) discretization
    # (~13% at N=10, shrinks with refinement) — documented, loose gate
    err_eb = abs(delta_sim - delta_eb) / delta_eb
    assert err_eb < 0.15, (
        f"tip deflection {delta_sim*1e3:.3f} mm vs EB {delta_eb*1e3:.3f} mm "
        f"({err_eb*100:.1f}%)")
    assert sim.bond_count() == n_seg - 1, "no bond should break"


def test_t0_10_tensile_break_force():
    sigma_c = 1e5                 # Pa
    bond_kn = 2e8
    area = math.pi * R * R
    f_break_ana = sigma_c * area

    n = 2
    x = np.array([[0.5, 0.5, 0.5], [0.5 + 2 * R, 0.5, 0.5]])
    # pull via a ramped global "gravity" along +x; sphere 0 is fully fixed,
    # so the body force loads only sphere 1 and hence the bond
    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=1e4, bond_kn=bond_kn,
                 bond_sigma_c=sigma_c, global_damping=200.0,
                 gravity=(0.0, 0.0, 0.0))
    flags = np.array([FIX_TRANSLATION | FIX_ROTATION, 0], dtype=np.int32)
    sim.set_state(x=x, v=np.zeros((n, 3)), flags=flags)
    assert sim.bond_particles() == 1

    # quasi-static load ramp, settling at each level
    k_ax = bond_kn * area
    dt = 0.1 * math.sqrt(MASS / k_ax)
    f_step = f_break_ana / 400.0
    applied = 0.0
    broke_at = None
    for macro in range(800):
        applied = f_step * (macro + 1)
        sim.gravity = type(sim.gravity)(applied / MASS, 0.0, 0.0)
        for _ in range(300):     # settle at this load level
            sim.step(dt)
        if sim.bond_count() == 0:
            broke_at = applied
            break
    assert broke_at is not None, "bond never broke"
    err = abs(broke_at - f_break_ana) / f_break_ana
    assert err < 0.03, (
        f"break force {broke_at:.4f} N vs analytic {f_break_ana:.4f} N "
        f"({err*100:.1f}%)")
    # broken marker present on both sides
    ids = sim.b_ids.numpy()
    assert (ids == BOND_BROKEN).sum() == 2


def test_t0_10_overloaded_cantilever_breaks_at_root():
    # low bending strength so gravity snaps the beam; max moment is at root
    sigma_c = 4e4
    sim, _ = _chain(8, bond_kn=2e9, sigma_c=sigma_c, damping=5.0)
    k_ax = 2e9 * math.pi * R * R
    dt = 0.15 * math.sqrt((MASS / 2.0) / k_ax)
    for _ in range(60000):
        sim.step(dt)
        if sim.bond_count() < 7:
            break
    ids = sim.b_ids.numpy()
    assert sim.bond_count() < 7, "expected at least one bond to break"
    # the root bond (slot of particle 0) must be among the broken
    assert (ids[0] == BOND_BROKEN).any() or (ids[1] == BOND_BROKEN).any(), \
        "break did not occur at the root region"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
