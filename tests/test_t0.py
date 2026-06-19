"""T0 gate tests — analytic verification cases.

References (public literature only):
  T0-1: elementary kinematics
  T0-2: restitution-damping relation for linear spring-dashpot,
        Schwager & Poschel, Granular Matter 9, 465 (2007)
  T0-3: Hertz impact theory, Hertz (1882); Johnson, Contact Mechanics (1985)
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

RHO = 2500.0
R = 0.01
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO  # 1.04720e-2 kg


def test_t0_1_free_fall():
    """Gravity integration: semi-implicit Euler vs closed-form discrete solution."""
    g = 9.81
    dt = 1e-4
    n_steps = 5000
    T = dt * n_steps

    sim = DEMSolver(open_faces=(False,) * 6, 
        n=1, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(100.0, 100.0, 100.0),
        model="linear", kn=1e5, cn=0.0, mu=0.0, ct=0.0,
        gravity=(0.0, -g, 0.0),
    )
    # keep coordinates O(1) so fp32 accumulation noise stays well under tolerance
    y0 = 2.0
    sim.set_state(x=[[1.0, y0, 1.0]], v=[[0.0, 0.0, 0.0]])
    for _ in range(n_steps):
        sim.step(dt)

    x, v = sim.get_state()
    vy = v[0][1]
    y = x[0][1]

    # velocity: exact for symplectic Euler under constant acceleration
    vy_exact = -g * T
    assert abs(vy - vy_exact) / abs(vy_exact) < 1e-4

    # position: closed-form discrete solution of the scheme
    # y_n = y0 - g dt^2 n(n+1)/2
    y_discrete = y0 - g * dt * dt * n_steps * (n_steps + 1) / 2.0
    assert abs(y - y_discrete) / abs(y0 - y_discrete) < 1e-4

    # position vs continuum: documents the O(dt) global bias of the scheme
    y_cont = y0 - 0.5 * g * T * T
    assert abs(y - y_cont) / abs(y0 - y_cont) < 1e-3


def test_t0_2_restitution_linear():
    """Sphere-wall normal impact, linear spring-dashpot.

    Analytic: e = exp(-pi*gamma/omega_d), gamma = cn/(2 m), omega_d = sqrt(kn/m - gamma^2).
    """
    kn = 1e5
    zeta = 0.1
    cn = 2.0 * zeta * math.sqrt(kn * MASS)
    gamma = cn / (2.0 * MASS)
    omega_d = math.sqrt(kn / MASS - gamma * gamma)
    e_ana = math.exp(-math.pi * gamma / omega_d)

    v0 = 1.0
    gap = 1e-4
    dt = 1e-6
    # approach + contact (~pi/omega_d) + exit, with margin
    n_steps = int((gap / v0 + 2.0 * math.pi / omega_d) / dt)

    sim = DEMSolver(open_faces=(False,) * 6, 
        n=1, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=kn, cn=cn, mu=0.0, ct=0.0,
        gravity=(0.0, 0.0, 0.0),
    )
    sim.set_state(x=[[0.5, R + gap, 0.5]], v=[[0.0, -v0, 0.0]])
    for _ in range(n_steps):
        sim.step(dt)

    _, v = sim.get_state()
    e_sim = v[0][1] / v0
    assert e_sim > 0.0, "sphere did not rebound"
    assert abs(e_sim - e_ana) / e_ana < 0.01, f"e_sim={e_sim:.5f} e_ana={e_ana:.5f}"


def test_t0_3_hertz_impact():
    """Two-sphere head-on elastic Hertz impact: max overlap and contact time.

    delta_max = (15 m_eff v^2 / (16 E* sqrt(R_eff)))^(2/5)
    t_c = 2.94328 * delta_max / v
    """
    e_star = 1e7
    m_eff = MASS / 2.0
    r_eff = R / 2.0
    v_rel = 1.0

    delta_max_ana = (15.0 * m_eff * v_rel**2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4
    t_c_ana = 2.94328 * delta_max_ana / v_rel

    gap = 2e-4
    dt = 2e-6

    sim = DEMSolver(open_faces=(False,) * 6, 
        n=2, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(1.0, 1.0, 1.0),
        model="hertz", e_star=e_star, beta=0.0, mu=0.0, ct=0.0,
        gravity=(0.0, 0.0, 0.0),
    )
    x1 = 0.5 - R - gap / 2.0
    x2 = 0.5 + R + gap / 2.0
    sim.set_state(
        x=[[x1, 0.5, 0.5], [x2, 0.5, 0.5]],
        v=[[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
    )

    n_steps = int((gap / v_rel + 1.5 * t_c_ana) / dt)
    delta_max = 0.0
    contact_steps = 0
    for _ in range(n_steps):
        sim.step(dt)
        x, _ = sim.get_state()
        delta = 2.0 * R - (x[1][0] - x[0][0])
        if delta > 0.0:
            contact_steps += 1
            delta_max = max(delta_max, delta)

    t_c_sim = contact_steps * dt
    assert abs(delta_max - delta_max_ana) / delta_max_ana < 0.01, (
        f"delta_max sim={delta_max:.6e} ana={delta_max_ana:.6e}")
    assert abs(t_c_sim - t_c_ana) / t_c_ana < 0.015, (
        f"t_c sim={t_c_sim:.6e} ana={t_c_ana:.6e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
