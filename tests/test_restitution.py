"""Restitution gate for the Hertz normal contact (simtalks/particle/engine.py contact_response).

A binary collision must realise the damping prescribed by the STANDARD Tsuji /
EDEM Hertz-Mindlin form:

    F_damp = -2*sqrt(5/6) * beta * sqrt(m_eff * S_n) * v_n,   S_n = 2 E* sqrt(R delta)

with beta = -ln(e)/sqrt(ln^2 e + pi^2). NOTE: applied to the *nonlinear* Hertz
spring, this beta does NOT reproduce e exactly (a known DEM convention quirk —
e.g. input e=0.30 realises e_eff~0.40, velocity-independent); EDEM/LIGGGHTS share
this. So we do NOT assert e_eff == e. Instead we assert ST matches an INDEPENDENT
1D integration of the same standard law (an implementation check that locks the
prefactor + stiffness), plus velocity-independence.

Regression context: ST previously used F_damp = -beta*sqrt(m_eff*k_hz)*v_n with
the SECANT stiffness k_hz=4/3 E* sqrt(R delta) and no prefactor -> 0.4472x too
weak -> e_eff~0.63 for input e=0.30 (a real, long-hidden bug). This test would
have caught it (the reference predicts ~0.40, ST gave ~0.63).
"""
import math

import numpy as np
import pytest

from simtalks.particle import DEMSolver

E, NU, R, RHO = 1.0e7, 0.3, 2.0e-3, 2500.0


def _beta(e_in):
    ln = math.log(e_in)
    return -ln / math.sqrt(ln * ln + math.pi * math.pi)


def _dt():
    G = E / (2.0 * (1.0 + NU))
    t_R = math.pi * R * math.sqrt(RHO / G) / (0.1631 * NU + 0.8766)
    return 0.01 * t_R


def _st_restitution(e_in, vimp=1.0):
    """ST DEMSolver: one sphere bounces off the floor, no gravity, no friction."""
    beta = _beta(e_in)
    mass = 4.0 / 3.0 * math.pi * R ** 3 * RHO
    mats = [{"E": E, "nu": NU, "beta": beta, "mu": 0.0, "mu_r": 0.0}]
    sim = DEMSolver(n=1, radius=R, mass=mass, box_lo=(0, 0, 0), box_hi=(0.1, 0.1, 0.1),
                 model="hertz", materials=mats, mat=np.zeros(1, np.int32),
                 wall_material=0, open_faces=(False,) * 6, gravity=(0, 0, 0))
    sim.set_state(x=np.array([[0.05, R + 1e-6, 0.05]], float),
                  v=np.array([[0.0, -vimp, 0.0]], float), w=np.zeros((1, 3)))
    dt, vmax = _dt(), -vimp
    for _ in range(6000):
        sim.step(dt)
        _, v = sim.get_state()
        vmax = max(vmax, float(v[0, 1]))
    return vmax / vimp


def _reference_restitution(e_in, vimp=1.0):
    """Independent semi-implicit-Euler integration of the SAME standard law:
    m dv/dt = k_hz*delta - 2*sqrt(5/6)*beta*sqrt(m*S_n)*v   (sphere-on-plane,
    m_eff=m, r_eff=R). Pure Python, no Warp — a separate code path from the kernel."""
    e_star = E / (1.0 - NU * NU)
    m = 4.0 / 3.0 * math.pi * R ** 3 * RHO
    beta = _beta(e_in)
    dt, y, v, vmax = _dt(), R + 1e-6, -vimp, -vimp
    for _ in range(6000):
        delta = R - y
        if delta > 0.0:
            sq = math.sqrt(R * delta)
            k_hz = 4.0 / 3.0 * e_star * sq
            s_n = 2.0 * e_star * sq
            fn = k_hz * delta - 2.0 * math.sqrt(5.0 / 6.0) * beta * math.sqrt(m * s_n) * v
            v += (fn / m) * dt          # semi-implicit Euler (v then x), like ST
        y += v * dt
        vmax = max(vmax, v)
    return vmax / vimp


@pytest.mark.parametrize("e_in", [0.3, 0.5, 0.7, 0.9])
def test_hertz_damping_matches_standard_form(e_in):
    """ST's realised restitution matches an independent integration of the
    standard Tsuji/EDEM Hertz-Mindlin damping (locks prefactor + S_n stiffness)."""
    e_st = _st_restitution(e_in)
    e_ref = _reference_restitution(e_in)
    assert abs(e_st - e_ref) < 0.02, (
        f"input e={e_in}: ST e_eff={e_st:.4f} vs reference {e_ref:.4f}")


def test_hertz_restitution_velocity_independent():
    """The standard form gives velocity-independent restitution."""
    es = [_st_restitution(0.4, vimp=v) for v in (0.5, 1.0, 2.0)]
    assert max(es) - min(es) < 0.02, f"e_eff varies with impact speed: {es}"


def test_hertz_damping_not_underdamped_regression():
    """Guard the specific bug: the old secant/no-prefactor damping realised
    e_eff~0.63 for input e=0.30. The fixed form must be far below that."""
    assert _st_restitution(0.3) < 0.50
