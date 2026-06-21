"""Restitution gate for the Hertz normal contact (simtalks/particle/engine.py).

The coefficient of restitution is measured at SEPARATION — v_out/v_in, the
velocity AFTER contact ends — NOT the peak velocity during contact. With the
standard Tsuji / EDEM Hertz damping

    F_damp = -2*sqrt(5/6) * beta * sqrt(m_eff * S_n) * v_n,   S_n = 2 E* sqrt(R delta),
    beta = -ln(e)/sqrt(ln^2 e + pi^2),

the realised separation restitution equals the input e. The form is designed to,
and does — verified here against an independent 1D integration of the same law,
and (blind) by an external numerical audit + scripts/kharaz_oblique._normal_restitution.

CORRECTION (2026-06-21): an earlier version measured vmax (peak rebound velocity
*during* contact) instead of v_out (separation velocity). Damping during late
rebound makes vmax > v_out — more so at low e — so it read e.g. e=0.30 -> 0.40 and
was mis-described as an "e_eff != e_in Hertz quirk". That quirk does not exist: a
blind Codex audit + validation/dem_micro/verify_restitution.py show v_out == e_in
exactly (0.30->0.2995, 0.50->0.4999, ...). The solver was always correct; the test's
measurement (and its docstring) were wrong. This is the self-consistent-error class
the 2-model loop exists to catch (the old internal reference also used vmax, so the
test passed against its own mistake).

Regression context: ST once used F_damp = -beta*sqrt(m_eff*k_hz)*v_n with the SECANT
stiffness k_hz=4/3 E* sqrt(R delta) and no 2*sqrt(5/6) prefactor -> ~0.45x too weak
-> realised restitution too high (too bouncy). Asserting v_out == e_in catches that
class of bug directly.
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
    """ST DEMSolver: one sphere bounces off the floor; return v_out/v_in measured at
    SEPARATION. No gravity/friction -> velocity is constant once contact ends."""
    beta = _beta(e_in)
    mass = 4.0 / 3.0 * math.pi * R ** 3 * RHO
    mats = [{"E": E, "nu": NU, "beta": beta, "mu": 0.0, "mu_r": 0.0}]
    sim = DEMSolver(n=1, radius=R, mass=mass, box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                    model="hertz", materials=mats, mat=np.zeros(1, np.int32),
                    wall_material=0, open_faces=(False,) * 6, gravity=(0, 0, 0))
    sim.set_state(x=np.array([[0.1, R + 1e-6, 0.1]], float),
                  v=np.array([[0.0, -vimp, 0.0]], float), w=np.zeros((1, 3)))
    dt = _dt()
    in_contact = False
    for _ in range(8000):
        sim.step(dt)
        x, v = sim.get_state()
        if R - x[0, 1] > 0.0:
            in_contact = True
        elif in_contact and v[0, 1] > 0.0:      # just separated, moving up
            break
    else:
        raise AssertionError("sphere did not separate within the step budget")
    _, v = sim.get_state()
    return float(v[0, 1]) / vimp


def _reference_restitution(e_in, vimp=1.0):
    """Independent 1D integration of the SAME standard law, also read at separation
    (v_out). Pure Python, separate code path from the Warp kernel."""
    e_star = E / (1.0 - NU * NU)
    m = 4.0 / 3.0 * math.pi * R ** 3 * RHO
    beta = _beta(e_in)
    dt, y, v = _dt(), R + 1e-6, -vimp
    in_contact = False
    for _ in range(8000):
        delta = R - y
        if delta > 0.0:
            in_contact = True
            sq = math.sqrt(R * delta)
            k_hz = 4.0 / 3.0 * e_star * sq
            s_n = 2.0 * e_star * sq
            fn = k_hz * delta - 2.0 * math.sqrt(5.0 / 6.0) * beta * math.sqrt(m * s_n) * v
            v += (fn / m) * dt          # semi-implicit Euler (v then x)
        elif in_contact and v > 0.0:
            break
        y += v * dt
    else:
        raise AssertionError("reference sphere did not separate within the step budget")
    return v / vimp


@pytest.mark.parametrize("e_in", [0.3, 0.5, 0.7, 0.9])
def test_hertz_restitution_realizes_input_e(e_in):
    """Separation restitution v_out/v_in equals the input e (standard Tsuji Hertz
    form realises its target), and matches an independent integration of the law."""
    e_st = _st_restitution(e_in)
    e_ref = _reference_restitution(e_in)
    assert abs(e_st - e_in) < 0.01, (
        f"e_in={e_in}: ST separation restitution v_out/v_in={e_st:.4f} != e_in")
    assert abs(e_st - e_ref) < 0.01, (
        f"e_in={e_in}: ST {e_st:.4f} vs independent integration {e_ref:.4f}")


def test_hertz_restitution_velocity_independent():
    """The standard form gives velocity-independent restitution."""
    es = [_st_restitution(0.5, vimp=v) for v in (0.5, 1.0, 2.0)]
    assert max(es) - min(es) < 0.01, f"restitution varies with impact speed: {es}"
