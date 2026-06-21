"""T0 static Hertz normal-force law: F(delta) = (4/3) E* sqrt(r_eff) delta^1.5.

Direct check of the force-overlap law — complements test_t0_3 (which checks Hertz
via impact dynamics: max overlap + contact time). Two equal spheres overlapping by
delta, v=0, no damping/gravity; the contact normal force (read after one tiny step)
must follow Hertz.

Tested over delta >= 5e-6 (delta/R >= 5e-4), where fp32 arithmetic on the overlap
(2R - center_distance) is clean. At much smaller overlap (e.g. 1e-6) fp32
cancellation biases the force a few % — a precision floor, not a law error.

Reference: Hertz (1882); Johnson, Contact Mechanics (1985), ch. 4.
"""
import math

import numpy as np
import pytest

from simtalks.particle import DEMSolver

R, RHO, E_STAR = 0.01, 2500.0, 1.0e7
MASS = 4.0 / 3.0 * math.pi * R ** 3 * RHO
R_EFF = R / 2.0   # reduced radius for equal spheres: r_i r_j/(r_i+r_j)
DELTAS = [5e-6, 1e-5, 2e-5, 4e-5]


def _force_at(delta):
    """Static normal force at fixed overlap delta (two equal spheres, no damping)."""
    sim = DEMSolver(n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                    model="hertz", e_star=E_STAR, beta=0.0, mu=0.0, ct=0.0,
                    gravity=(0, 0, 0), open_faces=(False,) * 6)
    half = R - delta / 2.0                       # center distance = 2R - delta
    sim.set_state(x=[[0.5 - half, 0.5, 0.5], [0.5 + half, 0.5, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]], w=np.zeros((2, 3)))
    sim.step(1e-9)                               # tiny dt: force at delta, ~no motion
    f = np.asarray(sim.f.numpy())
    return float(abs(f[0, 0]))


@pytest.mark.parametrize("delta", DELTAS)
def test_hertz_static_force_law(delta):
    f_sim = _force_at(delta)
    f_ana = 4.0 / 3.0 * E_STAR * math.sqrt(R_EFF) * delta ** 1.5
    assert abs(f_sim - f_ana) / f_ana < 0.012, (
        f"delta={delta:.1e}: F sim={f_sim:.6e} ana={f_ana:.6e} "
        f"(rel {abs(f_sim - f_ana) / f_ana:.3%})")


def test_hertz_static_exponent():
    """Local power-law exponent d(lnF)/d(ln delta) == 1.5 over the clean range."""
    fs = np.array([_force_at(d) for d in DELTAS])
    p = float(np.polyfit(np.log(np.array(DELTAS)), np.log(fs), 1)[0])
    assert abs(p - 1.5) < 0.02, f"Hertz force-overlap exponent {p:.4f} != 1.5"
