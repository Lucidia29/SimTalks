"""T0-5/T0-6: sliding and rolling friction on an incline.

The incline is realized by rotating the gravity vector against the flat
floor wall: g = (g sin(theta), -g cos(theta), 0).

  T0-5 sliding (rotation fixed): static iff tan(theta) <= mu_s
  T0-6 rolling (EPSD, saturated): static iff tan(theta) <= mu_r
       (torque balance about the contact: m g sin(th) R <= mu_r R m g cos(th))

References: Coulomb statics; Ai, Chen, Rotter & Ooi, Powder Tech. 206 (2011).
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, FIX_ROTATION

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO

KN = 1e5
G = 9.81
DT = 2e-5
SETTLE = 8000   # 0.16 s
TOTAL = 16000   # 0.32 s


def _run_incline(theta_deg, mu_s, mu_r, fix_rotation):
    th = math.radians(theta_deg)
    cn = 2.0 * 0.7 * math.sqrt(KN * MASS)        # well-damped normal
    sim = DEMSolver(open_faces=(False,) * 6, 
        n=1, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=KN, cn=cn, ct=20.0,
        mu=mu_s, mu_r=mu_r,
        gravity=(G * math.sin(th), -G * math.cos(th), 0.0),
    )
    delta0 = MASS * G * math.cos(th) / KN        # static normal equilibrium
    x0 = np.array([[0.5, R - delta0, 0.5]], dtype=np.float64)
    flags = [FIX_ROTATION] if fix_rotation else [0]
    sim.set_state(x=x0, v=[[0.0, 0.0, 0.0]], flags=flags)

    x_mid = None
    for s in range(TOTAL):
        sim.step(DT)
        if s == SETTLE - 1:
            x_mid = sim.get_state()[0][0].copy()
    x_end = sim.get_state()[0][0]
    disp_total = x_end[0] - 0.5
    disp_late = x_end[0] - x_mid[0]
    return disp_total, disp_late


# ---- T0-5: pure sliding (rotation fixed), mu_s = 0.5, theta_c = 26.57 deg --

def test_t0_5_static_below_friction_angle():
    disp_total, disp_late = _run_incline(24.0, mu_s=0.5, mu_r=0.0,
                                         fix_rotation=True)
    assert abs(disp_late) < 1e-5, f"late drift {disp_late:.2e}"
    assert abs(disp_total) < 1e-4, f"total displacement {disp_total:.2e}"


def test_t0_5_slides_above_friction_angle():
    disp_total, _ = _run_incline(29.0, mu_s=0.5, mu_r=0.0, fix_rotation=True)
    assert disp_total > 5e-3, f"expected sliding, displacement {disp_total:.2e}"


# ---- T0-6: rolling resistance (EPSD), mu_r = 0.2, theta_c = 11.31 deg ------

def test_t0_6_static_below_rolling_angle():
    disp_total, disp_late = _run_incline(8.0, mu_s=0.6, mu_r=0.2,
                                         fix_rotation=False)
    assert abs(disp_late) < 1e-5, f"late drift {disp_late:.2e}"
    assert abs(disp_total) < 1e-4, f"total displacement {disp_total:.2e}"


def test_t0_6_rolls_above_rolling_angle():
    disp_total, _ = _run_incline(15.0, mu_s=0.6, mu_r=0.2, fix_rotation=False)
    assert disp_total > 5e-3, f"expected rolling, displacement {disp_total:.2e}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
