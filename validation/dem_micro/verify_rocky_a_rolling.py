"""Verify the Rocky-Type-A rolling model against the manual's OWN mu_r definition
(Tech Manual Eq 2.32 / Ai et al.): mu_r = tan of the maximum slope angle on which
the rolling-resistance moment counterbalances gravity. So a sphere on a floor with
gravity tilted by theta should HOLD (no rolling) iff theta < atan(mu_r), and ROLL
beyond. High sliding friction isolates the rolling mode. Run:
  python validation/dem_micro/verify_rocky_a_rolling.py
"""
from __future__ import annotations
import math
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from simtalks.particle import DEMSolver, stable_timestep

R, RHO, E = 0.005, 2500.0, 1.0e7
MASS = 4.0 / 3.0 * math.pi * R ** 3 * RHO
G = 9.81
MU_R = 0.3
THETA_CRIT = math.degrees(math.atan(MU_R))   # = 16.70 deg


def roll_test(theta_deg, rolling="rocky_a"):
    th = math.radians(theta_deg)
    mats = [{"E": E, "nu": 0.3, "beta": 0.5, "mu": 1.0, "mu_r": MU_R}]  # mu high -> no slip
    sim = DEMSolver(n=1, radius=R, mass=MASS, box_lo=(-2, -2, 0), box_hi=(2, 2, 1),
                    model="hertz", rolling_model=rolling, materials=mats,
                    mat=np.zeros(1, np.int32), wall_material=0, open_faces=(False,) * 6,
                    gravity=(G * math.sin(th), 0.0, -G * math.cos(th)))
    sim.set_state(np.array([[0.0, 0.0, R - 1e-7]], float),
                  np.zeros((1, 3), float), np.zeros((1, 3), float))
    G_eff = E / (2.0 * (1.0 + 0.3))
    dt = stable_timestep("hertz", radius=R, density=RHO, shear_modulus=G_eff)
    for _ in range(int(0.6 / dt)):
        sim.step(dt)
    x, _ = sim.get_state()
    return float(x[0, 0])      # +x rolling distance (gravity tilt is +x)


print(f"mu_r={MU_R}  ->  theta_crit = atan(mu_r) = {THETA_CRIT:.2f} deg")
print(f"{'theta':>6}{'x_disp(mm)':>12}{'verdict':>9}{'expected':>10}")
ok = True
for th in [8, 14, 20, 26, 32]:
    dx = roll_test(th)
    held = abs(dx) < 5 * R                      # < a few radii => effectively static
    exp_hold = th < THETA_CRIT
    flag = "OK" if held == exp_hold else "FAIL"
    if held != exp_hold:
        ok = False
    print(f"{th:>6}{dx * 1e3:>12.2f}{'HOLD' if held else 'ROLL':>9}"
          f"{('HOLD' if exp_hold else 'ROLL'):>10}  {flag}")
print(f"\n{'PASS' if ok else 'FAIL'}: Rocky Type-A threshold matches atan(mu_r)={THETA_CRIT:.1f} deg")
