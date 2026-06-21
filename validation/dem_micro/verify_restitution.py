"""Decisive check of Codex's finding: is SimTalks' realised restitution measured at
SEPARATION (v_out) equal to e_in, while vmax (peak during contact) overestimates it?

If v_out/v_in ~ e_in -> solver contact physics is correct; the 'e_eff!=e_in quirk'
was a vmax measurement artifact. Run: python validation/dem_micro/verify_restitution.py
"""
from __future__ import annotations
import math
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from simtalks.particle import DEMSolver

R, RHO = 0.01, 2500.0
MASS = 4.0 / 3.0 * math.pi * R ** 3 * RHO


def _beta(e):
    ln = math.log(e)
    return -ln / math.sqrt(ln * ln + math.pi * math.pi)


def bounce(e_in, model="hertz", vimp=1.0):
    """Sphere drops on floor; record vmax, v_out (at separation), v_final."""
    if model == "hertz":
        mats = [{"E": 1.0e7, "nu": 0.3, "beta": _beta(e_in), "mu": 0.0, "mu_r": 0.0}]
        sim = DEMSolver(n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(0.3, 0.3, 0.3),
                        model="hertz", materials=mats, mat=np.zeros(1, np.int32),
                        wall_material=0, open_faces=(False,) * 6, gravity=(0, 0, 0))
        G = 1.0e7 / 2.6
        dt = 0.01 * math.pi * R * math.sqrt(RHO / G) / (0.1631 * 0.3 + 0.8766)
    else:  # linear, target e via cn
        kn, zeta = 1e5, 0.1
        cn = 2.0 * zeta * math.sqrt(kn * MASS)
        sim = DEMSolver(n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                        model="linear", kn=kn, cn=cn, mu=0.0, ct=0.0,
                        gravity=(0, 0, 0), open_faces=(False,) * 6)
        dt = 1e-6
    sim.set_state(x=np.array([[0.15 if model == "hertz" else 0.5, R + 1e-6,
                               0.15 if model == "hertz" else 0.5]]),
                  v=np.array([[0.0, -vimp, 0.0]]), w=np.zeros((1, 3)))
    vmax, v_out, in_contact = -vimp, None, False
    for _ in range(12000):
        sim.step(dt)
        x, v = sim.get_state()
        y, vy = float(x[0, 1]), float(v[0, 1])
        vmax = max(vmax, vy)
        delta = R - y
        if delta > 0:
            in_contact = True
        elif in_contact and v_out is None and vy > 0:   # just separated, moving up
            v_out = vy
    _, v = sim.get_state()
    v_final = float(v[0, 1])
    return {"vmax": vmax / vimp, "v_out": (v_out / vimp if v_out else None),
            "v_final": v_final / vimp}


print(f"{'model/e_in':>14} | {'e via vmax':>11} | {'e via v_out':>12} | {'e via v_final':>13} | target")
print("-" * 72)
for e_in in [0.3, 0.5, 0.7, 0.9]:
    r = bounce(e_in, "hertz")
    print(f"{'hertz '+str(e_in):>14} | {r['vmax']:>11.4f} | "
          f"{(r['v_out'] or float('nan')):>12.4f} | {r['v_final']:>13.4f} | e_in={e_in}")
rl = bounce(0.0, "linear")  # e_in unused for linear; target = exp(-pi gamma/omega_d)
kn, zeta = 1e5, 0.1
cn = 2.0 * zeta * math.sqrt(kn * MASS)
g = cn / (2 * MASS); od = math.sqrt(kn / MASS - g * g)
e_lin = math.exp(-math.pi * g / od)
print(f"{'linear':>14} | {rl['vmax']:>11.4f} | {(rl['v_out'] or float('nan')):>12.4f} | "
      f"{rl['v_final']:>13.4f} | analytic={e_lin:.4f}")
