"""SimTalks DEMSolver — raw measured numbers for the analytical micro-checks (Phase A).

This emits ONLY what OUR solver produces (NOT the golden). An independent verifier
(Codex) writes the golden blind (closed form / pure-numpy ODE) from the same physics
spec and reconciles against these numbers. Run:  python validation/dem_micro/our_numbers.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from simtalks.particle import DEMSolver

R, RHO = 0.01, 2500.0
MASS = 4.0 / 3.0 * math.pi * R ** 3 * RHO
E_STAR = 1.0e7


def _beta(e):
    ln = math.log(e)
    return -ln / math.sqrt(ln * ln + math.pi * math.pi)


def hertz_static_force(deltas):
    """Two equal spheres overlapping by delta, v=0, beta=0, no gravity -> normal force.
    One step computes the contact force at the initial overlap; read sim.f."""
    out = []
    for d in deltas:
        sim = DEMSolver(n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                        model="hertz", e_star=E_STAR, beta=0.0, mu=0.0, ct=0.0,
                        gravity=(0, 0, 0), open_faces=(False,) * 6)
        x1, x2 = 0.5 - (R - d / 2.0), 0.5 + (R - d / 2.0)   # center distance = 2R - d
        sim.set_state(x=[[x1, 0.5, 0.5], [x2, 0.5, 0.5]],
                      v=[[0, 0, 0], [0, 0, 0]], w=np.zeros((2, 3)))
        sim.step(1e-9)                                       # tiny dt: force at delta, ~no motion
        f = np.asarray(sim.f.numpy())
        out.append({"delta": d, "Fx_abs": float(abs(f[0, 0])),
                    "F_norm": float(np.linalg.norm(f[0]))})
    return out


def hertz_impact():
    """Two-sphere head-on elastic Hertz impact -> max overlap, contact time."""
    e_star, m_eff, r_eff, v_rel = E_STAR, MASS / 2.0, R / 2.0, 1.0
    gap, dt = 2e-4, 2e-6
    sim = DEMSolver(n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                    model="hertz", e_star=e_star, beta=0.0, mu=0.0, ct=0.0,
                    gravity=(0, 0, 0), open_faces=(False,) * 6)
    x1, x2 = 0.5 - R - gap / 2.0, 0.5 + R + gap / 2.0
    sim.set_state(x=[[x1, 0.5, 0.5], [x2, 0.5, 0.5]], v=[[0.5, 0, 0], [-0.5, 0, 0]])
    n_steps = int((gap / v_rel + 0.01) / dt)
    dmax, csteps = 0.0, 0
    for _ in range(n_steps):
        sim.step(dt)
        x, _ = sim.get_state()
        d = 2.0 * R - (x[1][0] - x[0][0])
        if d > 0.0:
            csteps += 1
            dmax = max(dmax, d)
    return {"delta_max": float(dmax), "t_c": float(csteps * dt), "dt": dt}


def restitution_tsuji(e_ins, vimp=1.0):
    """Sphere bounces off floor (Hertz + Tsuji damping); realised e_eff = v_out/v_in."""
    out = {}
    for e_in in e_ins:
        mats = [{"E": 1.0e7, "nu": 0.3, "beta": _beta(e_in), "mu": 0.0, "mu_r": 0.0}]
        sim = DEMSolver(n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                        model="hertz", materials=mats, mat=np.zeros(1, np.int32),
                        wall_material=0, open_faces=(False,) * 6, gravity=(0, 0, 0))
        sim.set_state(x=np.array([[0.1, R + 1e-6, 0.1]]),
                      v=np.array([[0.0, -vimp, 0.0]]), w=np.zeros((1, 3)))
        G = 1.0e7 / (2.0 * 1.3)
        t_R = math.pi * R * math.sqrt(RHO / G) / (0.1631 * 0.3 + 0.8766)
        dt = 0.01 * t_R
        vmax = -vimp
        for _ in range(8000):
            sim.step(dt)
            _, v = sim.get_state()
            vmax = max(vmax, float(v[0, 1]))
        out[f"{e_in}"] = float(vmax / vimp)
    return out


def restitution_linear():
    """Linear spring-dashpot sphere-wall impact -> e_sim."""
    kn, zeta = 1e5, 0.1
    cn = 2.0 * zeta * math.sqrt(kn * MASS)
    sim = DEMSolver(n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                    model="linear", kn=kn, cn=cn, mu=0.0, ct=0.0,
                    gravity=(0, 0, 0), open_faces=(False,) * 6)
    sim.set_state(x=[[0.5, R + 1e-4, 0.5]], v=[[0.0, -1.0, 0.0]])
    dt = 1e-6
    vmax = -1.0
    for _ in range(int((1e-4 + 0.02) / dt)):
        sim.step(dt)
        _, v = sim.get_state()
        vmax = max(vmax, float(v[0, 1]))
    return {"e_sim": float(vmax), "kn": kn, "cn": cn, "zeta": zeta}


def head_on_two_sphere(e_in=0.5, vimp=0.5):
    """Two equal spheres, head-on, Hertz+Tsuji -> rel rebound ratio + momentum drift."""
    mats = [{"E": 1.0e7, "nu": 0.3, "beta": _beta(e_in), "mu": 0.0, "mu_r": 0.0}]
    sim = DEMSolver(n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                    model="hertz", materials=mats, mat=np.zeros(2, np.int32),
                    open_faces=(False,) * 6, gravity=(0, 0, 0))
    gap = 2e-4
    sim.set_state(x=[[0.5 - R - gap / 2, 0.5, 0.5], [0.5 + R + gap / 2, 0.5, 0.5]],
                  v=[[vimp, 0, 0], [-vimp, 0, 0]], w=np.zeros((2, 3)))
    G = 1.0e7 / 2.6
    t_R = math.pi * R * math.sqrt(RHO / G) / (0.1631 * 0.3 + 0.8766)
    dt = 0.01 * t_R
    p0 = sim.momentum()[0]
    vrel_out = 0.0
    for _ in range(8000):
        sim.step(dt)
        _, v = sim.get_state()
        vrel_out = max(vrel_out, float(v[1][0] - v[0][0]))   # separating rel velocity
    p1 = sim.momentum()[0]
    return {"vrel_in": 2 * vimp, "vrel_out": vrel_out,
            "e_rel": vrel_out / (2 * vimp),
            "momentum_drift": float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))}


def main():
    res = {
        "params": {"R": R, "rho": RHO, "mass": MASS, "e_star": E_STAR,
                   "r_eff_pp": R / 2.0, "note": "model=hertz, e_star passed directly; "
                   "beta from -ln(e)/sqrt(ln^2 e+pi^2); Tsuji damping "
                   "F_d=-2 sqrt(5/6) beta sqrt(m_eff S_n) v_n, S_n=2 E* sqrt(r_eff delta)"},
        "hertz_static_force": hertz_static_force([1e-6, 5e-6, 1e-5, 2e-5]),
        "hertz_impact": hertz_impact(),
        "restitution_tsuji": restitution_tsuji([0.3, 0.5, 0.7, 0.9]),
        "restitution_linear": restitution_linear(),
        "head_on_two_sphere": head_on_two_sphere(),
    }
    out = os.path.join(HERE, "our_numbers.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"\n[wrote {out}]")


if __name__ == "__main__":
    main()
