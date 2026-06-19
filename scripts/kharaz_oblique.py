"""T0-4 oblique impact: Hertz-Mindlin sphere vs Kharaz et al. (2001).

Single aluminium-oxide sphere (d=5mm) strikes a glass floor at 3.9 m/s and
various incidence angles (measured from the wall normal). We report:
  - tangential restitution e_t = post/pre COM tangential velocity
  - rebound angle = atan(contact-point tangential vel / normal vel) after impact
The discriminating feature is the negative rebound-angle window near 10-30 deg
incidence (tangential velocity reversal), which only a tangential history
(Mindlin) spring reproduces. Compared against the digitized experimental
series in docs/validation_data/kharaz_2001_oblique.csv.

References: Kharaz, Gorham & Salman (2001) Powder Technology 120; Mindlin &
Deresiewicz (1953); Maw, Barber & Fawcett (1976).
"""

import math
import os

import numpy as np

from simtalks.particle.engine import DEMSolver

# Al2O3 sphere on glass anvil (workflow-consolidated material set)
R = 0.0025
RHO = 4000.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
E_SPH, NU_SPH = 380e9, 0.23
E_WALL, NU_WALL = 70e9, 0.25
MU = 0.092
V0 = 3.9
DATA = os.path.join(os.path.dirname(__file__), "..", "docs",
                    "validation_data", "kharaz_2001_oblique.csv")


def _materials(beta):
    return [
        {"E": E_SPH, "nu": NU_SPH, "beta": beta, "mu": MU, "ct": 0.0},
        {"E": E_WALL, "nu": NU_WALL, "beta": beta, "mu": MU, "ct": 0.0},
    ]


def _dt():
    # Hertz contact time scale; use a small fraction for accuracy
    e_star = 1.0 / ((1 - NU_SPH**2) / E_SPH + (1 - NU_WALL**2) / E_WALL)
    k = 4.0 / 3.0 * e_star * math.sqrt(R)
    # linearized contact frequency at typical overlap ~ (m v^2 / k)^(1/2.5)
    d = (5.0 * MASS * V0**2 / (4.0 * k)) ** 0.4
    omega = math.sqrt(k * math.sqrt(d) / MASS)
    return 0.02 * 2 * math.pi / omega


def run_oblique(theta_deg, beta, device=None, dt=None, model="hertz"):
    dt = dt or _dt()
    th = math.radians(theta_deg)
    vt0 = V0 * math.sin(th)
    vn0 = -V0 * math.cos(th)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                 model=model, materials=_materials(beta), mat=[0],
                 wall_material=1, gravity=(0.0, 0.0, 0.0), device=device)
    gap = 0.02 * R
    sim.set_state(x=[[0.1, R + gap, 0.1]], v=[[vt0, vn0, 0.0]])

    in_contact = False
    done = False
    for _ in range(20000):
        sim.step(dt)
        x, v = sim.get_state()
        overlap = R - (x[0][1] - 0.0)
        if overlap > 0:
            in_contact = True
        elif in_contact and v[0][1] > 0:
            done = True
            break
    vfx = float(v[0][0])
    vfy = float(v[0][1])
    wz = float(sim.get_rotation()[0][2])
    e_t = vfx / vt0 if vt0 != 0 else 0.0
    # contact-point tangential velocity = v_t + omega x r (r from center to
    # contact = -R y_hat); for spin wz about z: surface vel_x = vfx - wz*R...
    # contact point at bottom (-R y): v_cp = v + w x (-R y) ; (w x (-R y))_x = wz*R
    v_cp_t = vfx + wz * R
    rebound_deg = math.degrees(math.atan2(v_cp_t, vfy)) if vfy > 0 else float("nan")
    return e_t, rebound_deg, done


def calibrate_beta(device=None):
    """Find beta giving normal restitution e_n ~ 0.98 (near-normal impact)."""
    target = 0.98
    lo, hi = 0.0, 3.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        e_t, _, _ = run_oblique(2.0, mid, device=device)
        # near-normal: e_n approx |vfy|/|vn0|; rerun measuring normal directly
        en = _normal_restitution(mid, device)
        if en > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _normal_restitution(beta, device=None, dt=None):
    dt = dt or _dt()
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                 model="hertz", materials=_materials(beta), mat=[0],
                 wall_material=1, gravity=(0.0, 0.0, 0.0), device=device)
    sim.set_state(x=[[0.1, R + 0.02 * R, 0.1]], v=[[0.0, -V0, 0.0]])
    in_contact = False
    for _ in range(20000):
        sim.step(dt)
        x, v = sim.get_state()
        if R - x[0][1] > 0:
            in_contact = True
        elif in_contact and v[0][1] > 0:
            break
    return float(v[0][1]) / V0


def load_reference():
    et, ra = [], []
    for line in open(DATA, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("quantity"):
            continue
        q, a, val, _ = line.split(",")
        (et if q == "tangential_restitution" else ra).append(
            (float(a), float(val)))
    return sorted(et), sorted(ra)


def sweep(beta, device=None):
    angles = [2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 85]
    out = []
    for th in angles:
        e_t, ra, done = run_oblique(th, beta, device=device)
        out.append((th, e_t, ra, done))
    return out


if __name__ == "__main__":
    import sys
    dev = sys.argv[1] if len(sys.argv) > 1 else None
    beta = calibrate_beta(dev)
    print(f"calibrated beta={beta:.4f} -> e_n={_normal_restitution(beta, dev):.4f}")
    print("theta_deg   e_t      rebound_deg  done")
    for th, e_t, ra, done in sweep(beta, dev):
        print(f"{th:6.1f}   {e_t:7.4f}  {ra:9.3f}   {done}")
