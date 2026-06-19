"""T1-2 hopper discharge vs Beverloo correlation, W = C rho_b sqrt(g) (D-kd)^2.5.

Stage-1 gates (C/k exact values pending original-paper verification):
  (a) discharge rate is head-independent (Beverloo's hallmark): the two
      halves of the quasi-steady window agree within 20%;
  (b) scaling: ln W vs ln(D - 1.4 d) slope in [2.2, 2.8] across 4 orifices;
  (c) Beverloo C = W / (rho_b sqrt(g) (D-1.4d)^2.5) in the literature band
      [0.4, 0.8] (APPROX band, see validation_data).

Method: parametric hopper STL (codex_003 generator), fill by injector with
the orifice plugged by a temporarily raised box floor, settle, drop the
floor to release, count particles passing below the orifice plane.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gen_mesh_assets import hopper as gen_hopper          # noqa: E402

import warp as wp                                          # noqa: E402
from simtalks.particle.engine import DEMSolver, INACTIVE                   # noqa: E402
from simtalks.particle.generate import DiskInjector, park_inactive   # noqa: E402
from simtalks.io.meshio import _from_tris                      # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_t1_beverloo")

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e4
CN = 2.0 * 0.3 * math.sqrt(KN * MASS / 2.0)
G = 9.81
K_BEV = 1.4          # classic Beverloo k (APPROX)
PHI_BULK = 0.60      # bulk fraction estimate for rho_b


def run_case(d_orifice, n=8000, device=None, seed=5):
    tris = np.array(gen_hopper(diameter=0.3, cone_half_angle_deg=30.0,
                               hole_diameter=d_orifice,
                               cylinder_height=0.15, segments=48))
    V, F = _from_tris(tris)
    y_orifice = 0.25
    cx = 0.35
    V = V + np.array([cx, y_orifice, cx], dtype=np.float32)
    top_y = float(V[:, 1].max())

    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
                 box_lo=(0.0, y_orifice - 0.8 * R, 0.0),   # plugged floor
                 box_hi=(0.7, top_y + 0.3, 0.7),
                 model="linear", kn=KN, cn=CN, ct=CN, mu=0.4, mu_r=0.1,
                 mesh_vertices=V, mesh_faces=F.reshape(-1, 3),
                 gravity=(0.0, -G, 0.0), device=device)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(cx, top_y + 0.1, cx), radius=0.11,
                       speed=0.5, rate=6000.0, particle_radius=R, seed=seed)
    dt = 0.1 * math.sqrt(MASS / KN)

    # fill (orifice plugged by the raised floor)
    t_fill = n / inj.rate + 0.3
    for _ in range(int(t_fill / dt)):
        sim.step(dt)
        if inj.pool:
            inj.update(sim.time, dt)
    # settle
    for _ in range(int(1.0 / dt)):
        sim.step(dt)
        if inj.pool:
            inj.update(sim.time, dt)
    n_act = int(((sim.flags.numpy() & INACTIVE) == 0).sum())

    # release: drop the floor
    sim.box_lo = wp.vec3(0.0, 0.0, 0.0)
    y_count = y_orifice - 0.05
    t0 = sim.time
    times, counts = [], []
    t_max = 14.0
    while sim.time - t0 < t_max:
        for _ in range(400):
            sim.step(dt)
        xs = sim.get_state()[0]
        below = int(((sim.flags.numpy() & INACTIVE) == 0)
                    .__and__(xs[:, 1] < y_count).sum())
        times.append(sim.time - t0)
        counts.append(below)
        if below > 0.92 * n_act:
            break

    times = np.array(times)
    counts = np.array(counts, dtype=float)
    # quasi-steady window: 15% - 75% discharged
    lo_c, hi_c = 0.15 * n_act, 0.75 * n_act
    m = (counts > lo_c) & (counts < hi_c)
    if m.sum() < 6:
        return {"d_orifice": d_orifice, "error": "too few steady samples",
                "n_active": n_act, "discharged": int(counts[-1])}
    t_w, c_w = times[m], counts[m]
    slope = np.polyfit(t_w, c_w, 1)[0]
    half = len(t_w) // 2
    s1 = np.polyfit(t_w[:half], c_w[:half], 1)[0]
    s2 = np.polyfit(t_w[half:], c_w[half:], 1)[0]
    w_kg = slope * MASS
    rho_b = PHI_BULK * RHO
    c_bev = w_kg / (rho_b * math.sqrt(G) * (d_orifice - K_BEV * 2 * R) ** 2.5)
    return {"d_orifice": d_orifice, "D_over_d": d_orifice / (2 * R),
            "n_active": n_act, "discharged": int(counts[-1]),
            "W_kg_s": round(w_kg, 4), "rate_p_s": round(slope, 1),
            "head_independence": round(abs(s2 - s1) / slope, 3),
            "C_beverloo": round(c_bev, 3),
            "curve_t": times.tolist(), "curve_n": counts.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--n", type=int, default=8000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    results = []
    for d_o in (0.06, 0.07, 0.085, 0.10):
        r_ = run_case(d_o, n=args.n, device=args.device)
        results.append(r_)
        if "error" in r_:
            print(f"D={d_o}: ERROR {r_['error']}")
        else:
            print(f"D={d_o:<6} D/d={r_['D_over_d']:<5.1f} "
                  f"W={r_['W_kg_s']:.3f} kg/s  C={r_['C_beverloo']:.3f}  "
                  f"head_dep={r_['head_independence']:.1%}")

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)

    ok_cases = [r_ for r_ in results if "error" not in r_]
    # gates
    ok_head = all(r_["head_independence"] < 0.20 for r_ in ok_cases)
    if len(ok_cases) >= 3:
        x = np.log([r_["d_orifice"] - K_BEV * 2 * R for r_ in ok_cases])
        y = np.log([r_["W_kg_s"] for r_ in ok_cases])
        expo = np.polyfit(x, y, 1)[0]
    else:
        expo = float("nan")
    ok_expo = 2.2 < expo < 2.8
    cs = [r_["C_beverloo"] for r_ in ok_cases]
    ok_c = all(0.4 < c < 0.8 for c in cs)
    print(f"GATE a (head independence <20%): {ok_head}")
    print(f"GATE b (scaling exponent {expo:.2f} in [2.2,2.8]): {ok_expo}")
    print(f"GATE c (C in [0.4,0.8]): {ok_c} ({['%.3f' % c for c in cs]})")
    print("T1-2 STAGE-1", "GREEN" if (ok_head and ok_expo and ok_c) else "RED")


if __name__ == "__main__":
    main()
