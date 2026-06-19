"""T1-5 axisymmetric granular column collapse vs Lube et al. (2004) scaling.

Normalized runout (r_inf - r0)/r0 vs initial aspect ratio a = h0/r0:
low-a regime is linear with coefficient ~1.24 (Lube 2004, axisymmetric;
coefficient APPROX pending original verification — validation_data queue).

Stage-1 gates:
  (a) runout increases monotonically with aspect ratio;
  (b) low-a linear coefficient in [0.9, 1.6];
  (c) final deposit is static (KE/N below threshold) and finite.

Method: radius-growth packing carved to a cylinder, placed on the floor of
a wide box, released under gravity; deposit edge = 98th percentile radius
of the bottom layer.
"""

import argparse
import json
import math
import os

import numpy as np

from simtalks.particle.engine import DEMSolver
from simtalks.particle.generate import pack_box

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_t1_collapse")

R = 0.004
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e4
CN = 2.0 * 0.3 * math.sqrt(KN * MASS / 2.0)


def make_column(r0, h0, seed=3, device=None):
    """Cylinder of jam-packed spheres with radius r0, height ~h0."""
    margin = 1.2
    n_seed = int(0.64 * (2 * r0 * margin) ** 2 * h0 * margin
                 / (4 / 3 * math.pi * R**3) * 0.9)
    box_hi = (2 * r0 * margin, h0 * margin, 2 * r0 * margin)
    x, r_eff = pack_box(n_seed, (0, 0, 0), box_hi, target_radius=R,
                        target_phi=0.63, seed=seed, device=device)
    c = np.array([box_hi[0] / 2, 0.0, box_hi[2] / 2])
    rad = np.hypot(x[:, 0] - c[0], x[:, 2] - c[2])
    keep = (rad < r0 - r_eff) & (x[:, 1] < h0)
    return x[keep] - [c[0], 0.0, c[2]], float(r_eff)


def run_case(aspect, r0=0.05, mu_r=0.15, device=None):
    h0 = aspect * r0
    col, r_eff = make_column(r0, h0, device=device)
    n = len(col)
    box = max(0.9, 10 * r0 * (1 + aspect))        # wide enough for runout
    cx = box / 2
    x = col + [cx, r_eff * 1.05, cx]              # rest just above floor
    x[:, 1] = np.maximum(x[:, 1], r_eff * 1.05)

    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=r_eff, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(box, max(0.5, 2 * h0), box),
                 model="linear", kn=KN, cn=CN, ct=CN, mu=0.5, mu_r=mu_r,
                 gravity=(0.0, -9.81, 0.0), device=device)
    sim.set_state(x=x, v=np.zeros_like(x))
    dt = 0.1 * math.sqrt(MASS / KN)

    t_max = 3.0 + 0.5 * aspect
    ke_static = 2e-3 * MASS * 9.81 * R     # scale-aware static criterion
    ke_n = 1.0
    while sim.time < t_max:
        for _ in range(2000):
            sim.step(dt)
        ke_n = sim.energy()["ke"] / n
        if ke_n < ke_static:
            break

    xs = sim.get_state()[0]
    assert np.isfinite(xs).all()
    bottom = xs[xs[:, 1] < 4 * r_eff]
    rad = np.hypot(bottom[:, 0] - cx, bottom[:, 2] - cx)
    r_inf = float(np.quantile(rad, 0.98))
    return {"aspect": aspect, "n": n, "r0": r0,
            "r_inf": round(r_inf, 4),
            "runout": round((r_inf - r0) / r0, 3),
            "ke_per_n": ke_n, "static": bool(ke_n < ke_static)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--r0", type=float, default=0.05,
                    help="column radius m (resolution: r0/particle dia)")
    ap.add_argument("--mu-r", type=float, default=0.15)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    results = []
    for a in (0.5, 0.9, 1.4, 2.5):
        r_ = run_case(a, r0=args.r0, mu_r=args.mu_r, device=args.device)
        results.append(r_)
        print(f"a={a:<4} n={r_['n']:<6} runout={r_['runout']:<6} "
              f"static={r_['static']}")

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)

    runs = [r_["runout"] for r_ in results]
    ok_mono = all(b > a_ for a_, b in zip(runs, runs[1:]))
    low = [r_ for r_ in results if r_["aspect"] <= 1.5]
    coef = float(np.polyfit([r_["aspect"] for r_ in low],
                            [r_["runout"] for r_ in low], 1)[0]) \
        if len(low) >= 2 else float("nan")
    ok_coef = 0.9 < coef < 1.6
    ok_static = all(r_["static"] for r_ in results)
    print(f"GATE a (monotonic): {ok_mono}")
    print(f"GATE b (low-a coefficient {coef:.2f} in [0.9,1.6]): {ok_coef}")
    print(f"GATE c (final static): {ok_static}")
    print("T1-5 STAGE-1", "GREEN" if (ok_mono and ok_coef and ok_static)
          else "RED")


if __name__ == "__main__":
    main()
