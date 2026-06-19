"""T1-1 angle of repose: pour-formed heap, friction parameter sweep.

Stage-1 validation gates (physical sensibility) —
  (a) repose angle increases monotonically with rolling resistance mu_r
      (the dominant heap-forming parameter for spheres; CPU pre-study:
      mu_r 0.05 -> 4 deg flat spread, mu_r 0.30 -> 27 deg cone, matching
      the central finding of Zhou et al. 2002);
  (b) angle increases with sliding friction mu_s at fixed mu_r (endpoints);
  (c) strong-friction case lands in the experimental 15-35 deg band.
Quantitative comparison against the Zhou et al. (2002) correlation waits for
verified coefficients (validation_data manual-check queue).

Method: disk injector pours N spheres onto the floor of a wide box; after
settling, the heap surface profile is extracted by radial binning and the
angle fitted on the flank (25-80% of heap radius).

Writes docs/report_t1_repose/results.json + summary.csv + per-case PNG.
"""

import argparse
import json
import math
import os

import numpy as np

from simtalks.particle.engine import DEMSolver, INACTIVE
from simtalks.particle.generate import DiskInjector, park_inactive

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_t1_repose")

R = 0.004
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e4
CN = 2.0 * 0.3 * math.sqrt(KN * MASS / 2.0)


def measure_repose(x, center_xz, rmin_frac=0.25, rmax_frac=0.80, nbins=24):
    """Fit the heap flank angle from the radial top-surface profile."""
    r = np.hypot(x[:, 0] - center_xz[0], x[:, 2] - center_xz[1])
    h = x[:, 1]
    r_heap = np.quantile(r, 0.98)
    sel_lo, sel_hi = rmin_frac * r_heap, rmax_frac * r_heap
    bins = np.linspace(sel_lo, sel_hi, nbins + 1)
    rs, hs = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (r >= b0) & (r < b1)
        if m.sum() >= 5:
            rs.append(0.5 * (b0 + b1))
            hs.append(np.quantile(h[m], 0.95))
    if len(rs) < 6:
        return float("nan"), 0.0
    rs, hs = np.array(rs), np.array(hs)
    slope, icept = np.polyfit(rs, hs, 1)
    resid = hs - (slope * rs + icept)
    r2 = 1.0 - resid.var() / hs.var() if hs.var() > 0 else 0.0
    return math.degrees(math.atan(-slope)), float(r2)


def run_case(mu_s, mu_r, n=6000, device=None, seed=11, dump_png=True):
    box = 0.7
    cx = box / 2.0
    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(box, 0.8, box),
                 model="linear", kn=KN, cn=CN, ct=CN, mu=mu_s, mu_r=mu_r,
                 gravity=(0.0, -9.81, 0.0), device=device)
    park_inactive(sim, range(n))
    # gentle pour: low height/speed so the heap is built, not bombarded
    inj = DiskInjector(sim, center=(cx, 0.12, cx), radius=0.03,
                       speed=0.3, rate=1500.0, particle_radius=R, seed=seed)
    dt = 0.1 * math.sqrt(MASS / KN)
    t_pour = n / inj.rate + 0.3
    steps_pour = int(t_pour / dt)
    for _ in range(steps_pour):
        sim.step(dt)
        inj.update(sim.time, dt)
    # settle: keep the injector draining (rate may saturate below request —
    # review_d6 finding), then run until kinetic energy per particle is tiny
    for _ in range(40):
        for _ in range(2000):
            sim.step(dt)
            if inj.pool:
                inj.update(sim.time, dt)
        e = sim.energy()
        n_act = int(((sim.flags.numpy() & INACTIVE) == 0).sum())
        if n_act and not inj.pool and e["ke"] / n_act < 1e-9:
            break
    if inj.injected < n:
        print(f"WARNING: injected {inj.injected}/{n} "
              f"(rate saturated at capacity {inj.capacity}/batch)")
    xs = sim.get_state()[0]
    act = xs[(sim.flags.numpy() & INACTIVE) == 0]
    ang, r2 = measure_repose(act, (cx, cx))
    if dump_png:
        try:
            from simtalks.io.viz import dump_frame, snapshot
            os.makedirs(OUT, exist_ok=True)
            tag = f"mus{mu_s:g}_mur{mu_r:g}"
            vtp = os.path.join(OUT, f"heap_{tag}.vtp")
            dump_frame(vtp, act, R)
            snapshot(vtp, os.path.join(OUT, f"heap_{tag}.png"), point_size=5.0)
        except Exception as exc:   # rendering optional on headless cloud
            print("render skipped:", exc)
    return {"mu_s": mu_s, "mu_r": mu_r, "n_active": len(act),
            "angle_deg": round(ang, 2), "fit_r2": round(r2, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--n", type=int, default=6000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cases = [(0.4, 0.05), (0.4, 0.15), (0.4, 0.30),
             (0.2, 0.30), (0.6, 0.30), (0.6, 0.15)]
    results = []
    for mu_s, mu_r in cases:
        res = run_case(mu_s, mu_r, n=args.n, device=args.device)
        results.append(res)
        print(f"mu_s={mu_s:<4} mu_r={mu_r:<5} -> "
              f"angle={res['angle_deg']:>6.2f} deg  (R2={res['fit_r2']})")

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(OUT, "summary.csv"), "w", encoding="utf-8") as f:
        f.write("mu_s,mu_r,angle_deg,fit_r2,n_active\n")
        for r_ in results:
            f.write(f"{r_['mu_s']},{r_['mu_r']},{r_['angle_deg']},"
                    f"{r_['fit_r2']},{r_['n_active']}\n")

    # gates (a)-(c)
    a = {(r_["mu_s"], r_["mu_r"]): r_["angle_deg"] for r_ in results}
    ok_mono_mur = a[(0.4, 0.05)] < a[(0.4, 0.15)] < a[(0.4, 0.30)]
    ok_mono_mus = a[(0.2, 0.30)] < a[(0.6, 0.30)]
    strong = a[(0.6, 0.30)]
    ok_band = 15.0 < strong < 35.0
    print(f"GATE a (mono in mu_r): {ok_mono_mur}")
    print(f"GATE b (mu_s endpoints): {ok_mono_mus}")
    print(f"GATE c (strong-friction in 15-35 deg): {ok_band} ({strong:.1f} deg)")
    if ok_mono_mur and ok_mono_mus and ok_band:
        print("T1-1 STAGE-1 GREEN")
    else:
        print("T1-1 STAGE-1 RED")


if __name__ == "__main__":
    main()
