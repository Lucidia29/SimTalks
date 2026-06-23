"""Phase B — settling forward demo + cross-code comparison (CPU dev OR GPU large-scale).

Runs Rocky settling THROUGH the RockyDEM external adapter (framework drives the
commercial solver forward) and compares the packed bed (height, packing fraction)
+ throughput against an ALREADY-RUN SimTalks settling result. Convention-robust
(mu_r=0, normal-contact-dominated bulk metrics).

GPU large-scale validation on a CUDA desktop (see GPU_SETTLE.md):
  1) python rocky/gen_packing.py --radius 0.001 --out results/gpu/packing.csv
  2) python run_simtalks.py --settle-only --radius 0.001 --device cuda \\
       --packing results/gpu/packing.csv --out results/gpu/simtalks
  3) python run_settle_compare.py --radius 0.001 --device gpu \\
       --packing results/gpu/packing.csv \\
       --simtalks-dir results/gpu/simtalks --rocky-dir results/gpu/rocky
     (Rocky dt defaults to the dt SimTalks used; this one command drives Rocky too)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from simtalks.external import RockyDEM

R_CYL = 0.1   # cylinder inner radius (geometry), used for packing fraction


def bed(xyz, r):
    z = np.asarray(xyz)[:, 2]
    H = float(np.percentile(z, 99)) + r
    v_solid = len(xyz) * (4.0 / 3.0 * math.pi * r ** 3)
    return H, v_solid / (math.pi * R_CYL * R_CYL * max(H, 1e-9))


def main():
    ap = argparse.ArgumentParser(description="settling forward demo + cross-code compare")
    ap.add_argument("--radius", type=float, default=0.006, help="particle radius m (GPU full=0.001)")
    ap.add_argument("--device", default="cpu", help="cpu | gpu (Rocky target via the adapter)")
    ap.add_argument("--packing", default=os.path.join(HERE, "results", "rocky", "packing.csv"))
    ap.add_argument("--ncpus", type=int, default=6)
    ap.add_argument("--dt", type=float, default=None,
                    help="Rocky dt (default: auto = same dt SimTalks used, from its meta.json)")
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--simtalks-dir", default=os.path.join(HERE, "results", "settle", "simtalks"))
    ap.add_argument("--rocky-dir", default=os.path.join(HERE, "results", "settle", "rocky"))
    ap.add_argument("--rocky-exe", default=None, help="path to Rocky.exe (override per machine)")
    args = ap.parse_args()

    st = json.load(open(os.path.join(args.simtalks_dir, "meta.json")))
    dt = args.dt if args.dt else float(st["dt"])   # default: same dt SimTalks used (fair compare)

    print(f"[forward demo] framework -> RockyDEM adapter ({args.device}) -> Rocky settling "
          f"(dt={dt:.2e}) ...", flush=True)
    spec = {
        "work_dir": args.rocky_dir, "mu_r": 0.0, "ncpus": args.ncpus, "device": args.device,
        "packing": args.packing,   # also the adapter's existence pre-check (not just env)
        "env": {"REPOSE_NO_LIFT": "1", "REPOSE_RADIUS": str(args.radius),
                "REPOSE_PACKING": args.packing, "REPOSE_DT": str(dt),
                "REPOSE_DURATION": str(args.duration)},
    }
    if args.rocky_exe:
        spec["rocky_exe"] = args.rocky_exe
    rk = RockyDEM.from_spec(spec)
    xyz = rk.run()
    H_rk, phi_rk = bed(xyz, args.radius)
    n_steps = int(round(args.duration / dt))
    ps_rk = len(xyz) * n_steps / max(rk.sim_wall or 0.0, 1e-9)

    print(f"\n=== settling cross-code  (r={args.radius*1e3:.1f}mm, device={args.device}, "
          f"mu_r=0, convention-robust) ===")
    hdr = f"{'code':<10}{'N':>9}{'H_bed mm':>10}{'phi':>8}{'p-steps/s':>12}{'sim wall s':>11}"
    print(hdr); print("-" * len(hdr))
    print(f"{'simtalks':<10}{st['n_particles']:>9}{st['H_bed'] * 1e3:>10.1f}"
          f"{st['packing_fraction']:>8.3f}{st['p_steps_per_s']:>12.2e}{st['wall_clock_s']:>11.1f}")
    print(f"{'rocky':<10}{len(xyz):>9}{H_rk * 1e3:>10.1f}{phi_rk:>8.3f}"
          f"{ps_rk:>12.2e}{(rk.sim_wall or 0.0):>11.1f}")

    dH = abs(st['H_bed'] * 1e3 - H_rk * 1e3)
    dphi = abs(st['packing_fraction'] - phi_rk)
    print(f"\ncross-code correctness: dH_bed={dH:.1f}mm ({dH / (st['H_bed'] * 1e3) * 100:.2f}%), "
          f"dphi={dphi:.3f} ({dphi / st['packing_fraction'] * 100:.2f}%)")
    print(f"throughput ({args.device}): rocky/simtalks = {ps_rk / st['p_steps_per_s']:.1f}x")


if __name__ == "__main__":
    main()
