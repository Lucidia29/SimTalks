"""Three-stage repose (settle -> lift cylinder -> repose) forward demo + cross-code compare.

Drives Rocky's FULL three-stage repose THROUGH the RockyDEM external adapter
(framework -> commercial solver, lift ON, Type-A rolling) and compares the repose
ANGLE + throughput against an ALREADY-RUN SimTalks repose result. Unlike settling,
the repose angle IS rolling-convention-sensitive -> both sides must use the SAME
rolling family: SimTalks --rolling rocky_a  ==  Rocky "Type A: Constant Moment"
==  EDEM "Standard". (SPEC.md sec.2.)

  # 1) SimTalks repose (writes results/<scale>/simtalks/{particles_final.npz,meta.json})
  python run_simtalks.py --radius 0.0015 --device cuda --mu-r 0.3 --rolling rocky_a \
    --packing results/<scale>/packing.csv --out results/<scale>/simtalks
  # 2) drive Rocky repose + compare (one command)
  python run_repose_compare.py --radius 0.0015 --device gpu --mu-r 0.3 \
    --packing results/<scale>/packing.csv \
    --simtalks-dir results/<scale>/simtalks --rocky-dir results/<scale>/rocky

LIMIT: Rocky's HEADLESS AddCustomInput truncates large imports (~1e5 ceiling on the
test box). So the adapter-driven Rocky path here is for the MEDIUM scripted run
(<~100k). For the full ~1M run, import the shared packing in the Rocky GUI, run
Type-A repose, export to results/full/rocky/, then compare with harness.py.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (_REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from simtalks.external import RockyDEM
from measure import repose_angle


def main():
    ap = argparse.ArgumentParser(description="three-stage repose forward demo + cross-code compare")
    ap.add_argument("--radius", type=float, default=0.006, help="particle radius m")
    ap.add_argument("--device", default="cpu", help="cpu | gpu (Rocky target via the adapter)")
    ap.add_argument("--packing", default=os.path.join(HERE, "results", "rocky", "packing.csv"))
    ap.add_argument("--ncpus", type=int, default=6)
    ap.add_argument("--dt", type=float, default=None,
                    help="Rocky dt (default: auto = same dt SimTalks used, from its meta.json)")
    ap.add_argument("--mu-r", type=float, default=0.3,
                    help="rolling coeff (MUST match the --mu-r SimTalks used)")
    ap.add_argument("--simtalks-dir", default=os.path.join(HERE, "results", "repose", "simtalks"))
    ap.add_argument("--rocky-dir", default=os.path.join(HERE, "results", "repose", "rocky"))
    ap.add_argument("--rocky-exe", default=None, help="path to Rocky.exe (override per machine)")
    args = ap.parse_args()

    pd = 2.0 * args.radius
    # SimTalks side: load its final particles + meta, measure the angle the SAME way
    st_xyz = np.load(os.path.join(args.simtalks_dir, "particles_final.npz"))["xyz"]
    st = json.load(open(os.path.join(args.simtalks_dir, "meta.json")))
    a_st = repose_angle(np.asarray(st_xyz, float), pd)
    dt = args.dt if args.dt else float(st["dt"])      # default: same dt SimTalks used
    if st.get("rolling") not in ("rocky_a", "standard"):
        print(f"[warn] SimTalks result used rolling='{st.get('rolling')}', not rocky_a/standard "
              f"-> NOT the same family as Rocky Type A; angle compare will be apples-to-oranges.")

    print(f"[forward demo] framework -> RockyDEM adapter ({args.device}) -> Rocky repose "
          f"(mu_r={args.mu_r}, Type A, lift ON, dt={dt:.2e}) ...", flush=True)
    spec = {
        "work_dir": args.rocky_dir, "mu_r": args.mu_r, "ncpus": args.ncpus, "device": args.device,
        "packing": args.packing,
        "env": {"REPOSE_RADIUS": str(args.radius), "REPOSE_PACKING": args.packing,
                "REPOSE_DT": str(dt)},   # NO REPOSE_NO_LIFT -> the build script lifts the cylinder
    }
    if args.rocky_exe:
        spec["rocky_exe"] = args.rocky_exe
    rk = RockyDEM.from_spec(spec)
    rk_xyz = rk.run()
    a_rk = repose_angle(np.asarray(rk_xyz, float), pd)

    # throughput
    st_ps = st.get("p_steps_per_s", float("nan"))
    n_steps_rk = int(round((rk._meta.get("sim_time") or st.get("sim_time", 0.0)) / dt)) if dt else 0
    rk_ps = len(rk_xyz) * n_steps_rk / max(rk.sim_wall or 0.0, 1e-9)

    print(f"\n=== repose cross-code  (r={args.radius*1e3:.1f}mm, device={args.device}, "
          f"mu_r={args.mu_r}, rolling=Type-A/Standard) ===")
    hdr = f"{'code':<10}{'N':>9}{'angle deg':>11}{'R^2':>7}{'p-steps/s':>12}{'sim wall s':>11}"
    print(hdr); print("-" * len(hdr))
    print(f"{'simtalks':<10}{st['n_particles']:>9}{a_st['angle_deg']:>11.2f}{a_st['r2']:>7.3f}"
          f"{st_ps:>12.2e}{st['wall_clock_s']:>11.1f}")
    print(f"{'rocky':<10}{len(rk_xyz):>9}{a_rk['angle_deg']:>11.2f}{a_rk['r2']:>7.3f}"
          f"{rk_ps:>12.2e}{(rk.sim_wall or 0.0):>11.1f}")

    dA = abs(a_st['angle_deg'] - a_rk['angle_deg'])
    print(f"\ncross-code repose angle: dtheta = {dA:.2f} deg "
          f"({dA / max(a_rk['angle_deg'], 1e-9) * 100:.1f}% of Rocky)")
    if st_ps == st_ps and rk_ps == rk_ps:
        print(f"throughput ({args.device}): rocky/simtalks = {rk_ps / max(st_ps,1e-9):.2f}x")
    print("note: residual angle gap is integration/contact detail (mu_r value is a calib knob, "
          "not cross-code portable). Convention now aligned (Type A == Standard == rocky_a).")


if __name__ == "__main__":
    main()
