"""Comparison harness (SPEC §6) — four-way: SimTalks / EDEM / Rocky / ZWDEM.

Each code drops its result under results/<code>/:  particles_final.npz (key 'xyz'
in metres, or x/y/z arrays) + meta.json. This harness applies the SAME
measure.repose_angle to every code, then tabulates correctness (angle, cross-code
spread, optional vs experiment) and efficiency (wall-clock, particle-steps/s).

  python harness.py [--results DIR] [--codes simtalks edem rocky zwdem] [--ref-angle 28.0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from measure import repose_angle


def load_result(d):
    npz = np.load(os.path.join(d, "particles_final.npz"))
    xyz = npz["xyz"] if "xyz" in npz.files else np.c_[npz["x"], npz["y"], npz["z"]]
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    return np.asarray(xyz, float), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--codes", nargs="*", default=["simtalks", "edem", "rocky", "zwdem"])
    ap.add_argument("--ref-angle", type=float, default=None, help="experimental repose angle (deg)")
    args = ap.parse_args()

    rows = []
    for code in args.codes:
        d = os.path.join(args.results, code)
        if not os.path.exists(os.path.join(d, "particles_final.npz")):
            print(f"[skip] {code}: no particles_final.npz")
            continue
        xyz, meta = load_result(d)
        pd = meta.get("particle_diameter") or 2 * meta.get("particle_radius", 1e-3)
        res = repose_angle(xyz, pd)
        n, steps = meta.get("n_particles", len(xyz)), meta.get("n_steps", 0)
        wall = meta.get("wall_clock_s", float("nan"))
        psteps = (n * steps / wall) if (steps and wall and wall == wall) else float("nan")
        rows.append({
            "code": code, "angle_deg": res["angle_deg"], "r2": res["r2"],
            "H_mm": res["H"] * 1e3, "n_particles": n,
            "wall_s": wall, "p_steps_per_s": psteps,
            "device": meta.get("device", "?"), "precision": meta.get("precision", "?"),
            "profile_r": res["profile_r"], "profile_h": res["profile_h"],
        })

    if not rows:
        print("no results found"); return

    # --- table ---
    print("\n=== Angle of repose — four-way comparison ===")
    hdr = f"{'code':<10}{'angle°':>8}{'R²':>7}{'H mm':>8}{'N':>10}{'wall s':>10}{'p-steps/s':>13}{'device':>8}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['code']:<10}{r['angle_deg']:>8.2f}{r['r2']:>7.3f}{r['H_mm']:>8.1f}"
              f"{r['n_particles']:>10}{r['wall_s']:>10.1f}{r['p_steps_per_s']:>13.2e}{str(r['device']):>8}")
    angles = [r["angle_deg"] for r in rows if r["angle_deg"] == r["angle_deg"]]
    if len(angles) > 1:
        print(f"\ncross-code angle spread: {max(angles)-min(angles):.2f}° "
              f"(min {min(angles):.2f}, max {max(angles):.2f}, mean {np.mean(angles):.2f})")
    if args.ref_angle is not None:
        print(f"experiment ref = {args.ref_angle:.2f}°  → per-code error:")
        for r in rows:
            print(f"  {r['code']:<10} {r['angle_deg']-args.ref_angle:+.2f}°")
    # efficiency relative to fastest
    ps = [(r["code"], r["p_steps_per_s"]) for r in rows if r["p_steps_per_s"] == r["p_steps_per_s"]]
    if len(ps) > 1:
        best = max(p for _, p in ps)
        print("\nefficiency (× of fastest p-steps/s):")
        for c, p in ps:
            print(f"  {c:<10} {p/best:.2f}×")

    # --- CSV ---
    csv = os.path.join(args.results, "comparison.csv")
    with open(csv, "w") as f:
        f.write("code,angle_deg,r2,H_mm,n_particles,wall_s,p_steps_per_s,device,precision\n")
        for r in rows:
            f.write(f"{r['code']},{r['angle_deg']:.3f},{r['r2']:.3f},{r['H_mm']:.2f},"
                    f"{r['n_particles']},{r['wall_s']:.2f},{r['p_steps_per_s']:.3e},"
                    f"{r['device']},{r['precision']}\n")
    print(f"\nwrote {csv}")

    # --- plots (optional) ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for r in rows:
            if r["profile_r"]:
                ax[0].plot(np.array(r["profile_r"]) * 1e3, np.array(r["profile_h"]) * 1e3,
                           "-o", ms=3, label=f"{r['code']} ({r['angle_deg']:.1f}°)")
        ax[0].set(xlabel="r (mm)", ylabel="free-surface height (mm)", title="radial pile profile")
        ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].bar([r["code"] for r in rows], [r["angle_deg"] for r in rows])
        if args.ref_angle is not None:
            ax[1].axhline(args.ref_angle, ls="--", c="k", label=f"exp {args.ref_angle}°"); ax[1].legend()
        ax[1].set(ylabel="repose angle (°)", title="angle of repose")
        fig.tight_layout()
        png = os.path.join(args.results, "comparison.png")
        fig.savefig(png, dpi=120)
        print(f"wrote {png}")
    except ImportError:
        print("(matplotlib not available — skipped plots)")


if __name__ == "__main__":
    main()
