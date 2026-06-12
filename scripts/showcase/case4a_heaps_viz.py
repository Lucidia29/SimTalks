"""Heap visualization for showcase case 4a.

Runs 3 simulations with different rolling friction mu_r on a larger cone,
then plots settled heaps side-by-side. Demonstrates visually: micro-parameter
controls macro shape.

Designed for GPU; also works on CPU (slower).

    python case4a_heaps_viz.py [--n-target 4000] [--steps 4000]
                               [--out heaps.png] [--save-npz pos.npz]
"""

import argparse
import math
import os
import sys
import time

import numpy as np

try:
    import poc2_repose_mur as p2
except ImportError:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
    sys.path.insert(0, os.path.join(_ROOT, "experiments", "diff"))
    import poc2_repose_mur as p2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize

MU_R_VALUES = [0.05, 0.20, 0.40]
SEED = 42


def find_base_for_n(target_n, r=p2.R, theta0=p2.THETA0_DEG):
    lo, hi = 4 * 2 * r, 50 * 2 * r
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        x0 = p2.build_cone(r, theta0, mid, seed=0)
        if len(x0) < target_n:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-target", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--out", default=None)
    parser.add_argument("--save-npz", default=None)
    args = parser.parse_args()

    if args.out is None:
        _HERE = os.path.dirname(os.path.abspath(__file__))
        _ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
        args.out = os.path.join(_ROOT, "docs", "showcase", "figs",
                                "case4a_heaps.png")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    base = find_base_for_n(args.n_target)
    x0 = p2.build_cone(p2.R, p2.THETA0_DEG, base, seed=SEED)
    n = len(x0)
    steps = args.steps
    print(f"particles: {n}, base_radius: {base:.4f} m, steps: {steps}")
    print(f"mu_r sweep: {MU_R_VALUES}")

    ws = p2.Workspace(n, steps, n * p2.SLOTS_PER_PARTICLE)
    results = []
    for mu_r in MU_R_VALUES:
        print(f"\n--- mu_r = {mu_r:.2f} ---")
        t0 = time.perf_counter()
        r = p2.run_repose(ws, x0, mu_r, mu_s_val=p2.MU_S,
                          soft_q=8.0, tape_window=None, verbose=True)
        pos = ws.x.numpy()[steps].copy()
        dt = time.perf_counter() - t0
        print(f"  repose angle = {r['alpha_deg']:.1f} deg  ({dt:.1f} s)")
        results.append({"mu_r": mu_r, "alpha_deg": r["alpha_deg"],
                        "flank_deg": r["flank_angle_deg"], "pos": pos})

    if args.save_npz:
        np.savez(args.save_npz,
                 **{f"pos_{r['mu_r']:.2f}": r["pos"] for r in results},
                 mu_r_values=np.array(MU_R_VALUES),
                 alphas=np.array([r["alpha_deg"] for r in results]))
        print(f"saved {args.save_npz}")

    # -- plot -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    z_all = np.concatenate([r["pos"][:, 2] for r in results])
    x_all = np.concatenate([r["pos"][:, 0] for r in results])
    z_max_mm = z_all.max() * 1000
    x_lo_mm = x_all.min() * 1000 - 5
    x_hi_mm = x_all.max() * 1000 + 5
    norm = Normalize(vmin=0.0, vmax=z_max_mm)

    for idx, (ax, res) in enumerate(zip(axes, results)):
        pos = res["pos"]
        x_mm = pos[:, 0] * 1000
        z_mm = pos[:, 2] * 1000

        order = np.argsort(z_mm)
        x_mm, z_mm = x_mm[order], z_mm[order]

        x_span = x_hi_mm - x_lo_mm
        subplot_width_pts = (fig.get_size_inches()[0] / 3.0) * 72
        diam_pts = 2.0 * p2.R * 1000 / x_span * subplot_width_pts * 0.88
        marker_s = (math.pi / 4) * diam_pts ** 2

        sc = ax.scatter(x_mm, z_mm, c=z_mm, cmap="plasma", norm=norm,
                        s=marker_s, edgecolors="#222222", linewidths=0.3,
                        alpha=0.95, zorder=2)

        ax.fill_between([x_lo_mm, x_hi_mm], -2, 0,
                        color="#d0cec7", zorder=0)
        ax.axhline(0, color="#555555", lw=2.5, zorder=1)

        cx = np.median(pos[:, 0]) * 1000
        half_w = base * 1000 * 0.92
        angle_rad = math.radians(res["alpha_deg"])
        peak_z = half_w * math.tan(angle_rad)
        ax.plot([cx, cx + half_w], [peak_z, 0],
                ls="--", color="white", lw=2.4, alpha=0.85, zorder=4)
        ax.plot([cx, cx - half_w], [peak_z, 0],
                ls="--", color="white", lw=2.4, alpha=0.85, zorder=4)
        ax.plot([cx, cx + half_w], [peak_z, 0],
                ls="--", color="#1565C0", lw=1.6, alpha=0.9, zorder=5)
        ax.plot([cx, cx - half_w], [peak_z, 0],
                ls="--", color="#1565C0", lw=1.6, alpha=0.9, zorder=5)

        label = f"$\\mu_r$ = {res['mu_r']:.2f}"
        angle_label = f"$\\alpha$ = {res['alpha_deg']:.1f}°"
        ax.set_title(f"{label}\n{angle_label}",
                     fontsize=15, fontweight="bold", pad=10)

        ax.set_xlim(x_lo_mm, x_hi_mm)
        ax.set_ylim(-2, z_max_mm * 1.15)
        ax.set_aspect("equal")
        ax.set_xlabel("x  [mm]", fontsize=12)
        if idx == 0:
            ax.set_ylabel("z  [mm]", fontsize=12)
        ax.tick_params(labelsize=10)
        ax.grid(True, alpha=0.08, zorder=0)

    cbar = fig.colorbar(sc, ax=axes.tolist(), shrink=0.68, pad=0.02,
                        aspect=22)
    cbar.set_label("height z  [mm]", fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle(
        "Micro-parameter controls macro shape: "
        "settled heap under different rolling friction $\\mu_r$\n"
        f"({n} particles, Hertz + EPSD rolling resistance, "
        f"$\\mu_s$ = {p2.MU_S}, seed {SEED})",
        fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.92, 0.94])
    fig.savefig(args.out, dpi=200, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
