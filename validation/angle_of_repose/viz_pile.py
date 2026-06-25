"""Render a final particle pile from particles_final.npz -> a PNG (side + top view,
coloured by height). Code-agnostic: works on any code's unified-format npz.

  python viz_pile.py --npz results/full/simtalks/particles_final.npz \
    --radius 0.001 --out results/full/simtalks/pile.png
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description="render final pile (side + top)")
    ap.add_argument("--npz", required=True, help="particles_final.npz (key 'xyz' or x/y/z)")
    ap.add_argument("--out", default=None, help="output PNG (default: <npz dir>/pile.png)")
    ap.add_argument("--radius", type=float, default=0.001, help="particle radius m (for angle label)")
    ap.add_argument("--max-points", type=int, default=250_000, help="subsample for plotting speed")
    ap.add_argument("--label", default=None, help="title prefix (default: parent dir name)")
    args = ap.parse_args()

    d = np.load(args.npz)
    xyz = d["xyz"] if "xyz" in d.files else np.c_[d["x"], d["y"], d["z"]]
    xyz = np.asarray(xyz, float)
    n = len(xyz)
    label = args.label or os.path.basename(os.path.dirname(os.path.abspath(args.npz)))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.npz)), "pile.png")

    # angle (same code-agnostic measure)
    try:
        from measure import repose_angle
        ang = repose_angle(xyz, 2 * args.radius)["angle_deg"]
        ang_s = f"  θ={ang:.2f}°"
    except Exception:
        ang_s = ""

    # centre on pile axis; height above plate
    cx, cy = xyz[:, 0].mean(), xyz[:, 1].mean()
    x = (xyz[:, 0] - cx) * 1e3
    y = (xyz[:, 1] - cy) * 1e3
    z = (xyz[:, 2] - xyz[:, 2].min()) * 1e3      # mm above plate

    idx = np.arange(n)
    if n > args.max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, args.max_points, replace=False)
    xs, ys, zs = x[idx], y[idx], z[idx]
    order = np.argsort(zs)                         # draw low->high so peaks sit on top
    xs, ys, zs = xs[order], ys[order], zs[order]
    ms = 0.6 if n > 100_000 else 2.0

    fig, (axs, axt) = plt.subplots(1, 2, figsize=(13, 5.2))
    sc = axs.scatter(xs, zs, c=zs, cmap="turbo", s=ms, linewidths=0, rasterized=True)
    axs.set_aspect("equal"); axs.set_xlabel("x (mm)"); axs.set_ylabel("z (mm)")
    axs.set_title("side view (x–z)")
    axt.scatter(xs, ys, c=zs, cmap="turbo", s=ms, linewidths=0, rasterized=True)
    axt.set_aspect("equal"); axt.set_xlabel("x (mm)"); axt.set_ylabel("y (mm)")
    axt.set_title("top view (x–y)")
    cb = fig.colorbar(sc, ax=[axs, axt], fraction=0.025, pad=0.02)
    cb.set_label("height (mm)")
    shown = f" (showing {len(idx):,}/{n:,})" if n > args.max_points else ""
    fig.suptitle(f"{label}: final pile  N={n:,}{ang_s}{shown}", fontsize=13)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}  (N={n}, {ang_s.strip() or 'no angle'})")


if __name__ == "__main__":
    main()
