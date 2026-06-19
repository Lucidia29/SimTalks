"""Generate a dev-scale packed-particle input for Rocky's AddCustomInput.

Rocky custom-input CSV columns (from the reference convert_repose_csv.py):
  x,y,z, nx,ny,nz,angle, ux,uy,uz, wx,wy,wz, size, release   (SI: metres, size=diameter)

A jittered cubic grid of spheres inside the cylinder (R, fill height); Rocky
settles it under gravity before the lift. Same particle size as the SimTalks dev
run so the two CPU runs are comparable.
"""
import argparse
import csv
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius", type=float, default=0.006)
    ap.add_argument("--cyl-R", type=float, default=0.0995)
    ap.add_argument("--fill-height", type=float, default=0.36)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "rocky", "packing.csv"))
    args = ap.parse_args()

    r = args.radius
    d = 2 * r
    s = 2.12 * r                       # grid pitch (> diameter, no overlap)
    Rin = args.cyl_R - 1.5 * r
    rng = np.random.default_rng(0)
    jit = 0.15 * r

    xs = np.arange(-Rin, Rin + 1e-9, s)
    zs = np.arange(r + 0.002, args.fill_height, s)
    rows = []
    for z in zs:
        for x in xs:
            for y in xs:
                if x * x + y * y <= (Rin - r) ** 2:
                    rows.append((x + rng.uniform(-jit, jit),
                                 y + rng.uniform(-jit, jit),
                                 z + rng.uniform(-jit, jit)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "nx", "ny", "nz", "angle",
                    "ux", "uy", "uz", "wx", "wy", "wz", "size", "release"])
        for (x, y, z) in rows:
            w.writerow([f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", 1.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"{d:.6f}", 0.0])
    print(f"wrote {len(rows)} particles (r={r*1e3:.1f}mm) -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
