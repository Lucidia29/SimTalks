"""Lid-driven cavity V&V against Ghia, Ghia & Shin (1982).

Runs the MAC projection solver (simtalks.fluid.mac2d) to steady state and
compares the centreline u(y) and v(x) profiles to the tabulated benchmark in
docs/validation_data/ghia_1982_cavity.csv.  Reports max and RMS deviation at
the interior Ghia nodes (the wall endpoints are boundary-exact by construction
and excluded), and shows grid convergence across resolutions.

    python scripts/cavity_ghia.py --Re 100 --grids 64,128
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simtalks.fluid.mac2d import MACSolver2D   # noqa: E402

GHIA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "docs", "validation_data", "ghia_1982_cavity.csv")


def load_ghia(Re):
    u_y, u_val, v_x, v_val = [], [], [], []
    with open(GHIA_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["Re"]) != int(Re):
                continue
            if row["profile"] == "u_vertical":
                u_y.append(float(row["coord"]))
                u_val.append(float(row["value"]))
            else:
                v_x.append(float(row["coord"]))
                v_val.append(float(row["value"]))
    return (np.array(u_y), np.array(u_val), np.array(v_x), np.array(v_val))


def _dev(sim_coord, sim_val, ref_coord, ref_val):
    """max & RMS deviation of the simulation (interpolated onto the reference
    nodes) vs the reference, excluding wall endpoints coord in {0,1}."""
    interior = (ref_coord > 1e-9) & (ref_coord < 1.0 - 1e-9)
    rc, rv = ref_coord[interior], ref_val[interior]
    si = np.interp(rc, sim_coord, sim_val)
    d = si - rv
    return float(np.max(np.abs(d))), float(math.sqrt(np.mean(d * d)))


def run(n, Re, steady_tol=1e-6, verbose=False):
    s = MACSolver2D(n, Re)
    info = s.run_to_steady(steady_tol=steady_tol, verbose=verbose)
    yu, uu = s.centerline_u()
    xv, vv = s.centerline_v()
    return info, (yu, uu), (xv, vv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--grids", type=str, default="64,128")
    ap.add_argument("--steady_tol", type=float, default=1e-6)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()

    gy, gu, gx, gv = load_ghia(args.Re)
    grids = [int(x) for x in args.grids.split(",")]
    print(f"Lid-driven cavity vs Ghia 1982, Re={args.Re:g}")
    print(f"{'n':>5} {'steps':>7} {'resid':>10} "
          f"{'u maxdev':>9} {'u rms':>9} {'v maxdev':>9} {'v rms':>9}")
    last = None
    for n in grids:
        info, (yu, uu), (xv, vv) = run(n, args.Re, args.steady_tol, args.verbose)
        u_max, u_rms = _dev(yu, uu, gy, gu)
        v_max, v_rms = _dev(xv, vv, gx, gv)
        print(f"{n:>5} {info['steps']:>7} {info['residual']:>10.2e} "
              f"{u_max:>9.4f} {u_rms:>9.4f} {v_max:>9.4f} {v_rms:>9.4f}")
        last = (n, yu, uu, xv, vv)

    if args.dump and last is not None:
        n, yu, uu, xv, vv = last
        # extrema anchors (location-independent of the interpolation grid)
        iu = int(np.argmin(uu)); iv_min = int(np.argmin(vv)); iv_max = int(np.argmax(vv))
        gu_i = int(np.argmin(gu)); gvmin_i = int(np.argmin(gv)); gvmax_i = int(np.argmax(gv))
        print(f"\nextrema (n={n}) vs Ghia:")
        print(f"  u_min : sim {uu[iu]:+.5f} @ y={yu[iu]:.4f}   "
              f"Ghia {gu[gu_i]:+.5f} @ y={gy[gu_i]:.4f}")
        print(f"  v_max : sim {vv[iv_max]:+.5f} @ x={xv[iv_max]:.4f}   "
              f"Ghia {gv[gvmax_i]:+.5f} @ x={gx[gvmax_i]:.4f}")
        print(f"  v_min : sim {vv[iv_min]:+.5f} @ x={xv[iv_min]:.4f}   "
              f"Ghia {gv[gvmin_i]:+.5f} @ x={gx[gvmin_i]:.4f}")
        print("\n per-node v(x) sim vs Ghia (interior):")
        for xc, vc in zip(gx, gv):
            if 1e-9 < xc < 1 - 1e-9:
                si = float(np.interp(xc, xv, vv))
                print(f"  x={xc:.4f}  sim {si:+.5f}  Ghia {vc:+.5f}  d={si-vc:+.5f}")


if __name__ == "__main__":
    main()
