"""Repose-angle measurement (SPEC §5) — code-agnostic.

Takes a final particle position array (N,3) in metres and returns the angle of
repose by fitting the pile's radial free-surface flank. The SAME function is
applied to SimTalks / EDEM / Rocky / ZWDEM outputs so the comparison measures
the pile, not the measurement.

Protocol:
  r = sqrt((x-cx)^2 + (y-cy)^2)  about the xy centroid (pile axis)
  bin by r (bin width = bin_w_factor * particle_diameter); per bin the free
  surface = 95th percentile of height h = z - z_plate
  fit a line to the FLANK (exclude flat top r<top_frac*rmax and toe h<toe_frac*H)
  angle = atan(|dh/dr|)
"""
from __future__ import annotations

import numpy as np


def repose_angle(xyz, particle_diameter, *, top_frac=0.15, toe_frac=0.10,
                 bin_w_factor=2.0, min_per_bin=5):
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    cx, cy = float(x.mean()), float(y.mean())
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    h = z - float(z.min())                      # height above plate
    H = float(h.max())
    rmax = float(r.max())

    bw = bin_w_factor * particle_diameter
    edges = np.arange(0.0, rmax + bw, bw)
    rc, hs = [], []
    for i in range(len(edges) - 1):
        m = (r >= edges[i]) & (r < edges[i + 1])
        if int(m.sum()) < min_per_bin:
            continue
        rc.append(0.5 * (edges[i] + edges[i + 1]))
        hs.append(float(np.percentile(h[m], 95)))   # free surface
    rc = np.array(rc)
    hs = np.array(hs)

    out = {"angle_deg": float("nan"), "r2": float("nan"),
           "H": H, "rmax": rmax, "n_particles": int(len(x)),
           "profile_r": rc.tolist(), "profile_h": hs.tolist()}
    flank = (rc > top_frac * rmax) & (hs > toe_frac * H)
    if int(flank.sum()) < 3:
        return out
    slope, intercept = np.polyfit(rc[flank], hs[flank], 1)
    pred = slope * rc[flank] + intercept
    ss_res = float(((hs[flank] - pred) ** 2).sum())
    ss_tot = float(((hs[flank] - hs[flank].mean()) ** 2).sum())
    out["angle_deg"] = float(np.degrees(np.arctan(abs(slope))))
    out["r2"] = (1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return out


if __name__ == "__main__":
    import sys
    d = np.load(sys.argv[1])
    xyz = d["xyz"] if "xyz" in d else np.c_[d["x"], d["y"], d["z"]]
    pd = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-3
    res = repose_angle(xyz, pd)
    print(f"angle = {res['angle_deg']:.2f} deg  (R^2={res['r2']:.3f}, "
          f"H={res['H']*1e3:.1f}mm, rmax={res['rmax']*1e3:.1f}mm, N={res['n_particles']})")
