"""Showcase case 2 -- gas-solid fluidised bed, two-way CFD-DEM.

Demonstrator for the CFD-DEM two-way-coupling moat (built on the T0-17
closure: simtalks.coupling.FluidDEMCoupling + simtalks.fluid.TwoPhaseFluid3D).
Two layers:

  * LOCAL (scale="small", ~minutes on CPU): validates the whole pipeline --
    sweep superficial velocity u_s, measure the bed excess pressure drop,
    recover the Ergun fixed-bed line / Umf knee / fluidisation plateau, and
    render the sub- vs super-Umf states.  Gated by tests/test_showcase_case2.py.
  * PRESENTABLE (scale="big", GPU): the same code at thousands-tens of
    thousands of spheres for the publication figures.  A runs this on the
    cloud GPU instance (see docs/showcase/case2_fluidbed.md); set the device
    via --device cuda.

REDLINE: the bed is enclosed -- open_faces=WALLS_ALL.  A particle bed in an
open domain would silently leak through the EDEM-style outflow faces.

Outputs (into --out): dp_vs_us.csv, dp_vs_us.png, state_sub.npz/.vtp,
state_super.npz/.vtp, and (curve PNG) the Ergun/Umf/plateau overlays.

    python scripts/showcase/case2_fluidbed.py --scale small --out out/case2
    python scripts/showcase/case2_fluidbed.py --scale big --device cuda --out out/case2_big
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
import warp as wp                                                # noqa: E402
from simtalks.particle.engine import DEMSolver, WALLS_ALL                        # noqa: E402
from simtalks.fluid.two_phase import TwoPhaseFluid3D              # noqa: E402
from simtalks.coupling import FluidDEMCoupling                    # noqa: E402

# water / glass-bead system (SI)
RHO_F = 1000.0
MU_F = 1.0e-3
RHO_P = 2500.0
G = 9.81

# scale presets.  Resolution rule: row = 2*n (two lattice cells per fluid
# cell -> ~8 spheres per cell, the T0-17-validated porosity density);
# anything sparser makes the CIC porosity noisy and clamps fire.
SCALES = {
    # gate preset: minimal RESOLVED bed (n=4 fluid, 256 spheres) -- shows
    # all three regimes in a few minutes on CPU (logic, not figure quality)
    "tiny": dict(n=4, layers=4, row=8, r=5.0e-4, spc=2.1, n_sub=30,
                 transient=6000, average=2000, dt=5e-6),
    "small": dict(n=8, layers=4, row=16, r=5.0e-4, spc=2.1, n_sub=40,
                  transient=20000, average=6000, dt=5e-6),
    "medium": dict(n=8, layers=8, row=16, r=5.0e-4, spc=2.1, n_sub=40,
                   transient=25000, average=4000, dt=5e-6),
    "big": dict(n=16, layers=12, row=32, r=5.0e-4, spc=2.1, n_sub=50,
                transient=120000, average=30000, dt=4e-6),
}


def _mass(r):
    return 4.0 / 3.0 * math.pi * r ** 3 * RHO_P


def ergun_dp_dl(u_s, eps, d):
    """Ergun fixed-bed pressure gradient [Pa/m] at superficial velocity u_s."""
    return (150.0 * MU_F * (1.0 - eps) ** 2 * u_s / (eps ** 3 * d * d)
            + 1.75 * RHO_F * (1.0 - eps) * u_s ** 2 / (eps ** 3 * d))


def umf_ergun(eps, d, h_bed):
    """Minimum fluidisation velocity from the Ergun = buoyant-weight balance."""
    def f(u):
        return ergun_dp_dl(u, eps, d) * h_bed \
            - (1.0 - eps) * (RHO_P - RHO_F) * G * h_bed
    lo, hi = 1e-7, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def make_bed(scale, device="cpu", frozen=False):
    """Build an enclosed lattice bed + its two-phase fluid + coupling.

    ``frozen`` pins the particles (FIX_TRANSLATION|FIX_ROTATION): the bed
    then behaves as a rigid packed bed (the Ergun fixed-bed regime),
    used to anchor the pressure-drop measurement.

    Returns (sim, fluid, coup, meta) where meta carries the analytic
    references (eps_bed, d, h_bed, umf, weight-per-area)."""
    p = SCALES[scale]
    n, layers, row, r, spc = p["n"], p["layers"], p["row"], p["r"], p["spc"]
    a = spc * r
    L = max(n * (2.0 * r) * 1.05, row * a)          # cube side >= lattice span
    # rebuild L so the lattice fits with margin and the grid covers it
    L = row * a / 0.95
    h = L / n

    xs = []
    for j in range(layers):
        for i in range(row):
            for k in range(row):
                xs.append([(i + 0.5) * a + 0.5 * (L - row * a),
                           (j + 0.5) * a,
                           (k + 0.5) * a + 0.5 * (L - row * a)])
    n_p = len(xs)
    d = 2.0 * r
    vol_p = 4.0 / 3.0 * math.pi * r ** 3
    eps_bed = 1.0 - vol_p / a ** 3
    h_bed = layers * a
    umf = umf_ergun(eps_bed, d, h_bed)
    w_over_a = n_p * vol_p * (RHO_P - RHO_F) * G / (L * L)

    fluid = TwoPhaseFluid3D(n, L, RHO_F, MU_F, d, u_superficial=0.0,
                            g=G, device=device)
    # frictionless: a clean global momentum audit (the fluid carries the
    # full buoyant weight; wall friction would route a Janssen share off-books
    # in a narrow column -- real physics, but not what this anchor measures)
    sim = DEMSolver(n=n_p, radius=r, mass=_mass(r),
                 box_lo=(0, 0, 0), box_hi=(L, L, L),
                 model="linear", kn=1e3, cn=0.02, mu=0.0,
                 open_faces=WALLS_ALL, gravity=(0.0, -G, 0.0), device=device)
    if frozen:
        from simtalks.particle.engine import FIX_TRANSLATION, FIX_ROTATION
        sim.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * n_p,
                      flags=[FIX_TRANSLATION | FIX_ROTATION] * n_p)
    else:
        sim.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * n_p)
    coup = FluidDEMCoupling(fluid, n_sub=p["n_sub"], eps_min=0.30)
    sim.attach_plugin(coup)
    meta = dict(eps_bed=eps_bed, d=d, h_bed=h_bed, L=L, h=h, umf=umf,
                w_over_a=w_over_a, n_p=n_p, x0=np.array(xs), r=r)
    return sim, fluid, coup, meta


def excess_dp(fluid, meta):
    """Inlet-face excess pressure drop [Pa] = (extrapolated inlet-face
    pressure) - (full-column hydrostatic head).  The first cell centre sits
    half a cell inside the bed, so extrapolate to the face (2nd order)."""
    prof = fluid.pressure_profile()
    p_face = 1.5 * float(prof[0]) - 0.5 * float(prof[1])
    return p_face - RHO_F * G * meta["L"]


def measure_point(sim, fluid, coup, meta, u_s, scale,
                  transient=None, average=None):
    """Set u_s, run a transient, then time-average the excess pressure drop
    and bed metrics over the averaging window (a fluidised bed hovers, so the
    steady value is a time-average, not a fixed point).  ``transient`` /
    ``average`` override the preset (warm-started sweeps use a long first
    transient then short re-equilibration)."""
    p = SCALES[scale]
    transient = p["transient"] if transient is None else transient
    average = p["average"] if average is None else average
    fluid.u_s = float(u_s)
    dt = p["dt"]
    for _ in range(transient):
        sim.step(dt)
    dps, vys = [], []
    for s_i in range(average):
        sim.step(dt)
        if s_i % 200 == 0:
            dps.append(excess_dp(fluid, meta))
            vys.append(float(sim.v.numpy()[:, 1].mean()))
    x = sim.x.numpy()
    y95 = float(np.percentile(x[:, 1], 95))
    return dict(u_s=u_s, dp=float(np.mean(dps)),
                dp_std=float(np.std(dps)), v_mean=float(np.mean(vys)),
                bed_top=y95, clamps=coup.clamp_count())


def sweep(scale, us_over_umf=(0.3, 0.6, 0.9, 1.2, 1.6, 2.2), device="cpu",
          warm=True):
    """Sweep u_s (ramped up through the bed, the physical way).  With
    ``warm`` the bed state carries over between points, so only the first
    point pays the full transient and the rest re-equilibrate (a long first
    settle + short re-equilibration -- amortised, much faster)."""
    sim, fluid, coup, meta = make_bed(scale, device=device)
    p = SCALES[scale]
    recs = []
    for idx, ratio in enumerate(us_over_umf):
        if warm and idx > 0:
            tr = max(p["transient"] // 3, 2000)
        else:
            tr = p["transient"]
        rec = measure_point(sim, fluid, coup, meta, ratio * meta["umf"],
                            scale, transient=tr)
        rec["ratio"] = ratio
        recs.append(rec)
    return recs, meta


def detect_umf(recs, meta):
    """Knee of the Delta-p(u_s) curve: the plateau level is the bed weight;
    Umf is where the rising Ergun line first reaches it.  Returns the
    velocity of the last point still on the rising branch interpolated to
    the plateau."""
    wa = meta["w_over_a"]
    us = np.array([r["u_s"] for r in recs])
    dp = np.array([r["dp"] for r in recs])
    # first index at/above 95% of the plateau
    above = np.where(dp >= 0.95 * wa)[0]
    if len(above) == 0 or above[0] == 0:
        return float("nan")
    i = above[0]
    # linear interpolation of the rising segment to dp = wa
    u0, u1, d0, d1 = us[i - 1], us[i], dp[i - 1], dp[i]
    if d1 == d0:
        return float(u1)
    return float(u0 + (wa - d0) * (u1 - u0) / (d1 - d0))


# -------------------------------------------------------------------------
# determinism
# -------------------------------------------------------------------------

def double_run_bitwise(scale, u_s, steps, device="cpu"):
    """Run the same coupled config twice; return True iff positions and
    velocities are bit-identical (T0-16 determinism, now through the
    atomic-free P2G gather)."""
    def once():
        sim, fluid, coup, meta = make_bed(scale, device=device)
        fluid.u_s = float(u_s)
        for _ in range(steps):
            sim.step(SCALES[scale]["dt"])
        return sim.x.numpy().copy(), sim.v.numpy().copy()
    x1, v1 = once()
    x2, v2 = once()
    return bool(np.array_equal(x1, x2) and np.array_equal(v1, v2))


# -------------------------------------------------------------------------
# outputs
# -------------------------------------------------------------------------

def write_curve_csv(recs, meta, path):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["u_s", "u_s_over_umf", "dp_excess_Pa", "dp_std",
                    "v_mean", "bed_top", "ergun_dp_Pa", "plateau_Pa"])
        for r in recs:
            ergun = ergun_dp_dl(r["u_s"], meta["eps_bed"],
                                meta["d"]) * meta["h_bed"]
            w.writerow([r["u_s"], r["ratio"], r["dp"], r["dp_std"],
                        r["v_mean"], r["bed_top"], ergun, meta["w_over_a"]])


def plot_curve(recs, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    us = np.array([r["u_s"] for r in recs]) * 1e3      # mm/s
    dp = np.array([r["dp"] for r in recs])
    umf = meta["umf"] * 1e3
    wa = meta["w_over_a"]
    uu = np.linspace(0, us.max() * 1.05, 200)
    ergun = [ergun_dp_dl(u * 1e-3, meta["eps_bed"], meta["d"]) * meta["h_bed"]
             for u in uu]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(uu, ergun, "--", color="0.5", label="Ergun fixed-bed")
    ax.axhline(wa, color="C1", ls=":", label="bed weight / area (plateau)")
    ax.axvline(umf, color="C2", ls="-.", label=f"$U_{{mf}}$={umf:.2f} mm/s")
    ax.plot(us, dp, "o-", color="C0", label="CFD-DEM (this work)")
    ax.set_xlabel("superficial velocity $u_s$ [mm/s]")
    ax.set_ylabel(r"excess $\Delta p$ [Pa]")
    ax.set_title("Fluidised-bed pressure drop (two-way CFD-DEM)")
    ax.set_ylim(0, wa * 1.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def export_state(sim, meta, tag, out_dir):
    """Dump particle positions + per-particle speed (velocity colour) as a
    .npz and a numpy-only ASCII .vtp (point cloud) for ParaView."""
    x = sim.x.numpy()
    v = sim.v.numpy()
    speed = np.linalg.norm(v, axis=1)
    np.savez(os.path.join(out_dir, f"state_{tag}.npz"),
             x=x, v=v, speed=speed, radius=meta["r"])
    _write_vtp(os.path.join(out_dir, f"state_{tag}.vtp"), x, speed)
    return float(np.percentile(x[:, 1], 95)), float(speed.max())


def _write_vtp(path, pts, scalar):
    n = len(pts)
    with open(path, "w", encoding="ascii") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" '
                'version="0.1" byte_order="LittleEndian">\n<PolyData>\n')
        f.write(f'<Piece NumberOfPoints="{n}" NumberOfVerts="{n}" '
                'NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">\n')
        f.write('<PointData Scalars="speed">\n<DataArray type="Float32" '
                'Name="speed" format="ascii">\n')
        f.write(" ".join(f"{s:.6g}" for s in scalar))
        f.write('\n</DataArray>\n</PointData>\n<Points>\n')
        f.write('<DataArray type="Float32" NumberOfComponents="3" '
                'format="ascii">\n')
        f.write(" ".join(f"{p[0]:.6g} {p[1]:.6g} {p[2]:.6g}" for p in pts))
        f.write('\n</DataArray>\n</Points>\n<Verts>\n')
        f.write('<DataArray type="Int32" Name="connectivity" '
                'format="ascii">\n')
        f.write(" ".join(str(i) for i in range(n)))
        f.write('\n</DataArray>\n<DataArray type="Int32" Name="offsets" '
                'format="ascii">\n')
        f.write(" ".join(str(i + 1) for i in range(n)))
        f.write('\n</DataArray>\n</Verts>\n</Piece>\n</PolyData>\n'
                '</VTKFile>\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALES), default="small")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="out/case2")
    args = ap.parse_args()
    wp.init()
    os.makedirs(args.out, exist_ok=True)

    print(f"[case2] scale={args.scale} device={args.device}")
    recs, meta = sweep(args.scale, device=args.device)
    write_curve_csv(recs, meta, os.path.join(args.out, "dp_vs_us.csv"))
    plot_curve(recs, meta, os.path.join(args.out, "dp_vs_us.png"))
    umf_meas = detect_umf(recs, meta)
    print(f"[case2] Umf: Ergun={meta['umf']*1e3:.3f}  "
          f"measured-knee={umf_meas*1e3:.3f} mm/s   "
          f"plateau target={meta['w_over_a']:.2f} Pa")
    for r in recs:
        print(f"  u_s={r['u_s']*1e3:6.3f} mm/s ({r['ratio']:.1f} Umf)  "
              f"dp={r['dp']:7.2f} Pa  v_mean={r['v_mean']:+.4f}  "
              f"bed_top={r['bed_top']*1e3:.2f} mm")

    # two presentable states: deep fixed bed + well-fluidised
    sim, fluid, coup, meta = make_bed(args.scale, device=args.device)
    measure_point(sim, fluid, coup, meta, 0.4 * meta["umf"], args.scale)
    export_state(sim, meta, "sub", args.out)
    sim, fluid, coup, meta = make_bed(args.scale, device=args.device)
    measure_point(sim, fluid, coup, meta, 2.0 * meta["umf"], args.scale)
    export_state(sim, meta, "super", args.out)
    print(f"[case2] wrote curve + states to {args.out}/")


if __name__ == "__main__":
    main()
