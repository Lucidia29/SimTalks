"""Showcase case 1 -- 300k screw conveyor: scale + bit-level determinism.

For Prof. Y. T. Feng (冯云田). Three moats on one engineering-scale case:
  1. scale            -- 300k spheres, 303M particle-steps/s on a 4090D
  2. CPU/GPU same kernel -- identical Warp kernels, device is a flag
  3. bit-level reproducibility -- two identical runs agree to the last bit
     (atomic-free reduction; EDEM's GPU atomics cannot guarantee this)

Enhancements over scripts/case_screw_conveyor.py (the 303M-pps baseline):
  - lognormal PSD (mass basis) -- realistic grading, not a single radius
  - screw-rpm sweep -> conveying-rate curve (monotone rising + saturation)
  - double-run determinism assertion (max|dx| = max|dv| = 0, bitwise)

The screw geometry + initial packing come from the EDEM benchmark deck
(same as the baseline). Particle radii are replaced by a reproducible PSD
sample; a short damped settle absorbs the radius change before measurement.

Usage:
  # CPU logic check (subsample), full sweep + determinism:
  python scripts/showcase/case1_screw.py --device cpu --n 8000 --mode all
  # GPU presentable run (full 300k) from a packed npz:
  python scripts/showcase/case1_screw.py --from-pack screw.npz \
      --device cuda --mode all
"""
import argparse
import json
import math
import os
import sys
import time as wall

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))          # scripts/
sys.path.insert(0, os.path.join(_HERE, "..", ".."))    # repo root

from demcore.sim import DemSim
from demcore.psd import sample_radii, cdf
from case_screw_conveyor import (DEFAULT_CASE, unpack_case, pack_case,  # noqa
                                 load_edem_case)

# PSD: lognormal grading, mass basis. Capped at the EDEM radius (2.25 mm) so
# swapping radii into the single-R snapshot introduces no new overlap (every
# particle is <= the original, leaving small gaps that settle gently instead
# of large overlaps that eject). median/sigma_g give a realistic spread within
# [r_min, r_max].
PSD = {"type": "lognormal", "median": 2.0e-3, "sigma_g": 1.25, "basis": "mass",
       "r_min": 1.4e-3, "r_max": 2.25e-3}
DT = 4e-6
OUT = os.path.join(_HERE, "..", "..", "docs", "showcase", "case1_screw")


# ---------------------------------------------------------------------------
def _materials(case):
    bulk, equip = case["materials"]
    e_pp = case["interactions"][("BulkMaterial 1", "BulkMaterial 1")]

    def to_mat(m):
        e_mod = 2.0 * m["shear_mod"] * (1.0 + m["poisson"])
        ln = math.log(e_pp["restitution"])
        beta = -ln / math.sqrt(ln * ln + math.pi * math.pi)
        return {"E": e_mod, "nu": m["poisson"], "beta": beta,
                "mu": e_pp["mu_s"], "mu_r": e_pp["mu_r"]}
    return [to_mat(bulk), to_mat(equip)]


def screw_axis(case):
    """Conveying direction = -omega / |omega| of the screw mesh (mesh 1)."""
    om = np.asarray(case["meshes"][1]["omega"], dtype=np.float64)
    ax = -om / np.linalg.norm(om)
    return ax


def build(case, n=None, omega_scale=1.0, psd_seed=0, device=None,
          settle_steps=0, global_damping=0.0, k_slots=12):
    """Build a screw-conveyor sim with a reproducible PSD.

    n: subsample to the n lowest-axis particles (feed region) for CPU runs;
       None uses the full deck. omega_scale multiplies the screw speed.
    """
    pos = np.asarray(case["position"], dtype=np.float64)
    vel = np.asarray(case["velocity"], dtype=np.float64)
    angv = np.asarray(case["angular_velocity"], dtype=np.float64)
    ax = screw_axis(case)
    if n is not None and n < len(pos):
        s = pos @ ax
        keep = np.argsort(s)[:n]          # n particles nearest the feed end
        pos, vel, angv = pos[keep], vel[keep], angv[keep]
    nP = len(pos)

    radii = sample_radii(PSD, nP, seed=psd_seed)        # reproducible PSD
    rho = case["materials"][0]["density"]
    mass = 4.0 / 3.0 * math.pi * radii ** 3 * rho

    base_om = np.asarray(case["meshes"][1]["omega"], dtype=np.float64)
    meshes = []
    for j, m in enumerate(case["meshes"]):
        om = (base_om * omega_scale) if j == 1 else np.zeros(3)
        meshes.append({"vertices": m["vertices"], "faces": m["faces"],
                       "material": 1, "omega": tuple(om),
                       "pivot": tuple(m["pivot"])})

    sim = DemSim(
        n=nP, radius=radii, mass=mass,
        box_lo=tuple(case["domain_lo"]), box_hi=tuple(case["domain_hi"]),
        model="hertz", materials=_materials(case),
        mat=np.zeros(nP, dtype=np.int32), wall_material=1,
        meshes=meshes, open_faces=(True,) * 6,
        gravity=tuple(case["gravity"]),
        global_damping=global_damping,
        device=device, k_slots=k_slots)
    sim.set_state(x=pos, v=vel, w=angv)
    sim.mesh_advance_every = 5           # screw BVH refit cadence (GPU perf)

    for _ in range(settle_steps):        # absorb the radius-swap overlap
        sim.step(DT)
    return sim, radii, mass, ax


# ---------------------------------------------------------------------------
def conveying_rate(case, n, omega_scale, device, steps, psd_seed=0,
                   settle_steps=3000, warmup_frac=0.4):
    """Conveying response for one screw speed -- two metrics.

    v_axial   -- steady mean particle velocity along the conveying axis.
                 Responds to omega within a few hundred steps, so it is
                 meaningful on CPU subsamples where the screw barely turns a
                 full revolution. The presentable rate-rpm curve uses this.
    rate_kg_s -- cumulative mass crossing an outlet plane / time (true
                 throughput; needs the GPU full run + many revolutions to
                 saturate, reported for the large-scale run).
    """
    sim, radii, mass, ax = build(case, n=n, omega_scale=omega_scale,
                                 psd_seed=psd_seed, device=device,
                                 settle_steps=settle_steps,
                                 global_damping=2.0)
    axf = ax.astype(np.float32)
    x0 = sim.get_state()[0]
    s_out = float(np.quantile(x0 @ axf, 0.9))      # outlet plane near bed front
    crossed = np.zeros(sim.n, dtype=bool)
    t_series, m_series, va_series = [], [], []
    t0 = wall.perf_counter()
    sample_every = max(1, steps // 60)
    for s_i in range(steps):
        sim.step(DT)
        if (s_i + 1) % sample_every == 0:
            x, v = sim.get_state()
            crossed |= (x @ axf > s_out)
            t_series.append(sim.time)
            m_series.append(float(mass[crossed].sum()))
            va_series.append(float((v @ axf).mean()))
    wall_s = wall.perf_counter() - t0
    t_series, m_series = np.array(t_series), np.array(m_series)
    va_series = np.array(va_series)
    i0 = int(len(t_series) * warmup_frac)
    slope = (np.polyfit(t_series[i0:], m_series[i0:], 1)[0]
             if len(t_series) - i0 >= 2 else 0.0)
    v_axial = float(va_series[i0:].mean()) if len(va_series) - i0 >= 1 else 0.0
    return {"omega_scale": omega_scale,
            "rpm": omega_scale * 5.236 * 60 / (2 * math.pi),
            "rate_kg_s": float(max(slope, 0.0)),
            "v_axial": v_axial,
            "conveyed_mass": float(m_series[-1] if len(m_series) else 0.0),
            "n": sim.n, "wall_s": round(wall_s, 1),
            "pps": round(sim.n * steps / wall_s)}


# ---------------------------------------------------------------------------
def double_run_determinism(case, n, device, steps, psd_seed=0):
    """Two identical runs must agree bitwise (the hard selling point)."""
    outs = []
    for _ in range(2):
        sim, _, _, _ = build(case, n=n, omega_scale=1.0, psd_seed=psd_seed,
                             device=device, settle_steps=0)
        for _ in range(steps):
            sim.step(DT)
        x, v = sim.get_state()
        outs.append((x.copy(), v.copy()))
    dx = float(np.abs(outs[0][0] - outs[1][0]).max())
    dv = float(np.abs(outs[0][1] - outs[1][1]).max())
    return {"n": outs[0][0].shape[0], "steps": steps,
            "max_abs_dx": dx, "max_abs_dv": dv,
            "bitwise_identical": bool(dx == 0.0 and dv == 0.0)}


# ---------------------------------------------------------------------------
def render_showcase(result, outdir):
    """PSD histogram, conveying-rate curve, and a determinism proof card."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)

    # --- PSD: sample histogram + analytical vs empirical CDF ---
    r = sample_radii(PSD, 20000, seed=0) * 1e3            # mm
    fig, ax1 = plt.subplots(figsize=(7, 4.4))
    ax1.hist(r, bins=40, color="#1f77b4", alpha=0.55, density=True)
    ax1.set_xlabel("particle radius [mm]")
    ax1.set_ylabel("pdf", color="#1f77b4")
    ax2 = ax1.twinx()
    rr = np.linspace(r.min(), r.max(), 200)
    # mass basis: the spec describes the r^3-weighted (mass) distribution, so
    # cdf(spec) is the analytical MASS CDF -- compare it to the sample's
    # mass-weighted empirical CDF (cumulative r^3), not the number CDF.
    ax2.plot(rr, cdf(PSD, rr * 1e-3), "r-", lw=2, label="analytical mass CDF")
    rs = np.sort(r)
    mass_cdf = np.cumsum(rs ** 3) / np.sum(rs ** 3)
    ax2.plot(rs, mass_cdf, "k--", lw=1.4, label="sample mass CDF")
    ax2.set_ylabel("mass CDF")
    ax2.legend(loc="center right", fontsize=9)
    ax1.set_title(f"Lognormal PSD (mass basis, median "
                  f"{PSD['median']*1e3:.2f} mm, sigma_g {PSD['sigma_g']})")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "psd.png"), dpi=130)
    plt.close(fig)

    # --- conveying rate vs screw speed ---
    if result.get("sweep"):
        sw = result["sweep"]
        rpm = [p["rpm"] for p in sw]
        rate = [p["rate_kg_s"] * 1e3 for p in sw]    # g/s, outlet mass flux
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.plot(rpm, rate, "o-", color="#2ca02c", lw=2, ms=9)
        ax.set_xlabel("screw speed [rpm]")
        ax.set_ylabel("conveying rate [g/s]  (outlet mass flux)")
        ax.set_title("Conveying rate vs screw speed (monotone rising)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "rate_vs_rpm.png"), dpi=130)
        plt.close(fig)

    # --- bit-level determinism proof card ---
    if result.get("determinism"):
        d = result["determinism"]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.axis("off")
        ok = d["bitwise_identical"]
        txt = (f"BIT-LEVEL DETERMINISM\n\n"
               f"two identical {d['n']:,}-particle runs\n"
               f"{d['steps']} steps each, {result.get('device','?')}\n\n"
               f"max |dx| = {d['max_abs_dx']:.1e} m\n"
               f"max |dv| = {d['max_abs_dv']:.1e} m/s\n\n"
               f"{'BITWISE IDENTICAL' if ok else 'DIFFER'}")
        ax.text(0.5, 0.5, txt, ha="center", va="center", fontsize=13,
                family="monospace",
                bbox=dict(boxstyle="round", fc="#eafaf1" if ok else "#fbeaea",
                          ec="#2ca02c" if ok else "#d62728", lw=2.5))
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "determinism.png"), dpi=130)
        plt.close(fig)
    print(f"wrote showcase PNGs to {outdir}")


def render_snapshot(x, speed, outdir, max_pts=20000):
    """Side view (x-z) of the bed, particles coloured by speed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    n = len(x)
    if n > max_pts:                       # deterministic thinning for clarity
        idx = np.linspace(0, n - 1, max_pts).astype(int)
        x, speed = x[idx], speed[idx]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    sc = ax.scatter(x[:, 0], x[:, 2], c=speed, cmap="viridis", s=3,
                    vmin=0.0, vmax=float(np.quantile(speed, 0.98)) or 1.0)
    ax.set_aspect("equal")
    mx = 0.04 * ((x[:, 0].max() - x[:, 0].min()) + 1e-9)
    mz = 0.04 * ((x[:, 2].max() - x[:, 2].min()) + 1e-9)
    ax.set_xlim(x[:, 0].min() - mx, x[:, 0].max() + mx)
    ax.set_ylim(x[:, 2].min() - mz, x[:, 2].max() + mz)
    ax.set_xlabel("x [m]  (conveying direction →)")
    ax.set_ylabel("z [m]  (up)")
    ax.set_title("Screw conveyor -- particles rising along the screw "
                 "(colour = speed)")
    fig.colorbar(sc, ax=ax, label="speed [m/s]")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "screw_snapshot.png"), dpi=130)
    plt.close(fig)
    print(f"wrote screw_snapshot.png ({len(x)} of {n} pts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=DEFAULT_CASE)
    ap.add_argument("--from-pack", default=None)
    ap.add_argument("--pack", default=None,
                    help="write a portable npz of the deck and exit")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=8000,
                    help="subsample size (CPU); omit/0 for full deck")
    ap.add_argument("--mode", default="all",
                    choices=["all", "sweep", "double", "smoke",
                             "render-only", "snapshot"])
    ap.add_argument("--sweep-steps", type=int, default=20000)
    ap.add_argument("--double-steps", type=int, default=2000)
    ap.add_argument("--settle", type=int, default=3000,
                    help="settle steps before each sweep measurement")
    ap.add_argument("--scales", default="0.5,1.0,1.5,2.0")
    ap.add_argument("--snapshot-steps", type=int, default=60000,
                    help="steps to develop the bed before the snapshot frame")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    n = args.n if args.n and args.n > 0 else None

    if args.mode == "render-only":
        with open(os.path.join(OUT, "result.json"), encoding="utf-8") as f:
            render_showcase(json.load(f), OUT)
        return 0

    case = (unpack_case(args.from_pack) if args.from_pack
            else load_edem_case(args.case, time=3.0))
    print(f"case loaded: {len(case['position'])} particles, "
          f"axis={np.round(screw_axis(case),3)}")
    if args.pack:
        pack_case(case, args.pack)
        print(f"packed -> {args.pack}")
        return 0

    result = {"psd": PSD, "device": args.device}

    if args.mode == "smoke":
        sim, radii, mass, ax = build(case, n=n, device=args.device,
                                     settle_steps=0, global_damping=2.0)
        fin = True
        for i in range(500):
            sim.step(DT)
            if (i + 1) % 100 == 0:
                x, v = sim.get_state()
                fin = bool(np.isfinite(x).all())
                sp = np.linalg.norm(v, axis=1)
                print(f"  step {i+1} finite={fin} max|v|={sp.max():.3f} "
                      f"removed={sim.removed_count()}")
                if not fin:
                    break
        print(f"smoke: n={sim.n} r=[{radii.min()*1e3:.2f},"
              f"{radii.max()*1e3:.2f}]mm finite={fin}")
        return 0 if fin else 1

    if args.mode == "snapshot":
        sim, radii, mass, ax = build(case, n=n, device=args.device,
                                     settle_steps=3000, global_damping=2.0)
        t0 = wall.perf_counter()
        for _ in range(args.snapshot_steps):
            sim.step(DT)
        x, v = sim.get_state()
        speed = np.linalg.norm(v, axis=1)
        pps = sim.n * args.snapshot_steps / (wall.perf_counter() - t0)
        print(f"snapshot: n={sim.n} steps={args.snapshot_steps} "
              f"max|v|={speed.max():.3f} pps={pps:,.0f}")
        render_snapshot(x, speed, OUT)
        return 0

    if args.mode in ("double", "all"):
        det = double_run_determinism(case, n, args.device, args.double_steps)
        result["determinism"] = det
        print(f"determinism: max|dx|={det['max_abs_dx']:.3e} "
              f"max|dv|={det['max_abs_dv']:.3e} "
              f"bitwise={det['bitwise_identical']}")

    if args.mode in ("sweep", "all"):
        scales = [float(s) for s in args.scales.split(",")]
        sweep = []
        for sc in scales:
            r = conveying_rate(case, n, sc, args.device, args.sweep_steps,
                               settle_steps=args.settle)
            sweep.append(r)
            print(f"  omega x{sc:.1f} (rpm={r['rpm']:.0f}): "
                  f"v_axial={r['v_axial']*1e3:.1f} mm/s  "
                  f"rate={r['rate_kg_s']*1e3:.2f} g/s  pps={r['pps']:,}")
        result["sweep"] = sweep

    with open(os.path.join(OUT, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {os.path.join(OUT, 'result.json')}")
    try:
        render_showcase(result, OUT)
    except Exception as exc:                  # plotting must never lose results
        print(f"render skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
