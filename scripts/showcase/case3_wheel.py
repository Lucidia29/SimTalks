"""Showcase case 3 — MBD+DEM terramechanics: grouser wheel on sand.

Single driven grouser wheel (MBD body: revolute + angle driver, M0.3
bidirectional ParticleMbdCoupling) on a packed granular bed. Three phases:

  statics  sinkage vs load, no spin     -> Bekker pressure-sinkage power law
  sweep    fixed-slip drawbar sweep     -> drawbar pull / torque vs slip
           (Wong/Bekker soil-bin protocol: carriage = velocity source)
  visual   free-rolling wheel, light carriage, starts at rest -> the wheel
           accelerates by granular thrust alone (panels + gif, color =
           per-particle wheel contact force from the upstream staging)

Usage:
  python scripts/showcase/case3_wheel.py all            # full showcase scale
  python scripts/showcase/case3_wheel.py sweep --quick  # small/fast variant

Figures land in docs/figs/case3/ (tracked); bed cache + raw series in out/.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _HERE)

import numpy as np
import warp as wp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

import wheel_rig as WR

OUT = os.path.join(_HERE, "..", "..", "out", "showcase_case3")
FIGS = os.path.join(_HERE, "..", "..", "docs", "figs", "case3")


def device():
    """cuda when available (sim + mbd share it), cpu fallback — the C-stream
    GPU-gate lesson: never hardwire the device in showcase/test code."""
    return "cuda" if wp.is_cuda_available() else "cpu"


# ---------------------------------------------------------------- configs --
# sized to local CPU throughput (warp CPU ~0.4M particle-steps/s): ~3.3k
# grains keeps the whole statics+sweep+visual campaign inside ~2 h
FULL = dict(
    box_lo=(0.0, 0.0, -0.0275), box_hi=(0.34, 0.16, 0.0275), bed_top=0.042,
    r_p=0.0032, dt=1.3e-5,
    wheel=dict(wheel_radius=0.042, wheel_width=0.034, n_grousers=12,
               grouser_h=0.0075, wheel_mass=0.4, slider_mass=1.2),
    wheel_x0=0.085, v_x=0.09,
    slips=(0.12, 0.27, 0.42, 0.57, 0.72), t_run=1.4, t_skip=0.6,
    static_sliders=(0.4, 1.2, 2.8, 6.0), t_static=0.5, t_static_skip=0.35,
    visual_omega=-3.5, t_visual=1.5,
)
QUICK = dict(
    box_lo=(0.0, 0.0, -0.03), box_hi=(0.26, 0.14, 0.03), bed_top=0.035,
    r_p=0.0035, dt=1.4e-5,
    wheel=dict(wheel_radius=0.040, wheel_width=0.030, n_grousers=10,
               grouser_h=0.008, wheel_mass=0.3, slider_mass=0.9),
    wheel_x0=0.07, v_x=0.08,
    slips=(0.15, 0.40, 0.65), t_run=1.0, t_skip=0.45,
    static_sliders=(0.3, 0.9, 2.4), t_static=0.5, t_static_skip=0.35,
    visual_omega=-4.0, t_visual=1.0,
)
# GPU deliverable scale (RTX 4090D, ~11k grains): R/r ~ 17 (vs the coarse
# R/r~13 of the CPU FULL run) over a 6-point slip sweep. Balanced so the whole
# campaign finishes in ~40 min — the grouser-mesh BVH query, not the particle
# count, dominates per-step cost once the wheel + coupling are live (pure-bed
# settle runs ~10x faster), so this trades a little resolution for turnaround
# rather than chasing 35k grains at ~4 h. cuda auto-detected at runtime.
FULL_GPU = dict(
    box_lo=(0.0, 0.0, -0.04), box_hi=(0.46, 0.18, 0.04), bed_top=0.060,
    r_p=0.003, dt=1.0e-5,
    wheel=dict(wheel_radius=0.050, wheel_width=0.050, n_grousers=12,
               grouser_h=0.008, wheel_mass=0.5, slider_mass=1.5),
    wheel_x0=0.11, v_x=0.10,
    slips=(0.10, 0.20, 0.35, 0.50, 0.65, 0.75), t_run=1.2, t_skip=0.5,
    static_sliders=(0.5, 1.5, 4.0, 9.0), t_static=0.5, t_static_skip=0.35,
    visual_omega=-4.0, t_visual=1.6,
)


def get_bed(cfg, dev, verbose=True):
    """Returns (positions, radius) — the packer's actual jammed radius, which
    in a finite bin lands slightly below cfg['r_p'] (must be used as-is)."""
    return WR.make_bed(cfg["box_lo"], cfg["box_hi"], cfg["bed_top"],
                       cfg["r_p"], device=dev, dt=cfg["dt"],
                       cache_dir=OUT, verbose=verbose)


def steady(rec, key, cfg, t_skip):
    return float(np.mean(rec[key][rec["t"] > t_skip]))


# ----------------------------------------------------------------- phases --
def phase_statics(cfg, dev):
    """Sinkage vs vertical load, wheel at rest (Bekker pressure-sinkage)."""
    bed, r_p = get_bed(cfg, dev)
    bed_top = WR.bed_surface_y(bed, r_p,
                               (cfg["wheel_x0"] - 0.05, cfg["wheel_x0"] + 0.05),
                               cfg["wheel"]["wheel_width"] / 2)
    rows = []
    for ms in cfg["static_sliders"]:
        wparams = dict(cfg["wheel"], slider_mass=ms)
        rig = WR.build_rig(bed, r_p, box_lo=cfg["box_lo"],
                           box_hi=cfg["box_hi"], bed_top=bed_top,
                           wheel_x0=cfg["wheel_x0"], device=dev, **wparams)
        n_steps = int(cfg["t_static"] / cfg["dt"])
        rec, _ = WR.run_rig(rig, cfg["dt"], n_steps)
        w_load = (ms + cfg["wheel"]["wheel_mass"]) * WR.GRAV
        z = float(np.mean(WR.lug_sinkage(
            rig, rec["y_w"][rec["t"] > cfg["t_static_skip"]])))
        fy = steady(rec, "fy", cfg, cfg["t_static_skip"])
        rows.append(dict(W=w_load, z=z, fy=fy))
        print(f"  W={w_load:6.1f} N  sinkage={z * 1e3:6.2f} mm  "
              f"<f_ext_y>={fy:6.1f} N (soil carries {fy / w_load:5.1%})")
    _save_json("statics.json", rows)
    return rows


def phase_sweep(cfg, dev):
    """Fixed-slip drawbar sweep: heavy carriage at v_x, omega sets slip."""
    bed, r_p = get_bed(cfg, dev)
    bed_top = WR.bed_surface_y(bed, r_p,
                               (cfg["wheel_x0"] - 0.05, cfg["wheel_x0"] + 0.05),
                               cfg["wheel"]["wheel_width"] / 2)
    r_lug = cfg["wheel"]["wheel_radius"] + cfg["wheel"]["grouser_h"]
    w_load = (cfg["wheel"]["slider_mass"]
              + cfg["wheel"]["wheel_mass"]) * WR.GRAV
    rows = []
    for i_cmd in cfg["slips"]:
        omega = -cfg["v_x"] / (r_lug * (1.0 - i_cmd))
        rig = WR.build_rig(bed, r_p, box_lo=cfg["box_lo"],
                           box_hi=cfg["box_hi"], bed_top=bed_top,
                           wheel_x0=cfg["wheel_x0"], v_x=cfg["v_x"],
                           omega=omega, device=dev, **cfg["wheel"])
        n_steps = int(cfg["t_run"] / cfg["dt"])
        rec, _ = WR.run_rig(rig, cfg["dt"], n_steps)
        m = rec["t"] > cfg["t_skip"]
        i_act = 1.0 - np.mean(rec["vx_w"][m]) / (r_lug * abs(omega))
        dp = float(np.mean(rec["fx"][m]))
        fy = float(np.mean(rec["fy"][m]))
        tau = float(np.mean(np.abs(rec["tau"][m])))
        z = float(np.mean(WR.lug_sinkage(rig, rec["y_w"][m])))
        rows.append(dict(slip=i_cmd, slip_actual=float(i_act), omega=omega,
                         DP=dp, fy=fy, tau=tau, z=z, W=w_load))
        print(f"  i={i_cmd:.2f} (act {i_act:.3f})  DP={dp:7.2f} N  "
              f"DP/W={dp / w_load:6.3f}  T={tau:6.3f} N.m  "
              f"T/R={tau / r_lug:6.2f} N  z={z * 1e3:5.1f} mm  "
              f"<fy>={fy:6.1f}/{w_load:.1f} N")
    _save_json("sweep.json", rows)
    return rows


def phase_visual(cfg, dev):
    """Free-rolling demo: light carriage, rig starts at rest — forward motion
    comes only from the fed-back granular thrust."""
    bed, r_p = get_bed(cfg, dev)
    bed_top = WR.bed_surface_y(bed, r_p,
                               (cfg["wheel_x0"] - 0.05, cfg["wheel_x0"] + 0.05),
                               cfg["wheel"]["wheel_width"] / 2)
    rig = WR.build_rig(bed, r_p, box_lo=cfg["box_lo"],
                       box_hi=cfg["box_hi"], bed_top=bed_top,
                       wheel_x0=cfg["wheel_x0"], v_x=0.0,
                       omega=cfg["visual_omega"], carriage_mass=0.3,
                       device=dev, **cfg["wheel"])
    n_steps = int(cfg["t_visual"] / cfg["dt"])
    frame_every = max(1, n_steps // 110)
    rec, frames = WR.run_rig(rig, cfg["dt"], n_steps,
                             frame_every=frame_every)
    np.savez_compressed(os.path.join(OUT, "visual_series.npz"), **rec)
    print(f"  travelled {rec['x_w'][-1] - cfg['wheel_x0']:.3f} m from rest, "
          f"final v={rec['vx_w'][-1]:.3f} m/s "
          f"(omega*R={abs(cfg['visual_omega']) * rig['r_lug']:.3f})")
    render_visual(cfg, rig, rec, frames)
    return rec


# ----------------------------------------------------------------- plots --
def _wheel_outline(cfg, theta, center):
    v, _ = WR.grouser_wheel_mesh(cfg["wheel"]["wheel_radius"],
                                 cfg["wheel"]["wheel_width"],
                                 cfg["wheel"]["n_grousers"],
                                 cfg["wheel"]["grouser_h"])
    p = (len(v) - 2) // 2
    prof = v[:p, :2]
    c, s = np.cos(theta), np.sin(theta)
    rot = prof @ np.array([[c, s], [-s, c]])
    return rot + np.asarray(center)[:2]


def render_visual(cfg, rig, rec, frames):
    os.makedirs(FIGS, exist_ok=True)
    lo, hi = cfg["box_lo"], cfg["box_hi"]
    # color scale from grains ACTUALLY in contact (the bed is mostly force-free;
    # scaling over all grains would crush the contact band to one dark bin)
    hot_all = np.concatenate([f["cf"][f["cf"] > 1e-9] for f in
                              frames[len(frames) // 4:] if (f["cf"] > 1e-9).any()])
    cf_max = float(np.percentile(hot_all, 95)) if hot_all.size else 1.0

    def draw(ax, f):
        ax.set_aspect("equal")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], cfg["bed_top"] + 3.2 * rig["r_lug"])
        track = np.abs(f["x"][:, 2]) < cfg["wheel"]["wheel_width"] / 2 + \
            2 * cfg["r_p"]
        xt, cft = f["x"][track], f["cf"][track]
        hot = cft > 1e-9
        # quiescent bed as a light-grey backdrop; grains pressing on the wheel
        # drawn larger and colored on top so the contact band under/behind the
        # lugs (the thrust-generating zone) is what the eye reads
        ax.scatter(xt[~hot, 0], xt[~hot, 1], s=5, c="0.80", edgecolors="none")
        sc = ax.scatter(xt[hot, 0], xt[hot, 1], s=24, c=cft[hot], cmap="inferno",
                        vmin=0.0, vmax=cf_max, edgecolors="none", zorder=3)
        outline = _wheel_outline(cfg, f["theta"], f["wx"])
        ax.add_patch(Polygon(outline, fill=False, ec="tab:blue", lw=1.6,
                             zorder=4))
        ax.plot([f["wx"][0]], [f["wx"][1]], "+", color="tab:blue", ms=8,
                zorder=5)
        return sc

    pick = [int(round(p * (len(frames) - 1))) for p in (0.02, 0.35, 0.65, 0.98)]
    fig, axes = plt.subplots(len(pick), 1, figsize=(9, 2.1 * len(pick)))
    fig.suptitle("Free-rolling grouser wheel: granular thrust only "
                 "(color = particle–wheel contact force)", fontsize=11)
    sc = None
    for ax, idx in zip(axes, pick):
        f = frames[idx]
        sc = draw(ax, f)
        ax.set_title(f"t = {f['t']:.2f} s,  x = {f['wx'][0]:.3f} m", fontsize=9)
    cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("|contact force| [N]", fontsize=9)
    plt.subplots_adjust(left=0.06, right=0.90, hspace=0.45, top=0.90)
    fig.savefig(os.path.join(FIGS, "case3_wheel_panels.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.2))

    def update(i):
        ax.clear()                  # outline/marker artists don't accumulate
        f = frames[i]
        draw(ax, f)
        ax.set_title(f"t = {f['t']:.2f} s   v = "
                     f"{np.interp(f['t'], rec['t'], rec['vx_w']):.3f} m/s",
                     fontsize=10)
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=60)
    anim.save(os.path.join(OUT, "case3_wheel.gif"),
              writer=PillowWriter(fps=18))
    plt.close(fig)
    print(f"  wrote {FIGS}/case3_wheel_panels.png and {OUT}/case3_wheel.gif")


def plot_sweep(rows, statics_rows=None):
    os.makedirs(FIGS, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["slip"])
    i = np.array([r["slip_actual"] for r in rows])
    dp = np.array([r["DP"] for r in rows])
    tau = np.array([r["tau"] for r in rows])
    z = np.array([r["z"] for r in rows])
    w = rows[0]["W"]
    ncol = 3 if statics_rows else 2
    fig, axes = plt.subplots(1, ncol + 1, figsize=(4.0 * (ncol + 1), 3.4))
    ax = axes[0]
    ax.plot(i, dp / w, "o-", color="tab:red")
    ax.axhline(0.0, color="gray", lw=0.7)
    ax.set_xlabel("slip i")
    ax.set_ylabel("drawbar pull / load  DP/W")
    ax.set_title("traction–slip (fed-back $f_{ext,x}$)")
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(i, tau, "s-", color="tab:purple")
    ax.set_xlabel("slip i")
    ax.set_ylabel("driving torque T [N·m]")
    ax.set_title("motor torque (driver multiplier)")
    ax.grid(alpha=0.3)
    ax = axes[2]
    ax.plot(i, z * 1e3, "d-", color="tab:brown")
    ax.set_xlabel("slip i")
    ax.set_ylabel("sinkage [mm]")
    ax.set_title("dynamic sinkage (slip-sinkage)")
    ax.grid(alpha=0.3)
    if statics_rows:
        ax = axes[3]
        ws = np.array([r["W"] for r in statics_rows])
        zs = np.array([max(r["z"], 1e-6) for r in statics_rows])
        ax.loglog(ws, zs * 1e3, "o", color="tab:green", label="DEM")
        b, a = np.polyfit(np.log(ws), np.log(zs), 1)
        wf = np.linspace(ws.min(), ws.max(), 50)
        ax.loglog(wf, np.exp(a) * wf ** b * 1e3, "--", color="gray",
                  label=f"fit  z ∝ W^{b:.2f}")
        ax.set_xlabel("load W [N]")
        ax.set_ylabel("static sinkage [mm]")
        ax.set_title("pressure–sinkage (Bekker power law)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGS, "case3_wheel_curves.png"), dpi=130)
    plt.close(fig)
    print(f"  wrote {FIGS}/case3_wheel_curves.png")


def _save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1)


def _load_json(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["bed", "statics", "sweep", "visual",
                                      "plots", "all"])
    ap.add_argument("--quick", action="store_true",
                    help="small/fast config (dev smoke, not the deliverable)")
    ap.add_argument("--gpu", action="store_true",
                    help="GPU deliverable scale (~40k grains, R/r~21, 8 slips)")
    args = ap.parse_args()
    cfg = QUICK if args.quick else (FULL_GPU if args.gpu else FULL)
    dev = device()
    os.makedirs(OUT, exist_ok=True)
    print(f"case3 wheel [{args.phase}] device={dev} "
          f"{'QUICK' if args.quick else 'FULL'}")
    statics = sweep = None
    if args.phase in ("bed",):
        get_bed(cfg, dev)
    if args.phase in ("statics", "all"):
        print("— statics: sinkage vs load")
        statics = phase_statics(cfg, dev)
    if args.phase in ("sweep", "all"):
        print("— sweep: drawbar pull vs slip")
        sweep = phase_sweep(cfg, dev)
    if args.phase in ("visual", "all"):
        print("— visual: free-rolling wheel")
        phase_visual(cfg, dev)
    if args.phase in ("plots", "sweep", "statics", "all"):
        sweep = sweep or _load_json("sweep.json")
        statics = statics or _load_json("statics.json")
        if sweep:
            plot_sweep(sweep, statics)


if __name__ == "__main__":
    main()
