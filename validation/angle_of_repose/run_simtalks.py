"""SimTalks side of validation case 01 — angle of repose (lift cylinder).

STRICT same-config with the Rocky side: loads the SAME shared packed grid Rocky
imports (gen_packing.py -> packing.csv), settles it into a column, lifts the
cylinder (only) at 0.75 m/s for 0.4 s, settles, measures. Contact model matches
Rocky: Hertz normal + Tsuji damping, full Mindlin-Deresiewicz tangential
(model="hertz_md"). For an apples-to-apples repose ANGLE vs Rocky's Type-A rolling,
use --rolling rocky_a (absolute spin, lever=R); --rolling cdt is Ai et al.
relative-rolling (lever r/2) and gives a LOWER angle at the same mu_r. Run:

  dev  (this laptop, CPU):  python run_simtalks.py --radius 0.006
  full (GPU):               python run_simtalks.py --radius 0.001 --device cuda --packing <full.csv>

Outputs (SPEC §6, unified format):  <out>/particles_final.npz  +  <out>/meta.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))   # repo root, for `import simtalks`
for _p in (_REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _beta(e):
    ln = math.log(e)
    return -ln / math.sqrt(ln * ln + math.pi * math.pi)


def main():
    ap = argparse.ArgumentParser(description="Angle of repose — SimTalks")
    ap.add_argument("--radius", type=float, default=0.006, help="particle radius m (full=0.001)")
    ap.add_argument("--fill-height", type=float, default=0.30, help="target fill height in cylinder m")
    ap.add_argument("--phi", type=float, default=0.60, help="assumed packing fraction for N estimate")
    ap.add_argument("--device", default=None, help="cpu | cuda (default: warp auto)")
    ap.add_argument("--max-n", type=int, default=2_000_000, help="safety cap on particle count")
    ap.add_argument("--packing", default=os.path.join(HERE, "results", "rocky", "packing.csv"),
                    help="shared packed-grid CSV (the SAME file Rocky imports) for identical init")
    ap.add_argument("--mu-r", type=float, default=0.01, help="rolling resistance coeff (PP & PW)")
    ap.add_argument("--settle-only", action="store_true",
                    help="Phase B: settle the packed grid into a bed, NO lift; report bed metrics")
    ap.add_argument("--settle-cap", type=float, default=1.5,
                    help="max settle sim-time (s) before forcing stop (robust termination for large N)")
    ap.add_argument("--dt", type=float, default=None,
                    help="fixed timestep (default: auto stable_timestep); set to match Rocky, e.g. 2e-6")
    ap.add_argument("--settle-time", type=float, default=None,
                    help="run a FIXED sim-time (s), ignore mean<0.02 stop (fair same-duration cross-code compare)")
    ap.add_argument("--rolling", default="cdt",
                    choices=["cdt", "epsd", "rocky_a", "standard"],
                    help="cdt=Ai et al. relative-rolling (lever r/2); epsd~=Rocky/EDEM Type C; "
                         "rocky_a/standard=Rocky Type A == EDEM Standard (absolute spin, lever=R)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "simtalks"))
    args = ap.parse_args()

    from simtalks.particle import DEMSolver, stable_timestep
    from simtalks.particle.engine import INACTIVE
    from simtalks.io.meshio import load_stl
    from measure import repose_angle

    # --- geometry (shared STL) ---
    gdir = os.path.join(HERE, "geometry")
    plate_v, plate_f = load_stl(os.path.join(gdir, "geometry_plate.stl"))
    cyl_v, cyl_f = load_stl(os.path.join(gdir, "geometry_cylinder.stl"))
    R = float(np.sqrt((np.asarray(cyl_v)[:, :2] ** 2).sum(1).max()))   # cylinder inner radius
    H = float(np.asarray(cyl_v)[:, 2].max())

    # --- material / contact (SPEC §2) ---
    RHO_P, E_P, NU_P = 2678.0, 5.98e7, 0.3
    E_W, NU_W = 1.82e11, 0.3
    materials = [
        {"E": E_P, "nu": NU_P, "beta": _beta(0.10), "mu": 0.545, "mu_r": args.mu_r},  # 0 particle (PP)
        {"E": E_W, "nu": NU_W},                                                        # 1 wall
    ]
    pair_overrides = {(0, 1): {"be": _beta(0.20), "mus": 0.50, "mur": args.mu_r}}      # PW

    r = args.radius
    mass = 4.0 / 3.0 * math.pi * r ** 3 * RHO_P
    # identical init to Rocky: load the SAME packed grid Rocky imports (AddCustomInput),
    # set it as the initial state, settle, then lift  (strict same-config benchmark).
    pack = np.loadtxt(args.packing, delimiter=",", skiprows=1)
    pos0 = np.ascontiguousarray(pack[:, :3], dtype=np.float64)
    N = len(pos0)
    if N > args.max_n:
        raise SystemExit(f"N={N} exceeds --max-n={args.max_n}")
    G = E_P / (2.0 * (1.0 + NU_P))
    dt = args.dt if args.dt is not None else stable_timestep("hertz", radius=r, density=RHO_P, shear_modulus=G)
    print(f"[setup] R={R:.4f} H={H:.3f}  r={r*1e3:.1f}mm  N={N} (shared packing)  "
          f"dt={dt:.2e}s  device={args.device}")

    box_lo = (-0.41, -0.41, -0.05)
    box_hi = (0.41, 0.41, 0.85)
    sim = DEMSolver(
        n=N, radius=r, mass=mass, box_lo=box_lo, box_hi=box_hi,
        model="hertz_md", rolling_model=args.rolling,    # full Mindlin-Deresiewicz == Rocky
        materials=materials, mat=np.zeros(N, np.int32),
        wall_material=1, pair_overrides=pair_overrides,
        meshes=[{"vertices": plate_v, "faces": plate_f, "material": 1},   # mesh 0 = plate
                {"vertices": cyl_v, "faces": cyl_f, "material": 1}],       # mesh 1 = cylinder
        gravity=(0.0, 0.0, -9.81), open_faces=(False,) * 6, device=args.device,
    )
    CYL = 1   # mesh index of the cylinder (the one we lift)
    sim.set_state(pos0, np.zeros((N, 3), np.float64))

    def speed_stats():
        """mean & max particle speed from one GPU->host copy. MEAN is robust to the
        few jittering outliers that keep MAX above threshold in a large settled bed."""
        _, v = sim.get_state()
        act = (sim.flags.numpy() & INACTIVE) == 0
        if not act.any():
            return 0.0, 0.0
        sp = np.linalg.norm(v[act], axis=1)
        return float(sp.mean()), float(sp.max())

    t0 = time.time()
    nstep = 0
    settle_v = 0.02

    def run_settle(label, t_ref):
        """Step until mean speed < settle_v OR sim.time-t_ref >= --settle-cap (guaranteed
        termination). Live progress every 2000 steps. Returns the step count delta."""
        nonlocal nstep
        while True:
            sim.step(dt); nstep += 1
            if nstep % 2000 == 0:
                mean_v, max_v = speed_stats()
                print(f"  [{label}] step {nstep} t={sim.time:.3f}s mean_v={mean_v:.4f} "
                      f"max_v={max_v:.3f} wall={time.time()-t0:.0f}s", flush=True)
                if args.settle_time is not None:
                    if (sim.time - t_ref) >= args.settle_time:
                        return
                elif mean_v < settle_v or (sim.time - t_ref) >= args.settle_cap:
                    return

    # --- phase 1: settle the packed grid into a bed ---
    print("[phase1] settle packed grid", flush=True)
    run_settle("settle", sim.time)

    if not args.settle_only:
        # --- phase 2: lift cylinder +Z 0.75 m/s for 0.4 s ---
        print("[phase2] lift cylinder", flush=True)
        sim.set_mesh_motion(velocity=(0.0, 0.0, 0.75), index=CYL)
        t_lift = sim.time
        while sim.time - t_lift < 0.4:
            sim.step(dt); nstep += 1
            if nstep % 2000 == 0:
                mean_v, max_v = speed_stats()
                print(f"  [lift] step {nstep} t={sim.time:.3f}s mean_v={mean_v:.4f} "
                      f"max_v={max_v:.3f} wall={time.time()-t0:.0f}s", flush=True)
        # --- phase 3: stop + final settle ---
        print("[phase3] stop + final settle", flush=True)
        sim.set_mesh_motion(velocity=(0.0, 0.0, 0.0), index=CYL)
        run_settle("settle3", sim.time)
    wall = time.time() - t0
    mean_v, max_v = speed_stats()
    print(f"  final t={sim.time:.3f}s total_steps={nstep} mean_v={mean_v:.4f} max_v={max_v:.3f} "
          f"wall={wall:.1f}s", flush=True)

    # --- save (unified format) + measure ---
    x, _ = sim.get_state()
    act = (sim.flags.numpy() & INACTIVE) == 0
    xyz = np.asarray(x)[act]
    n_active = int(act.sum())
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "particles_final.npz"), xyz=xyz)
    p_steps = n_active * nstep / max(wall, 1e-9)
    meta = {"code": "simtalks", "n_particles": n_active, "n_steps": nstep,
            "dt": dt, "sim_time": float(sim.time), "wall_clock_s": wall,
            "device": str(sim.device), "precision": "fp32", "p_steps_per_s": p_steps,
            "particle_radius": r, "particle_diameter": 2 * r,
            "model": "hertz_md", "rolling": args.rolling, "init": "shared_packing",
            "mode": "settle" if args.settle_only else "repose"}

    if args.settle_only:
        # settled bed in the cylinder (R = inner radius from geometry)
        z = xyz[:, 2]
        H_bed = float(np.percentile(z, 99)) + r       # bed top (99th pct + radius)
        V_solid = n_active * (4.0 / 3.0 * math.pi * r ** 3)
        phi = float(V_solid / (math.pi * R * R * max(H_bed, 1e-9)))
        meta.update({"H_bed": H_bed, "packing_fraction": phi})
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[settle] H_bed={H_bed*1e3:.1f}mm  phi={phi:.3f}  N={n_active}  "
              f"{nstep} steps in {wall:.1f}s = {p_steps:.2e} p-steps/s")
    else:
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        res = repose_angle(xyz, 2 * r)
        print(f"[result] repose angle = {res['angle_deg']:.2f} deg  "
              f"(R^2={res['r2']:.3f}, H={res['H']*1e3:.0f}mm, N_active={n_active}, "
              f"{nstep} steps in {wall:.1f}s = {p_steps:.2e} p-steps/s)")


if __name__ == "__main__":
    main()
