"""SimTalks side of validation case 01 — angle of repose (lift cylinder).

Reproduces the FULL process per SPEC.md: inject particles into the cylinder ->
settle -> lift the cylinder (only) at 0.75 m/s for 0.4 s -> final settle ->
measure repose angle. Parametrised by particle radius so the SAME script runs:

  dev  (this laptop, CPU):  python run_simtalks.py --radius 0.006   (~few k particles)
  full (GPU):               python run_simtalks.py --radius 0.001 --device cuda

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
    ap.add_argument("--out", default=os.path.join(HERE, "results", "simtalks"))
    args = ap.parse_args()

    from simtalks.particle import DEMSolver, stable_timestep
    from simtalks.particle.engine import INACTIVE
    from simtalks.particle.generate import DiskInjector, park_inactive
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
        {"E": E_P, "nu": NU_P, "beta": _beta(0.10), "mu": 0.545, "mu_r": 0.01},  # 0 particle (PP)
        {"E": E_W, "nu": NU_W},                                                   # 1 wall
    ]
    pair_overrides = {(0, 1): {"be": _beta(0.20), "mus": 0.50, "mur": 0.01}}      # PW

    r = args.radius
    mass = 4.0 / 3.0 * math.pi * r ** 3 * RHO_P
    N = int(args.phi * (math.pi * R * R * args.fill_height) / (4.0 / 3.0 * math.pi * r ** 3))
    if N > args.max_n:
        raise SystemExit(f"N={N} exceeds --max-n={args.max_n} (shrink fill or raise cap)")
    G = E_P / (2.0 * (1.0 + NU_P))
    dt = stable_timestep("hertz", radius=r, density=RHO_P, shear_modulus=G)
    print(f"[setup] R={R:.4f} H={H:.3f}  r={r*1e3:.1f}mm  N={N}  dt={dt:.2e}s  device={args.device}")

    box_lo = (-0.41, -0.41, -0.05)
    box_hi = (0.41, 0.41, 0.85)
    sim = DEMSolver(
        n=N, radius=r, mass=mass, box_lo=box_lo, box_hi=box_hi,
        model="hertz", rolling_model="cdt",
        materials=materials, mat=np.zeros(N, np.int32),
        wall_material=1, pair_overrides=pair_overrides,
        meshes=[{"vertices": plate_v, "faces": plate_f, "material": 1},   # mesh 0 = plate
                {"vertices": cyl_v, "faces": cyl_f, "material": 1}],       # mesh 1 = cylinder
        gravity=(0.0, 0.0, -9.81), open_faces=(False,) * 6, device=args.device,
    )
    CYL = 1   # mesh index of the cylinder (the one we lift)

    # park all, then pour from a disk just below the cylinder top
    park_inactive(sim, range(N))
    inj = DiskInjector(sim, center=(0.0, 0.0, H - 3 * r), radius=R - 3 * r,
                       direction=(0.0, 0.0, -1.0), speed=0.6, rate=N / 0.4,
                       particle_radius=r, seed=0)
    inj.pool = list(range(N))

    def max_speed():
        _, v = sim.get_state()
        act = (sim.flags.numpy() & INACTIVE) == 0
        return float(np.linalg.norm(v[act], axis=1).max()) if act.any() else 0.0

    t0 = time.time()
    nstep = 0

    # --- phase 1: inject + settle ---
    print("[phase1] inject + settle")
    settle_v = 0.02
    for _ in range(2_000_000):
        sim.step(dt); inj.update(sim.time, dt); nstep += 1
        if len(inj.pool) == 0 and nstep % 500 == 0 and max_speed() < settle_v:
            break
    print(f"  injected={inj.injected} t={sim.time:.3f}s steps={nstep} vmax={max_speed():.3f}")

    # --- phase 2: lift cylinder +Z 0.75 m/s for 0.4 s ---
    print("[phase2] lift cylinder")
    sim.set_mesh_motion(velocity=(0.0, 0.0, 0.75), index=CYL)
    t_lift = sim.time
    while sim.time - t_lift < 0.4:
        sim.step(dt); nstep += 1

    # --- phase 3: stop + final settle ---
    print("[phase3] stop + final settle")
    sim.set_mesh_motion(velocity=(0.0, 0.0, 0.0), index=CYL)
    for _ in range(2_000_000):
        sim.step(dt); nstep += 1
        if nstep % 500 == 0 and max_speed() < settle_v:
            break
    wall = time.time() - t0
    print(f"  final t={sim.time:.3f}s total_steps={nstep} vmax={max_speed():.3f} wall={wall:.1f}s")

    # --- save (unified format) + measure ---
    x, _ = sim.get_state()
    act = (sim.flags.numpy() & INACTIVE) == 0
    xyz = np.asarray(x)[act]
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "particles_final.npz"), xyz=xyz)
    meta = {"code": "simtalks", "n_particles": int(act.sum()), "n_steps": nstep,
            "dt": dt, "sim_time": float(sim.time), "wall_clock_s": wall,
            "device": str(sim.device), "precision": "fp32",
            "particle_radius": r, "particle_diameter": 2 * r}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    res = repose_angle(xyz, 2 * r)
    print(f"[result] repose angle = {res['angle_deg']:.2f} deg  "
          f"(R^2={res['r2']:.3f}, H={res['H']*1e3:.0f}mm, N_active={meta['n_particles']}, "
          f"{nstep} steps in {wall:.1f}s = {meta['n_particles']*nstep/max(wall,1e-9):.2e} p-steps/s)")


if __name__ == "__main__":
    main()
