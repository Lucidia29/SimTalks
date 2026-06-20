"""Isolated DEM throughput micro-benchmark (no inject/measure overhead, no
concurrent load) to find why SimTalks CPU p-steps/s lagged Rocky.

Settles a grid of spheres in a box, then times PURE sim.step (and separately the
per-500-step numpy state-copy that the repose run did) to isolate:
  - raw solver throughput (p-steps/s)
  - Python-loop / state-copy overhead
Run: python bench_dem.py [--n 6000] [--steps 2000] [--device cpu]
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (_REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mesh", action="store_true", help="add plate+cylinder STL (match Rocky case)")
    args = ap.parse_args()

    from simtalks.particle import DEMSolver, stable_timestep
    from simtalks.particle.engine import INACTIVE

    r = 0.006
    RHO_P, E_P, NU_P = 2678.0, 5.98e7, 0.3
    mass = 4.0 / 3.0 * math.pi * r ** 3 * RHO_P
    G = E_P / (2.0 * (1.0 + NU_P))
    dt = stable_timestep("hertz", radius=r, density=RHO_P, shear_modulus=G)

    # grid of N spheres in a box, dropped to settle into contact
    s = 2.1 * r
    side = int(round(args.n ** (1 / 3)))
    xs = (np.arange(side) - side / 2) * s
    pts = np.array([(x, y, z) for z in xs for x in xs for y in xs])[: args.n]
    pts[:, 2] += 0.5  # lift, let it fall
    n = len(pts)

    box_lo = (xs.min() - 0.05, xs.min() - 0.05, -0.02)
    box_hi = (xs.max() + 0.05, xs.max() + 0.05, 1.0)
    materials = [{"E": E_P, "nu": NU_P, "beta": 0.2, "mu": 0.5, "mu_r": 0.01},
                 {"E": 1.82e11, "nu": 0.3}]
    kw = {}
    if args.mesh:
        from simtalks.io.meshio import load_stl
        gdir = os.path.join(HERE, "geometry")
        pv, pf = load_stl(os.path.join(gdir, "geometry_plate.stl"))
        cv, cf = load_stl(os.path.join(gdir, "geometry_cylinder.stl"))
        kw = dict(meshes=[{"vertices": pv, "faces": pf, "material": 1},
                          {"vertices": cv, "faces": cf, "material": 1}],
                  wall_material=1)
    sim = DEMSolver(n=n, radius=r, mass=mass, box_lo=box_lo, box_hi=box_hi,
                    model="hertz", rolling_model="cdt", materials=materials,
                    mat=np.zeros(n, np.int32), gravity=(0, 0, -9.81),
                    device=args.device, **kw)
    sim.set_state(pts, np.zeros((n, 3), np.float64))
    print(f"[bench] n={n} dt={dt:.2e} device={sim.device}")

    # settle so particles are in contact (representative contact load)
    for _ in range(3000):
        sim.step(dt)
    print(f"[bench] settled t={sim.time:.3f}")

    # A) pure step throughput
    t0 = time.time()
    for _ in range(args.steps):
        sim.step(dt)
    ta = time.time() - t0

    # B) step + numpy state copy every 500 steps (what the repose loop did)
    t0 = time.time()
    for i in range(args.steps):
        sim.step(dt)
        if i % 500 == 0:
            x, v = sim.get_state()
            act = (sim.flags.numpy() & INACTIVE) == 0
            _ = float(np.linalg.norm(v[act], axis=1).max()) if act.any() else 0.0
    tb = time.time() - t0

    print(f"[A pure step ] {args.steps} steps in {ta:.2f}s = {n*args.steps/ta:.3e} p-steps/s "
          f"({1e6*ta/args.steps:.1f} us/step)")
    print(f"[B +copy/500 ] {args.steps} steps in {tb:.2f}s = {n*args.steps/tb:.3e} p-steps/s "
          f"(overhead {100*(tb-ta)/ta:.1f}%)")


if __name__ == "__main__":
    main()
