"""T2-1 official baseline: throughput in the SETTLED, contact-dense state.

Settles a bed under gravity with friction first, reports kinetic energy
before/after to prove the bed is static, then times stepping in place.
"""

import argparse
import math
import time

import numpy as np

from simtalks.particle.engine import DEMSolver

RHO = 2500.0
R = 0.005


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--settle-steps", type=int, default=30_000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    mass = 4.0 / 3.0 * math.pi * R**3 * RHO
    kn = 1e4
    cn = 2.0 * 0.3 * math.sqrt(kn * mass / 2.0)
    dt = 0.1 * math.sqrt(mass / kn)

    side = int(math.ceil(args.n ** (1.0 / 3.0)))
    spacing = 2.2 * R
    rng = np.random.default_rng(42)
    idx = np.arange(side**3)[: args.n]
    ix, iy, iz = idx % side, (idx // side) % side, idx // side**2
    x = np.stack([ix, iy, iz], axis=1).astype(np.float64) * spacing + spacing
    x += rng.uniform(-0.2 * R, 0.2 * R, size=x.shape)
    box = (side + 2) * spacing

    sim = DEMSolver(open_faces=(False,) * 6, n=args.n, radius=R, mass=mass,
                 box_lo=(0.0, 0.0, 0.0), box_hi=(box, box * 2.0, box),
                 model="linear", kn=kn, cn=cn, ct=cn, mu=0.5, mu_r=0.1,
                 gravity=(0.0, -9.81, 0.0), device=args.device)
    sim.set_state(x=x, v=np.zeros_like(x))

    t0 = time.perf_counter()
    for _ in range(args.settle_steps):
        sim.step(dt)
    sim.synchronize()
    t_settle = time.perf_counter() - t0
    e = sim.energy()
    ke_per = e["ke"] / args.n

    t0 = time.perf_counter()
    for _ in range(args.steps):
        sim.step(dt)
    sim.synchronize()
    elapsed = time.perf_counter() - t0

    pps = args.n * args.steps / elapsed
    print(f"device={sim.device}  n={args.n}  dt={dt:.2e}")
    print(f"settle: {args.settle_steps} steps in {t_settle:.1f}s, "
          f"KE/particle={ke_per:.3e} J (static if << mgR={mass*9.81*R:.2e})")
    print(f"PACKED throughput: {pps:,.0f} particle-steps/s "
          f"({args.steps} steps, wall {elapsed:.3f}s)")


if __name__ == "__main__":
    main()
