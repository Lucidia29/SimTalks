"""Gravity packing throughput benchmark (T2-1 reduced).

Spheres initialized on a jittered grid settle into a box under gravity.
Reports particle-steps per second. Run with --device cuda on a CUDA machine;
falls back to CPU otherwise (single-thread reference number only).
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
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dump-every", type=int, default=0,
                    help="write out/frame_XXXX.vtp every N steps (0 = off)")
    args = ap.parse_args()

    mass = 4.0 / 3.0 * math.pi * R**3 * RHO
    kn = 1e4
    zeta = 0.3
    cn = 2.0 * zeta * math.sqrt(kn * mass / 2.0)
    # Rayleigh-style step from linear stiffness
    dt = 0.1 * math.sqrt(mass / kn)

    # jittered grid above the floor, spacing 2.2R
    side = int(math.ceil(args.n ** (1.0 / 3.0)))
    spacing = 2.2 * R
    rng = np.random.default_rng(42)
    idx = np.arange(side**3)[: args.n]
    ix, iy, iz = idx % side, (idx // side) % side, idx // side**2
    x = np.stack([ix, iy, iz], axis=1).astype(np.float64) * spacing
    x += spacing  # offset from walls
    x += rng.uniform(-0.2 * R, 0.2 * R, size=x.shape)
    box_hi = (side + 2) * spacing

    sim = DEMSolver(open_faces=(False,) * 6, 
        n=args.n, radius=R, mass=mass,
        box_lo=(0.0, 0.0, 0.0), box_hi=(box_hi, box_hi * 2.0, box_hi),
        model="linear", kn=kn, cn=cn, mu=0.5, ct=cn,
        gravity=(0.0, -9.81, 0.0),
        device=args.device,
    )
    sim.set_state(x=x, v=np.zeros_like(x))

    # warmup (JIT compile + first grid build)
    for _ in range(5):
        sim.step(dt)
    sim.synchronize()

    if args.dump_every:
        import os
        from simtalks.io.viz import dump_frame
        os.makedirs("out", exist_ok=True)

    t0 = time.perf_counter()
    for s in range(args.steps):
        sim.step(dt)
        if args.dump_every and (s + 1) % args.dump_every == 0:
            xs, vs = sim.get_state()
            dump_frame(f"out/frame_{(s + 1) // args.dump_every:04d}.vtp",
                       xs, R, vs)
    sim.synchronize()
    elapsed = time.perf_counter() - t0

    pps = args.n * args.steps / elapsed
    print(f"device={sim.device}  n={args.n}  steps={args.steps}  dt={dt:.2e}")
    print(f"wall={elapsed:.3f} s   throughput={pps:,.0f} particle-steps/s")


if __name__ == "__main__":
    main()
