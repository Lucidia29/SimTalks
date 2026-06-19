"""T0-16: same seed, two fresh runs -> states must match (bitwise goal).

No atomics anywhere in the pipeline; hash-grid build is sort-based, so the
query order should be reproducible. This script verifies that end-to-end.
"""

import argparse
import math

import numpy as np

from simtalks.particle.engine import DEMSolver

RHO = 2500.0
R = 0.005


def run_once(n, steps, device):
    mass = 4.0 / 3.0 * math.pi * R**3 * RHO
    kn = 1e4
    cn = 2.0 * 0.3 * math.sqrt(kn * mass / 2.0)
    dt = 0.1 * math.sqrt(mass / kn)

    side = int(math.ceil(n ** (1.0 / 3.0)))
    spacing = 2.2 * R
    rng = np.random.default_rng(20260610)
    idx = np.arange(side**3)[:n]
    ix, iy, iz = idx % side, (idx // side) % side, idx // side**2
    x = np.stack([ix, iy, iz], axis=1).astype(np.float64) * spacing + spacing
    x += rng.uniform(-0.2 * R, 0.2 * R, size=x.shape)
    box = (side + 2) * spacing

    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=mass,
                 box_lo=(0.0, 0.0, 0.0), box_hi=(box, box * 2.0, box),
                 model="linear", kn=kn, cn=cn, ct=cn, mu=0.5, mu_r=0.1,
                 gravity=(0.0, -9.81, 0.0), device=device)
    sim.set_state(x=x, v=np.zeros_like(x))
    for _ in range(steps):
        sim.step(dt)
    sim.synchronize()
    xs, vs = sim.get_state()
    return xs, vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    x1, v1 = run_once(args.n, args.steps, args.device)
    x2, v2 = run_once(args.n, args.steps, args.device)

    dx = np.abs(x1 - x2).max()
    dv = np.abs(v1 - v2).max()
    bitwise = (x1 == x2).all() and (v1 == v2).all()
    print(f"n={args.n} steps={args.steps}")
    print(f"max|dx|={dx:.3e}  max|dv|={dv:.3e}  bitwise={'YES' if bitwise else 'NO'}")
    if not bitwise:
        nbad = int((x1 != x2).any(axis=1).sum())
        print(f"particles differing: {nbad} / {args.n}")


if __name__ == "__main__":
    main()
