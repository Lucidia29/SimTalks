"""Phase-level profiling of the screw case on GPU: where do the ms/step go?

Times each phase over N steps with proper device sync, across configs:
  A. full case as-is
  B. no meshes (pp contact + integrate only)
  C. full, refit every 10
  D. full, hash grid sized to domain/cell (per-axis) instead of n^(1/3)
"""

import math
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, "scripts")
from case_screw_conveyor import unpack_case, build  # noqa: E402


def timed_steps(sim, dt, n_steps):
    sim.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        sim.step(dt)
    sim.synchronize()
    return (time.perf_counter() - t0) / n_steps


def main():
    pack = sys.argv[1] if len(sys.argv) > 1 else "/root/screw_case.npz"
    case = unpack_case(pack)
    dt = 4e-6
    dev = "cuda"

    print("== A. full case ==")
    sim, _ = build(case, device=dev)
    sim.mesh_advance_every = 2
    for _ in range(20):
        sim.step(dt)          # warm/JIT
    print(f"A: {timed_steps(sim, dt, 200)*1e3:.2f} ms/step")

    print("== B. no meshes ==")
    case_nm = dict(case, meshes=[])
    sim_b, _ = build(case_nm, device=dev)
    for _ in range(20):
        sim_b.step(dt)
    print(f"B: {timed_steps(sim_b, dt, 200)*1e3:.2f} ms/step")

    print("== C. full, refit every 10 ==")
    sim.mesh_advance_every = 10
    print(f"C: {timed_steps(sim, dt, 200)*1e3:.2f} ms/step")

    print("== D. domain-sized hash grid ==")
    sim_d, _ = build(case, device=dev)
    cell = 2.0 * float(sim_d.max_radius)
    lo = np.array(case["domain_lo"]); hi = np.array(case["domain_hi"])
    dims = [int(min(256, max(8, math.ceil((hi[a]-lo[a])/cell))))
            for a in range(3)]
    print("   dims:", dims)
    sim_d.grid = wp.HashGrid(dims[0], dims[1], dims[2], device=sim_d.device)
    sim_d.mesh_advance_every = 2
    for _ in range(20):
        sim_d.step(dt)
    print(f"D: {timed_steps(sim_d, dt, 200)*1e3:.2f} ms/step")

    print("== E. D + refit10 + no-frame ==")
    sim_d.mesh_advance_every = 10
    print(f"E: {timed_steps(sim_d, dt, 200)*1e3:.2f} ms/step")


if __name__ == "__main__":
    main()
