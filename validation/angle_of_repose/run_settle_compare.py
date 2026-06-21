"""Phase B — settling forward demo + cross-code comparison.

Runs the SAME settling case (shared packing -> gravity -> settle into a bed in the
cylinder; mu_r=0, NO lift) on the RockyDEM EXTERNAL ADAPTER -- i.e. the framework
drives the commercial solver forward -- and compares the resulting packed bed
(height, packing fraction) + throughput against the SimTalks DEMSolver settling run
(already produced under results/settle/simtalks). Convention-robust: mu_r=0 +
normal-contact-dominated bulk metrics, so cross-code agreement reflects the core
contact, not a rolling/tangential convention.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from simtalks.external import RockyDEM

R_CYL, r, DT, DURATION = 0.1, 0.006, 1.5e-5, 1.0   # cylinder inner R, particle r, Rocky dt, duration


def bed(xyz):
    z = np.asarray(xyz)[:, 2]
    H = float(np.percentile(z, 99)) + r
    v_solid = len(xyz) * (4.0 / 3.0 * math.pi * r ** 3)
    return H, v_solid / (math.pi * R_CYL * R_CYL * max(H, 1e-9))


def main():
    st = json.load(open(os.path.join(HERE, "results", "settle", "simtalks", "meta.json")))

    print("[forward demo] framework -> RockyDEM adapter -> Rocky settling ...", flush=True)
    rk = RockyDEM.from_spec({"work_dir": os.path.join(HERE, "results", "settle", "rocky"),
                             "mu_r": 0.0, "ncpus": 6, "env": {"REPOSE_NO_LIFT": "1"}})
    xyz = rk.run()
    H_rk, phi_rk = bed(xyz)
    n_steps = int(round(DURATION / DT))
    ps_rk = len(xyz) * n_steps / max(rk.sim_wall or 0.0, 1e-9)

    print("\n=== Phase B: settling cross-code (mu_r=0, normal-dominated, convention-robust) ===")
    hdr = f"{'code':<10}{'N':>7}{'H_bed mm':>10}{'phi':>8}{'p-steps/s':>12}{'sim wall s':>11}"
    print(hdr); print("-" * len(hdr))
    print(f"{'simtalks':<10}{st['n_particles']:>7}{st['H_bed'] * 1e3:>10.1f}"
          f"{st['packing_fraction']:>8.3f}{st['p_steps_per_s']:>12.2e}{st['wall_clock_s']:>11.1f}")
    print(f"{'rocky':<10}{len(xyz):>7}{H_rk * 1e3:>10.1f}{phi_rk:>8.3f}"
          f"{ps_rk:>12.2e}{(rk.sim_wall or 0.0):>11.1f}")

    dH = abs(st['H_bed'] * 1e3 - H_rk * 1e3)
    dphi = abs(st['packing_fraction'] - phi_rk)
    print(f"\ncross-code correctness: dH_bed={dH:.1f}mm "
          f"({dH / (st['H_bed'] * 1e3) * 100:.1f}%), dphi={dphi:.3f}")
    print(f"throughput (CPU): rocky/simtalks = {ps_rk / st['p_steps_per_s']:.1f}x "
          f"(Warp-CPU single-threaded; GPU is the real efficiency test)")


if __name__ == "__main__":
    main()
