import json
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.fluid.two_phase import TwoPhaseFluid3D


RHO_F = 1000.0
MU_F = 1.0e-3
G = 9.81
R = 5.0e-4
SPC = 2.1
ROW = 8
N = 4
LAYERS = 4
PARAMS = [150.0, 1.75]
U_VALUES = [0.015, 0.025, 0.035]


def build_porosity():
    a = SPC * R
    length = ROW * a / 0.95
    h = length / N
    eps_bed = 1.0 - (4.0 / 3.0 * math.pi * R**3) / a**3
    h_bed = LAYERS * a

    eps = np.ones((N, N, N), dtype=np.float64)
    for j in range(N):
        if (j + 0.5) * h < h_bed:
            eps[:, j, :] = eps_bed
    return eps, length


def solve_excess(u_s, eps, length):
    d = 2.0 * R
    f = TwoPhaseFluid3D(
        N,
        length,
        RHO_F,
        MU_F,
        d,
        u_superficial=u_s,
        g=G,
        device="cpu",
    )
    f.set_porosity(eps)
    f.params = wp.array(
        [150.0, 1.75, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
        dtype=float,
        device="cpu",
    )
    info = f.run_to_steady(steady_tol=1e-9, max_steps=12000, check_every=50)
    prof = f.p.numpy().mean(axis=(0, 2))
    p_face = 1.5 * prof[0] - 0.5 * prof[1]
    excess = float(p_face - RHO_F * G * length)
    return excess, info


def main():
    eps, length = build_porosity()
    excess = []
    infos = []
    for u_s in U_VALUES:
        value, info = solve_excess(u_s, eps, length)
        excess.append(value)
        infos.append(info)
        print(f"u_s={u_s:.6f} excess={value:.12g} info={info}")

    if not all(math.isfinite(value) for value in excess):
        raise RuntimeError(f"non-finite excess values: {excess}")
    if not all(excess[i] < excess[i + 1] for i in range(len(excess) - 1)):
        raise RuntimeError(f"excess values are not strictly increasing: {excess}")

    payload = {
        "params": PARAMS,
        "u_s": U_VALUES,
        "excess": excess,
        "config": {
            "N": N,
            "ROW": ROW,
            "LAYERS": LAYERS,
            "R": R,
            "SPC": SPC,
            "RHO_F": RHO_F,
            "MU_F": MU_F,
            "G": G,
        },
    }
    out = ROOT / "loop_agent" / "gate" / "golden_G0_forward.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
