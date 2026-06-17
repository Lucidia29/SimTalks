import sys

sys.path.insert(0, r"C:\_Projects\SimTalks\flow")
from simtalks.fluid.two_phase import TwoPhaseFluid3D
import warp as wp

import math
import numpy as np


RHO_F = 1000.0
MU_F = 1.0e-3
RHO_P = 2500.0
G = 9.81
D_P = 1.0e-3
R_P = 5.0e-4
N = 4
SPC = 2.1
A = SPC * R_P
L = 8.0 * A / 0.95
H = L / N
U_SUPERFICIAL = 0.025
BASE = (150.0, 1.75)
H_RELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
EPS = 1e-30


def _porosity_field():
    eps_bed = 1.0 - (4.0 / 3.0 * math.pi * R_P**3) / A**3
    h_bed = 4.0 * A
    eps = np.ones((N, N, N), dtype=np.float64)
    for j in range(N):
        y_j = (j + 0.5) * H
        if y_j < h_bed:
            eps[:, j, :] = eps_bed
    return eps


def _set_params(f, t0, t1):
    f.params = wp.array(
        [t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
        dtype=float,
        device="cpu",
    )


def _case(t0, t1):
    f = TwoPhaseFluid3D(
        n=N,
        L=L,
        rho_f=RHO_F,
        mu_f=MU_F,
        d_p=D_P,
        u_superficial=U_SUPERFICIAL,
        g=G,
        device="cpu",
    )
    f.set_porosity(_porosity_field())
    _set_params(f, float(t0), float(t1))
    info = f.run_to_steady(steady_tol=1e-9, max_steps=2000, check_every=50)
    prof = f.p.numpy().mean(axis=(0, 2))
    p_face = 1.5 * prof[0] - 0.5 * prof[1]
    excess_dp = p_face - RHO_F * G * L
    return float(excess_dp), info


def objective(t0, t1):
    value, _ = _case(t0, t1)
    return float(value)


def _to_float(value):
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(f"expected scalar value, got shape {arr.shape}")
    return float(arr)


def _rel_spread(a, b):
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b), EPS)


def _central_for_index(f1, base, idx, h):
    plus = [float(base[0]), float(base[1])]
    minus = [float(base[0]), float(base[1])]
    plus[idx] += h
    minus[idx] -= h
    if plus[idx] <= 0.0 or minus[idx] <= 0.0:
        raise ValueError("perturbed coefficient must stay positive")
    fp = _to_float(f1(plus[0], plus[1]))
    fm = _to_float(f1(minus[0], minus[1]))
    return float((fp - fm) / (2.0 * h))


def _best_adjacent_pair(scan):
    if len(scan) < 2:
        raise ValueError("at least two step sizes are required")
    best_idx = 0
    best = None
    for i in range(len(scan) - 1):
        a = scan[i]
        b = scan[i + 1]
        spread = _rel_spread(float(a["fd"]), float(b["fd"]))
        pair = {
            "h_rel_a": float(a["h_rel"]),
            "h_rel_b": float(b["h_rel"]),
            "fd_a": float(a["fd"]),
            "fd_b": float(b["fd"]),
            "rel_spread": float(spread),
        }
        if best is None or pair["rel_spread"] < best["rel_spread"]:
            best_idx = i
            best = pair
    return best_idx, best


def _has_coarser_support(scan, best_idx, tol):
    if best_idx == 0:
        return True
    return _rel_spread(
        float(scan[best_idx - 1]["fd"]),
        float(scan[best_idx]["fd"]),
    ) < tol


def fd_report(f1, base, idx, h_rels=H_RELS, tol=0.05):
    base = (float(base[0]), float(base[1]))
    idx = int(idx)
    if idx not in (0, 1):
        raise ValueError(f"idx must be 0 or 1, got {idx}")
    tol = float(tol)
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be positive and finite, got {tol!r}")

    n_evals = 0
    scan = []
    for h_rel in h_rels:
        h_rel = float(h_rel)
        if h_rel <= 0.0 or not math.isfinite(h_rel):
            raise ValueError(f"h_rel must be positive and finite, got {h_rel!r}")
        h = h_rel * abs(base[idx])
        fd = _central_for_index(f1, base, idx, h)
        n_evals += 2
        scan.append({"h_rel": h_rel, "h": float(h), "fd": float(fd)})

    best_idx, best_pair = _best_adjacent_pair(scan)
    fd_a = float(best_pair["fd_a"])
    fd_b = float(best_pair["fd_b"])
    value = 0.5 * (fd_a + fd_b)
    uncertainty = 0.5 * abs(fd_a - fd_b)
    consistent = best_pair["rel_spread"] < tol and _has_coarser_support(
        scan, best_idx, tol
    )
    return {
        "scan": scan,
        "best_pair": best_pair,
        "value": float(value),
        "uncertainty": float(uncertainty),
        "consistent": bool(consistent),
        "n_evals": int(n_evals),
    }


def gradient():
    return {
        "dL_dp0": fd_report(objective, BASE, 0),
        "dL_dp1": fd_report(objective, BASE, 1),
    }


def _print_gate(name, ok, details):
    print(f"{name}: {'PASS' if ok else 'FAIL'}  {details}")
    return bool(ok)


def _gate_forward():
    value, info = _case(BASE[0], BASE[1])
    res = float(info["residual"])
    steps = int(info["steps"])
    ok = math.isfinite(value) and res < 1.0e-8
    return _print_gate(
        "gate-forward",
        ok,
        f"excess_dp={value:.12e} residual={res:.3e} steps={steps}",
    ), value


def _report_text(report):
    return (
        f"value={report['value']:.12e} "
        f"uncertainty={report['uncertainty']:.3e} "
        f"consistent={report['consistent']} "
        f"rel_spread={report['best_pair']['rel_spread']:.3e} "
        f"n_evals={report['n_evals']}"
    )


def _gate_grad():
    grad = gradient()
    r0 = grad["dL_dp0"]
    r1 = grad["dL_dp1"]
    print(f"grad-dp0: {_report_text(r0)}")
    print(f"grad-dp1: {_report_text(r1)}")
    ok = bool(r0["consistent"] and r1["consistent"])
    _print_gate("gate-grad", ok, "both reports consistent")
    return ok, grad


def main():
    ok_forward, _ = _gate_forward()
    ok_grad, grad = _gate_grad()
    all_ok = bool(ok_forward and ok_grad)
    print(f"ALL: {'PASS' if all_ok else 'FAIL'}")
    if all_ok:
        print(
            "CODEX_L2B_DONE "
            f"dL/dp0={grad['dL_dp0']['value']:.12e} "
            f"dL/dp1={grad['dL_dp1']['value']:.12e}"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

# codex_L2b done
