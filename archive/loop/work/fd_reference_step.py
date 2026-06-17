import sys
sys.path.insert(0, r"C:\_Projects\SimTalks\flow")
from simtalks.fluid.two_phase import TwoPhaseFluid3D
import warp as wp

import math
import numpy as np


RHO_F = 1000.0
MU_F = 1.0e-3
G = 9.81
D_P = 1.0e-3
R_P = 5.0e-4
N = 4
SPC = 2.1
A = SPC * R_P
ROW = 8
L = ROW * A / 0.95
H = L / N
U_SUPERFICIAL = 0.025
LAYERS = 4
H_BED = LAYERS * A
EPS_BED = 1.0 - (4.0 / 3.0 * math.pi * R_P ** 3) / A ** 3
BASE = (150.0, 1.75)
DEFAULT_H_RELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
_TINY = 1.0e-30


def _porosity_field():
    eps = np.ones((N, N, N), dtype=np.float64)
    for j in range(N):
        y = (j + 0.5) * H
        if y < H_BED:
            eps[:, j, :] = EPS_BED
    return eps


def _make_fluid(t0, t1):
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
    f.params = wp.array(
        [t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
        dtype=float,
        device="cpu",
    )
    return f


def _run_once(t0, t1):
    f = _make_fluid(float(t0), float(t1))
    info = f.step()
    p = f.p.numpy()
    value = float(np.sum(p * p) * H ** 3)
    return value, info


def objective(t0, t1):
    value, _info = _run_once(t0, t1)
    return value


def _rel_spread(a, b):
    a = float(a)
    b = float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b), _TINY)


def _best_pair(scan):
    if len(scan) < 2:
        raise ValueError("at least two step sizes are required")
    best_idx = 0
    best = None
    for idx in range(len(scan) - 1):
        left = scan[idx]
        right = scan[idx + 1]
        spread = _rel_spread(left["fd"], right["fd"])
        pair = {
            "h_rel_a": float(left["h_rel"]),
            "h_rel_b": float(right["h_rel"]),
            "fd_a": float(left["fd"]),
            "fd_b": float(right["fd"]),
            "rel_spread": float(spread),
        }
        if best is None or pair["rel_spread"] < best["rel_spread"]:
            best_idx = idx
            best = pair
    return best_idx, best


def _coarser_support(scan, best_idx, tol):
    if best_idx == 0:
        return True
    return _rel_spread(scan[best_idx - 1]["fd"], scan[best_idx]["fd"]) < tol


def fd_report(f1, base, idx, h_rels=DEFAULT_H_RELS, tol=0.05):
    base = (float(base[0]), float(base[1]))
    if idx not in (0, 1):
        raise ValueError("idx must be 0 or 1")
    tol = float(tol)
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError("tol must be positive and finite")

    n_evals = 0
    scan = []
    for h_rel in h_rels:
        h_rel = float(h_rel)
        if h_rel <= 0.0 or not math.isfinite(h_rel):
            raise ValueError("step size ratio must be positive and finite")
        h = h_rel * abs(base[idx])
        if base[idx] - h <= 0.0:
            raise ValueError("perturbed parameter must stay positive")

        plus = [base[0], base[1]]
        minus = [base[0], base[1]]
        plus[idx] += h
        minus[idx] -= h
        fp = float(f1(plus[0], plus[1]))
        fm = float(f1(minus[0], minus[1]))
        n_evals += 2
        fd = (fp - fm) / (2.0 * h)
        scan.append(
            {
                "h_rel": float(h_rel),
                "h": float(h),
                "fd": float(fd),
                "f_plus": float(fp),
                "f_minus": float(fm),
            }
        )

    best_idx, pair = _best_pair(scan)
    value = 0.5 * (pair["fd_a"] + pair["fd_b"])
    uncertainty = 0.5 * abs(pair["fd_a"] - pair["fd_b"])
    consistent = pair["rel_spread"] < tol and _coarser_support(scan, best_idx, tol)
    return {
        "scan": scan,
        "best_pair": pair,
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
    value, info = _run_once(BASE[0], BASE[1])
    converged = bool(info.get("converged", False))
    ok = converged and math.isfinite(value) and value > 0.0
    return _print_gate(
        "gate-forward",
        ok,
        (
            f"L={value:.12e} converged={converged} "
            f"cycles={info.get('cycles')} "
            f"rel_residual={float(info.get('rel_residual', float('nan'))):.3e}"
        ),
    )


def _format_report(name, report):
    pair = report["best_pair"]
    return (
        f"{name} value={report['value']:.12e} "
        f"uncertainty={report['uncertainty']:.3e} "
        f"consistent={report['consistent']} "
        f"rel_spread={pair['rel_spread']:.3e} "
        f"h_pair=({pair['h_rel_a']:.1e},{pair['h_rel_b']:.1e}) "
        f"n_evals={report['n_evals']}"
    )


def _gate_grad():
    reports = gradient()
    ok0 = bool(reports["dL_dp0"]["consistent"])
    ok1 = bool(reports["dL_dp1"]["consistent"])
    print("gate-grad-detail: " + _format_report("dL_dp0", reports["dL_dp0"]))
    print("gate-grad-detail: " + _format_report("dL_dp1", reports["dL_dp1"]))
    ok = ok0 and ok1
    return _print_gate("gate-grad", ok, f"p0_consistent={ok0} p1_consistent={ok1}"), reports


def main():
    forward_ok = _gate_forward()
    grad_ok, reports = _gate_grad()
    all_ok = forward_ok and grad_ok
    print(f"ALL: {'PASS' if all_ok else 'FAIL'}")
    if all_ok:
        print(
            "CODEX_L2A_DONE "
            f"dL/dp0={reports['dL_dp0']['value']:.12e} "
            f"dL/dp1={reports['dL_dp1']['value']:.12e}"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

# codex_L2a done
