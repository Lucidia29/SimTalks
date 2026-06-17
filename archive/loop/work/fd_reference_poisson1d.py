"""Finite-difference reference gradient for a 1D variable-coefficient Poisson problem."""

from __future__ import annotations

import math
import sys
from typing import Callable

import numpy as np


N = 64
H = 1.0 / N
X = (np.arange(N, dtype=np.float64) + 0.5) * H


def _as_theta(theta) -> np.ndarray:
    arr = np.asarray(theta, dtype=np.float64)
    if arr.shape != (2,):
        arr = arr.reshape(-1)
    if arr.shape != (2,):
        raise ValueError("theta must contain exactly two values: [theta0, theta1]")
    return arr.copy()


def solve_poisson(theta) -> np.ndarray:
    """Solve -d/dx(c dp/dx)=b with cell-centred finite volumes."""
    theta = _as_theta(theta)
    c_cells = theta[0] + theta[1] * X

    c_east = np.empty(N, dtype=np.float64)
    c_west = np.empty(N, dtype=np.float64)

    c_west[0] = theta[0]
    c_east[-1] = theta[0] + theta[1]

    c_faces_inner = 2.0 * c_cells[:-1] * c_cells[1:] / (c_cells[:-1] + c_cells[1:])
    c_east[:-1] = c_faces_inner
    c_west[1:] = c_faces_inner

    a = np.zeros((N, N), dtype=np.float64)
    rhs = np.sin(2.0 * math.pi * X) * (H * H)

    for i in range(N):
        cw = c_west[i]
        ce = c_east[i]
        a[i, i] = cw + ce

        if i == 0:
            a[i, i] += cw
        else:
            a[i, i - 1] = -cw

        if i == N - 1:
            a[i, i] += ce
        else:
            a[i, i + 1] = -ce

    return np.linalg.solve(a, rhs)


def objective(theta) -> float:
    p = solve_poisson(theta)
    return float(np.sum(p * p) * H)


def fd_report(
    f: Callable[[np.ndarray], float],
    theta,
    k: int,
    h_rels=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3),
    tol: float = 0.05,
) -> dict:
    theta = _as_theta(theta)
    if k < 0 or k >= theta.size:
        raise IndexError("theta component index out of range")

    scan = []
    for h_rel in h_rels:
        step_scale = abs(theta[k]) if theta[k] != 0.0 else 1.0
        step = float(h_rel) * step_scale
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[k] += step
        theta_minus[k] -= step
        fd = (float(f(theta_plus)) - float(f(theta_minus))) / (2.0 * step)
        scan.append({"h_rel": float(h_rel), "h": step, "fd": fd})

    best_idx = 0
    best_rel = math.inf
    for i in range(len(scan) - 1):
        a = scan[i]["fd"]
        b = scan[i + 1]["fd"]
        mean = 0.5 * (a + b)
        denom = max(abs(mean), np.finfo(np.float64).tiny)
        rel = abs(a - b) / denom
        if rel < best_rel:
            best_idx = i
            best_rel = rel

    a = scan[best_idx]["fd"]
    b = scan[best_idx + 1]["fd"]
    return {
        "scan": scan,
        "value": 0.5 * (a + b),
        "uncertainty": 0.5 * abs(a - b),
        "consistent": bool(best_rel < tol),
        "n_evals": 2 * len(scan),
    }


def gradient(theta) -> dict:
    theta = _as_theta(theta)
    return {
        "dL_dtheta0": fd_report(objective, theta, 0),
        "dL_dtheta1": fd_report(objective, theta, 1),
    }


def _gate_analytic() -> bool:
    p = solve_poisson(np.array([1.0, 0.0], dtype=np.float64))
    p_exact = np.sin(2.0 * math.pi * X) / ((2.0 * math.pi) ** 2)
    max_rel_error = float(np.max(np.abs(p - p_exact)) / np.max(np.abs(p_exact)))
    ok = max_rel_error < 2e-3
    status = "PASS" if ok else "FAIL"
    print(f"gate-analytic {status} max_rel_error={max_rel_error:.16e}")
    return ok


def _gate_grad() -> tuple[bool, dict]:
    theta = np.array([1.0, 0.5], dtype=np.float64)
    reports = gradient(theta)
    r0 = reports["dL_dtheta0"]
    r1 = reports["dL_dtheta1"]
    ok = bool(r0["consistent"] and r1["consistent"])
    status = "PASS" if ok else "FAIL"
    print(
        "gate-grad "
        f"{status} "
        f"dL/dtheta0 value={r0['value']:.16e} uncertainty={r0['uncertainty']:.16e} "
        f"consistent={r0['consistent']} "
        f"dL/dtheta1 value={r1['value']:.16e} uncertainty={r1['uncertainty']:.16e} "
        f"consistent={r1['consistent']}"
    )
    return ok, reports


def main() -> int:
    analytic_ok = _gate_analytic()
    grad_ok, reports = _gate_grad()
    if not (analytic_ok and grad_ok):
        return 1

    print(
        "CODEX_L0_DONE "
        f"dL/dtheta0={reports['dL_dtheta0']['value']:.16e} "
        f"dL/dtheta1={reports['dL_dtheta1']['value']:.16e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

# codex_L0 done
