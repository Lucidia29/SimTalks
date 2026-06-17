"""Finite-difference gradient checker with multi-step platform detection.

This module is intentionally small and dependency-light: only NumPy and the
Python standard library are used, so it can be imported by slow DEM validation
scripts without pulling in Warp or simtalks.
"""

from __future__ import annotations

import math
import sys
from typing import Callable

import numpy as np


DEFAULT_H_RELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
_EPS = 1e-30


def _to_float(value) -> float:
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(f"expected scalar function value, got shape {arr.shape}")
    return float(arr)


def _rel_spread(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("inf")
    return abs(a - b) / max(abs(a), abs(b), _EPS)


def central_diff(f: Callable[[float], float], x0: float, h: float) -> float:
    """Return the central finite-difference derivative estimate at x0."""
    x0 = float(x0)
    h = float(h)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"h must be positive and finite, got {h!r}")
    fp = _to_float(f(x0 + h))
    fm = _to_float(f(x0 - h))
    return float((fp - fm) / (2.0 * h))


def fd_scan(
    f: Callable[[float], float],
    x0: float,
    h_rels=DEFAULT_H_RELS,
    h_min_abs: float = 0.0,
) -> list[dict]:
    """Scan central differences over relative step sizes.

    Each h uses exactly two calls to f: f(x0 + h) and f(x0 - h).
    """
    x0 = float(x0)
    h_min_abs = float(h_min_abs)
    if h_min_abs < 0.0 or not math.isfinite(h_min_abs):
        raise ValueError(f"h_min_abs must be non-negative and finite, got {h_min_abs!r}")

    rows = []
    for h_rel in h_rels:
        h_rel = float(h_rel)
        if h_rel <= 0.0 or not math.isfinite(h_rel):
            raise ValueError(f"h_rel must be positive and finite, got {h_rel!r}")
        h = max(h_rel * abs(x0), h_min_abs)
        rows.append({"h_rel": h_rel, "h": h, "fd": central_diff(f, x0, h)})
    return rows


def _best_adjacent_pair(scan: list[dict]) -> tuple[int, dict]:
    if len(scan) < 2:
        raise ValueError("at least two h values are required to choose a best pair")

    best_idx = 0
    best = None
    for idx in range(len(scan) - 1):
        a = scan[idx]
        b = scan[idx + 1]
        spread = _rel_spread(float(a["fd"]), float(b["fd"]))
        pair = {
            "h_rel_a": float(a["h_rel"]),
            "h_rel_b": float(b["h_rel"]),
            "fd_a": float(a["fd"]),
            "fd_b": float(b["fd"]),
            "rel_spread": float(spread),
        }
        if best is None or pair["rel_spread"] < best["rel_spread"]:
            best_idx = idx
            best = pair
    return best_idx, best


def _has_coarser_platform_support(
    scan: list[dict],
    best_idx: int,
    consistency_tol: float,
) -> bool:
    """Require a stable pair to be supported from the coarser side.

    A staircase can create a fake zero-derivative plateau at very small h.
    The detector treats that as inconsistent when the immediately coarser
    adjacent pair is not also stable.
    """
    if best_idx == 0:
        return True
    coarse_a = float(scan[best_idx - 1]["fd"])
    coarse_b = float(scan[best_idx]["fd"])
    return _rel_spread(coarse_a, coarse_b) < consistency_tol


def fd_report(
    f: Callable[[float], float],
    x0: float,
    h_rels=DEFAULT_H_RELS,
    consistency_tol: float = 0.05,
) -> dict:
    """Return a finite-difference report with uncertainty and consistency."""
    h_rels = tuple(h_rels)
    consistency_tol = float(consistency_tol)
    if consistency_tol <= 0.0 or not math.isfinite(consistency_tol):
        raise ValueError(
            f"consistency_tol must be positive and finite, got {consistency_tol!r}"
        )

    n_evals = 0

    def counted_f(x):
        nonlocal n_evals
        n_evals += 1
        return f(x)

    scan = fd_scan(counted_f, x0, h_rels=h_rels)
    best_idx, best_pair = _best_adjacent_pair(scan)
    fd_a = best_pair["fd_a"]
    fd_b = best_pair["fd_b"]
    value = 0.5 * (fd_a + fd_b)
    uncertainty = 0.5 * abs(fd_a - fd_b)
    stable_best_pair = best_pair["rel_spread"] < consistency_tol
    has_platform_support = _has_coarser_platform_support(
        scan, best_idx, consistency_tol
    )

    return {
        "scan": scan,
        "best_pair": best_pair,
        "value": float(value),
        "uncertainty": float(uncertainty),
        "consistent": bool(stable_best_pair and has_platform_support),
        "n_evals": int(n_evals),
    }


def _rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), _EPS)


def _det_noise(x: float) -> float:
    y = math.sin(1.0e6 * x) * 43758.5453123
    frac = y - math.floor(y)
    return 100.0 * (frac - 0.5)


def _print_gate(name: str, ok: bool, details: str) -> bool:
    print(f"{name}: {'PASS' if ok else 'FAIL'}  {details}")
    return ok


def _gate_smooth() -> bool:
    x0 = 1.0
    ref = 0.3 * math.exp(0.3 * x0)
    report = fd_report(lambda x: math.exp(0.3 * x), x0)
    err = _rel_err(report["value"], ref)
    ok = report["consistent"] and err < 1.0e-3
    return _print_gate(
        "gate-smooth",
        ok,
        (
            f"value={report['value']:.12e} ref={ref:.12e} "
            f"rel_err={err:.3e} uncertainty={report['uncertainty']:.3e} "
            f"rel_spread={report['best_pair']['rel_spread']:.3e} "
            f"n_evals={report['n_evals']}"
        ),
    )


def _gate_noisy() -> bool:
    x0 = 0.7

    def f(x):
        return math.sin(x) + 1.0e-7 * _det_noise(x)

    ref = math.cos(x0)
    report = fd_report(f, x0)
    err = _rel_err(report["value"], ref)
    scan = report["scan"]
    small_h_err = abs(scan[-1]["fd"] - ref)
    large_h_pair_value = 0.5 * (scan[0]["fd"] + scan[1]["fd"])
    large_h_err = abs(large_h_pair_value - ref)
    ok = (
        report["consistent"]
        and err < 1.0e-2
        and small_h_err > large_h_err
    )
    return _print_gate(
        "gate-noisy",
        ok,
        (
            f"value={report['value']:.12e} ref={ref:.12e} "
            f"rel_err={err:.3e} smallest_h_fd={scan[-1]['fd']:.12e} "
            f"smallest_h_abs_err={small_h_err:.3e} "
            f"large_h_abs_err={large_h_err:.3e} "
            f"rel_spread={report['best_pair']['rel_spread']:.3e} "
            f"n_evals={report['n_evals']}"
        ),
    )


def _gate_staircase() -> bool:
    report = fd_report(lambda x: math.floor(40.0 * x) / 40.0, 0.5125)
    ok = not report["consistent"]
    scan_text = ", ".join(f"{r['fd']:.6g}" for r in report["scan"])
    return _print_gate(
        "gate-staircase",
        ok,
        (
            f"consistent={report['consistent']} value={report['value']:.6e} "
            f"uncertainty={report['uncertainty']:.3e} "
            f"rel_spread={report['best_pair']['rel_spread']:.3e} "
            f"scan_fd=[{scan_text}] n_evals={report['n_evals']}"
        ),
    )


def _gate_api() -> bool:
    h_rels = DEFAULT_H_RELS
    report = fd_report(lambda x: x * x, 3.0, h_rels=h_rels)
    required = {
        "scan",
        "best_pair",
        "value",
        "uncertainty",
        "consistent",
        "n_evals",
    }
    keys_ok = required.issubset(report.keys())
    n_ok = report["n_evals"] == 2 * len(h_rels)
    err = _rel_err(report["value"], 6.0)
    ok = keys_ok and n_ok and err < 1.0e-3
    return _print_gate(
        "gate-api",
        ok,
        (
            f"keys_ok={keys_ok} n_evals={report['n_evals']} "
            f"expected_n_evals={2 * len(h_rels)} value={report['value']:.12e} "
            f"rel_err_x2={err:.3e}"
        ),
    )


def main() -> int:
    gates = [_gate_smooth(), _gate_noisy(), _gate_staircase(), _gate_api()]
    all_ok = all(gates)
    print(f"ALL: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

# codex_E01 done
