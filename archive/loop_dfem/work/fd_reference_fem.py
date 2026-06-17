from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simtalks.solid.fem_diff import d1_scene, fem_forward  # noqa: E402


BASE_THETA = (1.0e7, 0.0)
E_REL_STEPS = (1.0e-2, 1.0e-3, 1.0e-4)
NU_STEPS = (1.0e-2, 1.0e-3, 1.0e-4)
CONSISTENCY_RTOL = 1.0e-2
OUT_JSON = Path(__file__).with_name("golden_D1.json")


def extract_L(result: Any) -> float:
    if isinstance(result, dict):
        return float(result["L"])
    return float(result)


def eval_L(theta: tuple[float, float]) -> float:
    scene = d1_scene()
    return extract_L(fem_forward(scene, theta))


def centered_fd(param: str, h: float) -> dict[str, float]:
    E0, nu0 = BASE_THETA
    if param == "E":
        plus = (E0 + h, nu0)
        minus = (E0 - h, nu0)
    elif param == "nu":
        plus = (E0, nu0 + h)
        minus = (E0, nu0 - h)
    else:
        raise ValueError(f"unknown param {param!r}")

    L_plus = eval_L(plus)
    L_minus = eval_L(minus)
    value = (L_plus - L_minus) / (2.0 * h)
    return {
        "h": h,
        "L_plus": L_plus,
        "L_minus": L_minus,
        "fd": value,
    }


def relative_difference(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1.0e-300)
    return abs(a - b) / scale


def consistency(rows: list[dict[str, float]]) -> dict[str, Any]:
    adjacent = []
    for prev, curr in zip(rows, rows[1:]):
        rel = relative_difference(prev["fd"], curr["fd"])
        adjacent.append(
            {
                "h_prev": prev["h"],
                "h_curr": curr["h"],
                "relative_difference": rel,
                "pass": rel < CONSISTENCY_RTOL,
            }
        )
    return {
        "rtol": CONSISTENCY_RTOL,
        "adjacent": adjacent,
        "pass": all(item["pass"] for item in adjacent),
    }


def scene_summary(scene: dict[str, Any]) -> dict[str, Any]:
    nodes = np.asarray(scene["nodes"])
    elements = np.asarray(scene["elements"])
    fixed_nodes = np.asarray(scene["fixed_nodes"])
    f_ext = np.asarray(scene["f_ext"])
    return {
        "name": "D1 canonical Tet4 column",
        "num_nodes": int(nodes.shape[0]),
        "num_elements": int(elements.shape[0]),
        "node_dim": int(nodes.shape[1]) if nodes.ndim == 2 else None,
        "fixed_node_count": int(fixed_nodes.size),
        "rho": float(scene["rho"]),
        "probe_node": int(scene["probe_node"]),
        "probe_axis": int(scene["probe_axis"]),
        "total_external_force": [float(x) for x in f_ext.sum(axis=0)],
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (bool, str, int, float)) or value is None:
        return value
    return str(value)


def print_table(title: str, rows: list[dict[str, float]], h_label: str) -> None:
    print(title)
    print(f"{h_label:>12} {'h':>14} {'L(-h)':>16} {'L(+h)':>16} {'FD':>16}")
    for row in rows:
        rel = row.get("relative_step", row["h"])
        print(
            f"{rel:12.1e} {row['h']:14.6e} {row['L_minus']:16.9e} "
            f"{row['L_plus']:16.9e} {row['fd']:16.9e}"
        )
    print()


def main() -> int:
    scene = d1_scene()
    baseline = extract_L(fem_forward(scene, BASE_THETA))

    dLdE_rows = []
    for rel in E_REL_STEPS:
        row = centered_fd("E", BASE_THETA[0] * rel)
        row["relative_step"] = rel
        dLdE_rows.append(row)

    dLdnu_rows = []
    for h in NU_STEPS:
        row = centered_fd("nu", h)
        row["relative_step"] = h
        dLdnu_rows.append(row)

    dLdE_consistency = consistency(dLdE_rows)
    dLdnu_consistency = consistency(dLdnu_rows)
    physical_sanity = {
        "dLdE_negative": dLdE_rows[-1]["fd"] < 0.0,
        "message": "E increase should reduce positive deflection L",
    }

    result = {
        "scene": scene_summary(scene),
        "theta": {"E": BASE_THETA[0], "nu": BASE_THETA[1]},
        "L": baseline,
        "dLdE": {
            "steps": dLdE_rows,
            "converged": dLdE_rows[-1]["fd"],
            "consistency": dLdE_consistency,
        },
        "dLdnu": {
            "steps": dLdnu_rows,
            "converged": dLdnu_rows[-1]["fd"],
            "consistency": dLdnu_consistency,
        },
        "physical_sanity": physical_sanity,
        "overall_pass": (
            dLdE_consistency["pass"]
            and dLdnu_consistency["pass"]
            and physical_sanity["dLdE_negative"]
        ),
    }

    OUT_JSON.write_text(
        json.dumps(to_jsonable(result), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Baseline L: {baseline:.12e}")
    print()
    print_table("dL/dE centered FD", dLdE_rows, "h/E")
    print_table("dL/dnu centered FD", dLdnu_rows, "h_nu")

    for name, info in (("dL/dE", dLdE_consistency), ("dL/dnu", dLdnu_consistency)):
        status = "PASS" if info["pass"] else "FAIL"
        rels = ", ".join(
            f"{item['h_prev']:.1e}->{item['h_curr']:.1e}: {item['relative_difference']:.3e}"
            for item in info["adjacent"]
        )
        print(f"{name} consistency {status}: {rels}")

    print(
        "dL/dE physical sanity "
        f"{'PASS' if physical_sanity['dLdE_negative'] else 'FAIL'}: "
        f"{dLdE_rows[-1]['fd']:.12e}"
    )
    print(f"Wrote {OUT_JSON}")

    if not result["overall_pass"]:
        return 1
    if not math.isfinite(baseline):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
