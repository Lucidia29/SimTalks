from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, WORK_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adjoint_fem_d2 import build_frozen_load  # noqa: E402
from simtalks.solid.fem_diff import fem_forward  # noqa: E402


BASE_THETA = (1.0e7, 0.0)
H_RELS = (1.0e-2, 1.0e-3, 1.0e-4)
FD_CONSISTENCY_RTOL = 1.0e-2
ADJOINT_RTOL = 1.0e-3
OUT_JSON = WORK_DIR / "golden_D2.json"
ADJOINT_SCRIPT = WORK_DIR / "adjoint_fem_d2.py"
ADJOINT_MARKER = re.compile(r"ADJOINT_D2\s+dL/dE=([-+0-9.eE]+)")


def relative_difference(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1.0e-300)


def select_probe(mesh: Any, f_ext: np.ndarray) -> tuple[int, int]:
    load_axis = int(np.argmax(np.abs(np.sum(f_ext, axis=0))))
    top_nodes = np.asarray(mesh.top_nodes, dtype=np.int64)
    top_xyz = np.asarray(mesh.nodes, dtype=np.float64)[top_nodes]
    cross_axes = [axis for axis in range(3) if axis != load_axis]
    center = np.mean(top_xyz[:, cross_axes], axis=0)
    dist2 = np.sum((top_xyz[:, cross_axes] - center) ** 2, axis=1)
    return int(top_nodes[int(np.argmin(dist2))]), load_axis


def make_scene() -> tuple[dict[str, Any], dict[str, Any]]:
    mesh, f_ext, diagnostics = build_frozen_load(verbose=False)
    f_ext = np.ascontiguousarray(f_ext, dtype=np.float64)
    probe_node, probe_axis = select_probe(mesh, f_ext)
    scene = {
        "nodes": np.ascontiguousarray(mesh.nodes, dtype=np.float64),
        "elements": np.ascontiguousarray(mesh.elements, dtype=np.int64),
        "rho": 1000.0,
        "f_ext": f_ext,
        "fixed_nodes": np.asarray(mesh.bottom_nodes, dtype=np.int64),
        "probe_node": probe_node,
        "probe_axis": probe_axis,
    }
    return scene, diagnostics


def eval_L(scene: dict[str, Any], E: float, nu: float) -> float:
    result = fem_forward(scene, (E, nu))
    return float(result["L"] if isinstance(result, dict) else result)


def centered_fd(scene: dict[str, Any], h_rel: float) -> dict[str, float]:
    E0, nu0 = BASE_THETA
    h = E0 * h_rel
    L_plus = eval_L(scene, E0 + h, nu0)
    L_minus = eval_L(scene, E0 - h, nu0)
    return {
        "h_rel": float(h_rel),
        "h": float(h),
        "L_plus": L_plus,
        "L_minus": L_minus,
        "fd": (L_plus - L_minus) / (2.0 * h),
    }


def adjacent_rtol(rows: list[dict[str, float]]) -> list[dict[str, float | bool]]:
    checks = []
    for prev, curr in zip(rows, rows[1:]):
        rel = relative_difference(prev["fd"], curr["fd"])
        checks.append(
            {
                "h_rel_prev": prev["h_rel"],
                "h_rel_curr": curr["h_rel"],
                "relative_difference": rel,
                "pass": rel < FD_CONSISTENCY_RTOL,
            }
        )
    return checks


def run_adjoint_marker() -> tuple[float, str]:
    proc = subprocess.run(
        [sys.executable, str(ADJOINT_SCRIPT)],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    match = ADJOINT_MARKER.search(proc.stdout)
    if match is None:
        raise RuntimeError("ADJOINT_D2 marker not found in adjoint_fem_d2.py output")
    return float(match.group(1)), proc.stdout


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


def main() -> int:
    scene, diagnostics = make_scene()
    baseline = eval_L(scene, *BASE_THETA)
    rows = [centered_fd(scene, h_rel) for h_rel in H_RELS]
    fd_checks = adjacent_rtol(rows)
    dL_dE_fd = rows[-1]["fd"]

    adjoint_dL_dE, _ = run_adjoint_marker()
    rel_vs_adjoint = relative_difference(dL_dE_fd, adjoint_dL_dE)
    consistent = (
        all(bool(item["pass"]) for item in fd_checks)
        and rel_vs_adjoint < ADJOINT_RTOL
        and math.isfinite(dL_dE_fd)
    )

    result = {
        "dL_dE_fd": dL_dE_fd,
        "h_rels": [float(x) for x in H_RELS],
        "fd_per_h": rows,
        "rel_vs_adjoint": rel_vs_adjoint,
        "consistent": consistent,
        "frozen_load_source": "build_frozen_load",
    }
    OUT_JSON.write_text(
        json.dumps(to_jsonable(result), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"Baseline L: {baseline:.12e}")
    print("dL/dE centered FD on frozen build_frozen_load() f_ext")
    print(f"{'h/E':>12} {'h':>14} {'L(-h)':>16} {'L(+h)':>16} {'FD':>16}")
    for row in rows:
        print(
            f"{row['h_rel']:12.1e} {row['h']:14.6e} {row['L_minus']:16.9e} "
            f"{row['L_plus']:16.9e} {row['fd']:16.9e}"
        )
    for item in fd_checks:
        print(
            "adjacent rtol "
            f"{item['h_rel_prev']:.1e}->{item['h_rel_curr']:.1e}: "
            f"{item['relative_difference']:.3e} "
            f"{'PASS' if item['pass'] else 'FAIL'}"
        )
    print(f"ADJOINT_D2 dL/dE={adjoint_dL_dE:.12e}")
    print(f"dL/dE FD={dL_dE_fd:.12e} rel_vs_adjoint={rel_vs_adjoint:.3e}")
    print(f"Wrote {OUT_JSON}")
    return 0 if consistent else 1


if __name__ == "__main__":
    raise SystemExit(main())
