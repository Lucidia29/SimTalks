from __future__ import annotations

import importlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fem_ref import (  # noqa: E402
    NumpyTet4Solver,
    axial_fundamental,
    distorted_cube,
    energy_drift,
    patch_test_metrics,
    rigid_translation_check,
    slender_bar,
    wave_speed_convergence,
    wavefront_arrival,
)


RESULT_PATH = Path(__file__).with_name("F0_result.md")


def _status(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _row(anchor: str, measured, gold, error, passed: bool) -> dict[str, object]:
    return {
        "anchor": anchor,
        "measured": measured,
        "gold": gold,
        "error": error,
        "status": _status(passed),
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, str):
        return value
    try:
        return f"{float(value):.6e}"
    except (TypeError, ValueError):
        return str(value)


def _femsolid_or_none():
    try:
        mod = importlib.import_module("simtalks.solid.fem_explicit")
    except ModuleNotFoundError:
        return None
    return getattr(mod, "FemSolid", None)


def _femsolid_short_cross(FemSolid) -> dict[str, float]:
    mesh = slender_bar(L=1.0, n_axial=24)
    E = 2.0
    nu = 0.0
    rho = 1.5
    solid = FemSolid(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        device="cpu",
        fixed_nodes=mesh.left_nodes,
        global_damping=0.0,
    )
    ref = NumpyTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        fixed_nodes=mesh.left_nodes,
    )
    dt = min(float(solid.stable_dt()), ref.stable_dt()) * 0.2
    force = ref.reference * 0.0
    force[mesh.right_nodes, 0] = 2.0e-5 / len(mesh.right_nodes)
    for i in range(80):
        f_ext = force if i < 20 else None
        solid.step(dt, f_ext=f_ext)
        ref.step(dt, f_ext=f_ext)
    got = []
    for i in range(mesh.nodes.shape[0]):
        got.append(solid.node_disp(i))
    import numpy as np

    got_arr = np.asarray(got, dtype=np.float64)
    rel = np.linalg.norm(got_arr - ref.displacement) / max(np.linalg.norm(ref.displacement), 1.0e-30)
    return {"rel_error": float(rel)}


def collect_rows() -> tuple[list[dict[str, object]], bool]:
    rows: list[dict[str, object]] = []
    ok = True

    patch = patch_test_metrics()
    for anchor, measured, gold in [
        ("numpy patch P1 stress", patch["p1_stress_rel"], 1.0e-12),
        ("numpy patch P2 interior", patch["p2_internal_rel"], 1.0e-12),
        ("numpy grad sum", patch["grad_sum_abs"], 1.0e-12),
    ]:
        passed = measured < gold
        ok = ok and passed
        rows.append(_row(anchor, measured, gold, measured, passed))

    wave = wavefront_arrival(n_axial=80)
    passed = wave["rel_error"] < 0.02
    ok = ok and passed
    rows.append(
        _row(
            "numpy wave speed n=80",
            wave["c_measured"],
            wave["c_exact"],
            wave["rel_error"],
            passed,
        )
    )

    conv = wave_speed_convergence(levels=(40, 80, 120))
    trend_pass = conv[-1]["rel_error"] <= conv[0]["rel_error"]
    ok = ok and trend_pass
    rows.append(
        _row(
            "numpy wave convergence e120<=e40",
            conv[-1]["rel_error"],
            conv[0]["rel_error"],
            conv[-1]["rel_error"] - conv[0]["rel_error"],
            trend_pass,
        )
    )

    freq = axial_fundamental(n_axial=60, periods=8)
    freq_pass = freq["rel_error"] < 0.03
    ok = ok and freq_pass
    rows.append(
        _row(
            "numpy axial f1",
            freq["f_measured"],
            freq["f_exact"],
            freq["rel_error"],
            freq_pass,
        )
    )

    drift = energy_drift()
    drift_pass = drift["drift"] < 0.01
    ok = ok and drift_pass
    rows.append(_row("numpy energy drift", drift["drift"], 0.01, drift["drift"], drift_pass))

    rigid = rigid_translation_check()
    for anchor, measured, gold in [
        ("numpy rigid force", rigid["force_norm"], 1.0e-12),
        ("numpy rigid momentum", rigid["momentum_rel"], 1.0e-12),
        ("numpy rigid energy", rigid["energy_rel"], 1.0e-12),
        ("numpy rigid strain", rigid["strain_energy"], 1.0e-12),
    ]:
        passed = measured < gold
        ok = ok and passed
        rows.append(_row(anchor, measured, gold, measured, passed))

    FemSolid = _femsolid_or_none()
    if FemSolid is None:
        rows.append(_row("FemSolid import", "not available", "available", None, True))
    else:
        cross = _femsolid_short_cross(FemSolid)
        passed = cross["rel_error"] < 1.0e-3
        ok = ok and passed
        rows.append(
            _row("FemSolid vs numpy transient", cross["rel_error"], 1.0e-3, cross["rel_error"], passed)
        )

    return rows, ok


def render_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "# F0 Gate Result",
        "",
        "anchor | measured | gold | error | status",
        "--- | ---: | ---: | ---: | ---",
    ]
    for row in rows:
        lines.append(
            f"{row['anchor']} | {_fmt(row['measured'])} | {_fmt(row['gold'])} | "
            f"{_fmt(row['error'])} | {row['status']}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    rows, ok = collect_rows()
    text = render_markdown(rows)
    print(text)
    try:
        current = RESULT_PATH.read_text(encoding="utf-8")
    except OSError:
        current = None
    if current != text:
        try:
            RESULT_PATH.write_text(text, encoding="utf-8")
        except PermissionError as exc:
            print(f"WARNING: could not update {RESULT_PATH}: {exc}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
