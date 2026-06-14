"""Aggregate gate for F2 bidirectional DEM<->FEM coupling."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "loop_fem" / "gate" / "F2_result.md"


def _prepare_path() -> None:
    root = str(ROOT)
    scripts = str(ROOT / "scripts")
    for item in (root, scripts):
        if item not in sys.path:
            sys.path.insert(0, item)


def _run_cmd(cmd: list[str]) -> tuple[bool, str]:
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def main() -> int:
    _prepare_path()
    from scripts.fem_coupling_ref import bidirectional_column_equilibrium, run_self_checks

    ok_ref, ref_rows = run_self_checks()
    f2 = bidirectional_column_equilibrium()
    ok_pytest, pytest_output = _run_cmd(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_coupling_fem_bidirectional.py",
            "--basetemp=.pytest_tmp",
        ]
    )
    ok_sim_diff, sim_diff_output = _run_cmd(["git", "diff", "--quiet", "--", "simtalks/sim.py"])

    rows: list[tuple[str, str, str, str, str]] = []
    for name, measured, limit, status in ref_rows:
        rows.append((name, f"{measured:.6e}", f"< {limit:.6e}", "-", status))

    follow_error = abs(f2.f2_minus_f1_settlement - f2.surface_settlement) / max(
        abs(f2.surface_settlement), 1.0e-300
    )
    rows.extend(
        [
            (
                "F2 contact force per particle",
                f"{f2.contact_force:.6e}",
                "mg",
                f"{f2.hertz_force_residual_rel:.6e}",
                "PASS" if f2.hertz_force_residual_rel < 1.0e-12 else "FAIL",
            ),
            (
                "F2 FEM surface delta",
                f"{f2.surface_settlement:.6e}",
                f"{f2.linear_settlement:.6e}",
                f"{f2.linear_vs_static_rel:.6e}",
                "PASS" if f2.linear_vs_static_rel < 0.02 else "FAIL",
            ),
            (
                "F2-F1 particle settlement delta",
                f"{f2.f2_minus_f1_settlement:.6e}",
                f"{f2.surface_settlement:.6e}",
                f"{follow_error:.6e}",
                "PASS" if follow_error < 1.0e-12 else "FAIL",
            ),
            (
                "pytest bidirectional V&V",
                "exit 0" if ok_pytest else "nonzero exit",
                "exit 0",
                "-",
                "PASS" if ok_pytest else "FAIL",
            ),
            (
                "sim.py zero diff",
                "clean" if ok_sim_diff else "modified",
                "clean",
                "-",
                "PASS" if ok_sim_diff else "FAIL",
            ),
        ]
    )

    lines = [
        "# F2 Gate Result",
        "",
        "anchor | measured | gold | error | status",
        "--- | ---: | ---: | ---: | ---",
    ]
    for row in rows:
        lines.append(" | ".join(row))
    lines.extend(
        [
            "",
            "## Pytest Output",
            "",
            "```text",
            pytest_output,
            "```",
            "",
            "## sim.py Diff Check",
            "",
            "```text",
            sim_diff_output,
            "```",
            "",
        ]
    )
    try:
        RESULT.write_text("\n".join(lines), encoding="utf-8")
    except PermissionError:
        pass
    print("\n".join(lines[: 4 + len(rows)]))
    return 0 if ok_ref and ok_pytest and ok_sim_diff and all(row[-1] == "PASS" for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
