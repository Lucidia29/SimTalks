"""Aggregate gate for F1 DEM-to-FEM one-way coupling."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "loop_fem" / "gate" / "F1_result.md"


def _prepare_path() -> None:
    root = str(ROOT)
    scripts = str(ROOT / "scripts")
    for item in (root, scripts):
        if item not in sys.path:
            sys.path.insert(0, item)


def _run_pytest() -> tuple[bool, str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_coupling_particle_fem.py",
        "--basetemp=.pytest_tmp",
    ]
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
    from scripts.fem_coupling_ref import compression_settlement_reference, run_self_checks

    ok_ref, ref_rows = run_self_checks()
    compression = compression_settlement_reference()
    ok_pytest, pytest_output = _run_pytest()

    rows: list[tuple[str, str, str, str, str]] = []
    for name, measured, limit, status in ref_rows:
        rows.append((name, f"{measured:.6e}", f"< {limit:.6e}", "-", status))
    rows.append(
        (
            "compression settlement",
            f"{compression['settlement']:.6e}",
            f"{compression['analytic']:.6e}",
            f"{compression['rel_error']:.6e}",
            "PASS" if compression["rel_error"] < 0.02 else "FAIL",
        )
    )
    rows.append(
        (
            "pytest coupling V&V",
            "exit 0" if ok_pytest else "nonzero exit",
            "exit 0",
            "-",
            "PASS" if ok_pytest else "FAIL",
        )
    )

    lines = [
        "# F1 Gate Result",
        "",
        "anchor | measured | gold | error | status",
        "--- | ---: | ---: | ---: | ---",
    ]
    for row in rows:
        lines.append(" | ".join(row))
    lines.extend(["", "## Pytest Output", "", "```text", pytest_output, "```", ""])
    write_error = None
    try:
        RESULT.write_text("\n".join(lines), encoding="utf-8")
    except PermissionError as exc:
        write_error = str(exc)
    print("\n".join(lines[: 4 + len(rows)]))
    if write_error is not None:
        print(f"\nWARN: could not update {RESULT}: {write_error}")
    return 0 if ok_ref and ok_pytest and all(row[-1] == "PASS" for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
