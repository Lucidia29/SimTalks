"""Generate V&V reports from the case registry and pytest JSON results."""

from __future__ import annotations

import argparse
import datetime as _dt
import html
import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_REGISTRY = Path("tests/vv_registry.json")
DEFAULT_RUN_RESULTS = Path(".report.json")
LAYER_ORDER = ("physics", "agent", "mcp", "integration")
MATRIX_STATUSES = ("GREEN", "RED", "YELLOW", "GRAY", "NOT_IMPLEMENTED")
TIER_ORDER = {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "gate": 4}


@dataclass(frozen=True)
class MatchedTest:
    """A pytest result matched to a registry case."""

    nodeid: str
    outcome: str
    longrepr: str = ""


@dataclass(frozen=True)
class CaseReport:
    """Computed report state for one registry case."""

    case: dict[str, Any]
    status: str
    matched_tests: tuple[MatchedTest, ...]
    missing_tests: tuple[str, ...]
    note: str = ""


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_nodeid(nodeid: str) -> str:
    return nodeid.replace("\\", "/")


def text_from_json(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def truncate(text: str, limit: int = 500) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def extract_longrepr(test: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("longrepr", "crash", "traceback"):
        if key in test:
            parts.append(text_from_json(test[key]))
    for phase in ("setup", "call", "teardown"):
        phase_data = test.get(phase)
        if not isinstance(phase_data, dict):
            continue
        for key in ("longrepr", "crash", "traceback"):
            if key in phase_data:
                parts.append(text_from_json(phase_data[key]))
    return "\n".join(part for part in parts if part)


def normalize_outcome(outcome: str) -> str:
    value = outcome.lower()
    if value == "passed":
        return "passed"
    if value in {"failed", "error", "xpassed"}:
        return "failed"
    if value in {"skipped", "xfailed"}:
        return "skipped"
    return "skipped"


def build_result_index(report: dict[str, Any] | None) -> dict[str, list[MatchedTest]]:
    if not report:
        return {}
    index: dict[str, list[MatchedTest]] = defaultdict(list)
    for raw_test in report.get("tests", []):
        if not isinstance(raw_test, dict):
            continue
        nodeid = normalize_nodeid(str(raw_test.get("nodeid", "")))
        if not nodeid:
            continue
        outcome = normalize_outcome(str(raw_test.get("outcome", "")))
        index[nodeid].append(
            MatchedTest(
                nodeid=nodeid,
                outcome=outcome,
                longrepr=truncate(extract_longrepr(raw_test)),
            )
        )
    return dict(index)


def find_matches(
    test_spec: str,
    result_index: dict[str, list[MatchedTest]],
) -> list[MatchedTest]:
    normalized = normalize_nodeid(test_spec)
    matches = list(result_index.get(normalized, []))
    param_prefix = normalized + "["
    class_prefix = normalized + "::"
    for nodeid, test_results in result_index.items():
        if nodeid.startswith(param_prefix) or nodeid.startswith(class_prefix):
            matches.extend(test_results)
    return matches


def registry_baseline_status(raw_status: str) -> tuple[str, str]:
    if raw_status == "green_external":
        return "GREEN", "validated externally (see notes)"
    if raw_status == "green":
        return "GREEN", ""
    if raw_status == "not_implemented":
        return "NOT_IMPLEMENTED", ""
    if raw_status == "in_progress":
        return "YELLOW", "registry status: in_progress"
    if raw_status == "planned":
        return "GRAY", "registry status: planned"
    return "GRAY", f"registry status: {raw_status or 'unknown'}"


def case_status_from_results(
    case: dict[str, Any],
    result_index: dict[str, list[MatchedTest]],
) -> CaseReport:
    raw_status = str(case.get("status", ""))
    if raw_status == "not_implemented":
        return CaseReport(case=case, status="NOT_IMPLEMENTED", matched_tests=(), missing_tests=())
    if raw_status == "green_external":
        return CaseReport(
            case=case,
            status="GREEN",
            matched_tests=(),
            missing_tests=(),
            note="validated externally (see notes)",
        )

    matched: list[MatchedTest] = []
    missing: list[str] = []
    for test_spec in case.get("tests", []):
        test_matches = find_matches(str(test_spec), result_index)
        if test_matches:
            matched.extend(test_matches)
        else:
            missing.append(str(test_spec))

    if not matched:
        return CaseReport(case=case, status="GRAY", matched_tests=(), missing_tests=tuple(missing))

    outcomes = {test.outcome for test in matched}
    if "failed" in outcomes:
        status = "RED"
    elif "skipped" in outcomes or missing:
        status = "YELLOW"
    else:
        status = "GREEN"
    return CaseReport(
        case=case,
        status=status,
        matched_tests=tuple(matched),
        missing_tests=tuple(missing),
    )


def build_case_reports(
    registry: dict[str, Any],
    pytest_report: dict[str, Any] | None,
) -> list[CaseReport]:
    result_index = build_result_index(pytest_report)
    reports: list[CaseReport] = []
    for case in registry.get("cases", []):
        if pytest_report is None:
            status, note = registry_baseline_status(str(case.get("status", "")))
            reports.append(CaseReport(case=case, status=status, matched_tests=(), missing_tests=(), note=note))
        else:
            reports.append(case_status_from_results(case, result_index))
    return reports


def layer_sort_key(layer: str) -> tuple[int, str]:
    try:
        return (LAYER_ORDER.index(layer), layer)
    except ValueError:
        return (len(LAYER_ORDER), layer)


def case_sort_key(report: CaseReport) -> tuple[int, str]:
    case = report.case
    return (TIER_ORDER.get(str(case.get("tier", "")), 99), str(case.get("id", "")))


def grouped_by_layer(reports: list[CaseReport]) -> list[tuple[str, list[CaseReport]]]:
    groups: dict[str, list[CaseReport]] = defaultdict(list)
    for report in reports:
        groups[str(report.case.get("layer", "unknown"))].append(report)
    grouped: list[tuple[str, list[CaseReport]]] = []
    for layer in sorted(groups, key=layer_sort_key):
        grouped.append((layer, sorted(groups[layer], key=case_sort_key)))
    return grouped


def build_matrix(reports: list[CaseReport]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for layer, layer_reports in grouped_by_layer(reports):
        counts = {status: 0 for status in MATRIX_STATUSES}
        for report in layer_reports:
            counts[report.status] = counts.get(report.status, 0) + 1
        matrix[layer] = counts
    return matrix


def pass_rate(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if total == 0:
        return "0.0%"
    return f"{counts.get('GREEN', 0) / total * 100:.1f}%"


def md_cell(value: Any) -> str:
    text = str(value).replace("\n", "<br>")
    return text.replace("|", r"\|")


def status_text(report: CaseReport) -> str:
    if report.note:
        return f"{report.status} ({report.note})"
    if report.status == "GRAY":
        return "GRAY (not tested)"
    return report.status


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(md_cell(cell) for cell in row) + " |")
    return lines


def generate_markdown(
    registry: dict[str, Any],
    reports: list[CaseReport],
    result_source: str,
) -> str:
    matrix = build_matrix(reports)
    lines = [
        "# V&V Report",
        "",
        f"- Generated: {_dt.date.today().isoformat()}",
        f"- Registry: schema {registry.get('schema_version', 'unknown')}, updated {registry.get('updated', 'unknown')}",
        f"- Pytest results: {result_source}",
        "",
        "## 1. Pass Matrix",
        "",
    ]
    matrix_rows = []
    for layer in sorted(matrix, key=layer_sort_key):
        counts = matrix[layer]
        matrix_rows.append(
            [
                layer,
                counts.get("GREEN", 0),
                counts.get("RED", 0),
                counts.get("YELLOW", 0),
                counts.get("GRAY", 0),
                counts.get("NOT_IMPLEMENTED", 0),
                pass_rate(counts),
            ]
        )
    lines.extend(
        markdown_table(
            ["Layer", "GREEN", "RED", "YELLOW", "GRAY", "NOT_IMPLEMENTED", "Pass Rate"],
            matrix_rows,
        )
    )

    lines.extend(["", "## 2. Cases by Layer", ""])
    for layer, layer_reports in grouped_by_layer(reports):
        lines.extend([f"### {layer}", ""])
        rows = []
        for report in layer_reports:
            case = report.case
            rows.append(
                [
                    case.get("id", ""),
                    case.get("tier", ""),
                    case.get("title", ""),
                    case.get("reference", ""),
                    status_text(report),
                    case.get("pass_criteria", ""),
                ]
            )
        lines.extend(
            markdown_table(
                ["ID", "Tier", "Title", "Reference", "Status", "Pass Criteria"],
                rows,
            )
        )
        lines.append("")

    problem_reports = [r for r in reports if r.status in {"RED", "YELLOW"}]
    lines.extend(["## 3. Failed / Yellow Case Details", ""])
    if not problem_reports:
        lines.append("No RED or YELLOW cases.")
    for report in problem_reports:
        case = report.case
        lines.extend(
            [
                f"### {case.get('id', '')}: {case.get('title', '')}",
                "",
                f"- Status: {status_text(report)}",
            ]
        )
        failed_or_skipped = [
            test for test in report.matched_tests if test.outcome in {"failed", "skipped"}
        ]
        if failed_or_skipped:
            lines.append("- Failed / skipped tests:")
            for test in failed_or_skipped:
                lines.append(f"  - `{test.nodeid}`: {test.outcome.upper()}")
                if test.longrepr:
                    lines.extend(["", "```text", test.longrepr, "```"])
        if report.missing_tests:
            lines.append("- Missing pytest results:")
            for nodeid in report.missing_tests:
                lines.append(f"  - `{nodeid}`")
        lines.append("")

    external_reports = [
        r for r in reports if str(r.case.get("status", "")) == "green_external"
    ]
    if external_reports:
        lines.extend(["## External Validations", ""])
        rows = []
        for report in external_reports:
            case = report.case
            rows.append(
                [
                    case.get("id", ""),
                    case.get("title", ""),
                    "validated externally (see notes)",
                    case.get("notes", ""),
                ]
            )
        lines.extend(markdown_table(["ID", "Title", "Status Note", "Notes"], rows))
        lines.append("")

    not_implemented = [
        r for r in reports if str(r.case.get("status", "")) == "not_implemented"
    ]
    lines.extend(["## Known Limitations", ""])
    if not not_implemented:
        lines.append("No registry cases are marked not_implemented.")
    else:
        rows = []
        for report in not_implemented:
            case = report.case
            rows.append([case.get("id", ""), case.get("title", ""), case.get("notes", "")])
        lines.extend(markdown_table(["ID", "Title", "Notes"], rows))
    lines.append("")
    return "\n".join(lines)


def html_attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def html_text(value: Any) -> str:
    return html.escape(str(value))


def html_table(headers: list[str], rows: list[list[Any]], matrix: bool = False) -> str:
    thead = "".join(f"<th>{html_text(header)}</th>" for header in headers)
    body_rows = []
    for row in rows:
        cells = []
        for i, cell in enumerate(row):
            class_name = ""
            if matrix and i in {1, 2, 3, 4, 5}:
                class_name = f' class="status-{headers[i].lower().replace("_", "-")}"'
            cells.append(f"<td{class_name}>{html_text(cell)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        "<table>"
        f"<thead><tr>{thead}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def html_case_anchor(case_id: Any) -> str:
    raw = str(case_id)
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in raw)
    return safe.strip("-") or "case"


def generate_html(
    registry: dict[str, Any],
    reports: list[CaseReport],
    result_source: str,
) -> str:
    matrix = build_matrix(reports)
    matrix_rows = []
    for layer in sorted(matrix, key=layer_sort_key):
        counts = matrix[layer]
        matrix_rows.append(
            [
                layer,
                counts.get("GREEN", 0),
                counts.get("RED", 0),
                counts.get("YELLOW", 0),
                counts.get("GRAY", 0),
                counts.get("NOT_IMPLEMENTED", 0),
                pass_rate(counts),
            ]
        )

    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>V&amp;V Report</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:32px;color:#1f2933;line-height:1.45}",
        "h1,h2,h3{color:#111827} table{border-collapse:collapse;width:100%;margin:12px 0 24px}",
        "th,td{border:1px solid #d0d7de;padding:8px 10px;vertical-align:top}",
        "th{background:#f3f4f6;text-align:left} code,pre{background:#f6f8fa}",
        "pre{padding:12px;overflow:auto;border:1px solid #d0d7de;border-radius:4px}",
        ".meta{color:#52616b}.status-green{background:#d9f7df}.status-red{background:#ffd8d3}",
        ".status-yellow{background:#fff1b8}.status-gray{background:#e5e7eb}",
        ".status-not-implemented{background:#dbeafe}.pill{font-weight:bold;white-space:nowrap}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>V&amp;V Report</h1>",
        '<p class="meta">'
        f"Generated: {html_text(_dt.date.today().isoformat())}<br>"
        f"Registry: schema {html_text(registry.get('schema_version', 'unknown'))}, "
        f"updated {html_text(registry.get('updated', 'unknown'))}<br>"
        f"Pytest results: {html_text(result_source)}"
        "</p>",
        "<h2>1. Pass Matrix</h2>",
        html_table(
            ["Layer", "GREEN", "RED", "YELLOW", "GRAY", "NOT_IMPLEMENTED", "Pass Rate"],
            matrix_rows,
            matrix=True,
        ),
        "<h2>2. Cases by Layer</h2>",
    ]

    for layer, layer_reports in grouped_by_layer(reports):
        rows = []
        for report in layer_reports:
            case = report.case
            rows.append(
                [
                    case.get("id", ""),
                    case.get("tier", ""),
                    case.get("title", ""),
                    case.get("reference", ""),
                    status_text(report),
                    case.get("pass_criteria", ""),
                ]
            )
        parts.extend(
            [
                f"<h3>{html_text(layer)}</h3>",
                html_table(
                    ["ID", "Tier", "Title", "Reference", "Status", "Pass Criteria"],
                    rows,
                ),
            ]
        )

    problem_reports = [r for r in reports if r.status in {"RED", "YELLOW"}]
    parts.append("<h2>3. Failed / Yellow Case Details</h2>")
    if not problem_reports:
        parts.append("<p>No RED or YELLOW cases.</p>")
    for report in problem_reports:
        case = report.case
        parts.extend(
            [
                f'<h3 id="{html_attr(html_case_anchor(case.get("id", "")))}">'
                f"{html_text(case.get('id', ''))}: {html_text(case.get('title', ''))}</h3>",
                f'<p><span class="pill">Status:</span> {html_text(status_text(report))}</p>',
            ]
        )
        failed_or_skipped = [
            test for test in report.matched_tests if test.outcome in {"failed", "skipped"}
        ]
        if failed_or_skipped:
            parts.append("<ul>")
            for test in failed_or_skipped:
                parts.append(
                    "<li>"
                    f"<code>{html_text(test.nodeid)}</code>: {html_text(test.outcome.upper())}"
                    "</li>"
                )
                if test.longrepr:
                    parts.append(f"<pre>{html_text(test.longrepr)}</pre>")
            parts.append("</ul>")
        if report.missing_tests:
            parts.append("<p><span class=\"pill\">Missing pytest results:</span></p><ul>")
            for nodeid in report.missing_tests:
                parts.append(f"<li><code>{html_text(nodeid)}</code></li>")
            parts.append("</ul>")

    external_reports = [
        r for r in reports if str(r.case.get("status", "")) == "green_external"
    ]
    if external_reports:
        rows = []
        for report in external_reports:
            case = report.case
            rows.append(
                [
                    case.get("id", ""),
                    case.get("title", ""),
                    "validated externally (see notes)",
                    case.get("notes", ""),
                ]
            )
        parts.extend(
            [
                "<h2>External Validations</h2>",
                html_table(["ID", "Title", "Status Note", "Notes"], rows),
            ]
        )

    not_implemented = [
        r for r in reports if str(r.case.get("status", "")) == "not_implemented"
    ]
    parts.append("<h2>Known Limitations</h2>")
    if not not_implemented:
        parts.append("<p>No registry cases are marked not_implemented.</p>")
    else:
        rows = []
        for report in not_implemented:
            case = report.case
            rows.append([case.get("id", ""), case.get("title", ""), case.get("notes", "")])
        parts.append(html_table(["ID", "Title", "Notes"], rows))

    parts.extend(["</body>", "</html>"])
    return "\n".join(parts)


def output_paths(output_base: Path) -> tuple[Path, Path]:
    return output_base.with_suffix(".md"), output_base.with_suffix(".html")


def write_outputs(
    registry: dict[str, Any],
    reports: list[CaseReport],
    result_source: str,
    output_base: Path,
    fmt: str,
) -> list[Path]:
    md_path, html_path = output_paths(output_base)
    written: list[Path] = []
    if fmt in {"md", "both"}:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(generate_markdown(registry, reports, result_source), encoding="utf-8")
        written.append(md_path)
    if fmt in {"html", "both"}:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(generate_html(registry, reports, result_source), encoding="utf-8")
        written.append(html_path)
    return written


def run_pytest(results_path: Path) -> int:
    temp_dir = Path(".pytest_tmp").resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"TMP": str(temp_dir), "TEMP": str(temp_dir), "TMPDIR": str(temp_dir)})
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "tests/",
        "--json-report",
        f"--json-report-file={results_path}",
        "-q",
    ]
    return subprocess.run(cmd, check=False, env=env).returncode


def load_results(path: Path | None) -> tuple[dict[str, Any] | None, str]:
    if path is None:
        return None, "not tested"
    if not path.exists():
        return None, f"not tested ({path} not found)"
    return load_json(path), str(path)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--format", choices=("md", "html", "both"), default="both")
    parser.add_argument("--output", type=Path, default=Path("docs/vv_report"))
    parser.add_argument("--run-tests", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    results_path = args.results
    pytest_code = 0
    if args.run_tests:
        results_path = results_path or DEFAULT_RUN_RESULTS
        pytest_code = run_pytest(results_path)
        if pytest_code != 0:
            print(
                f"pytest exited with code {pytest_code}; generating report from available JSON.",
                file=sys.stderr,
            )
    registry = load_json(args.registry)
    pytest_report, result_source = load_results(results_path)
    reports = build_case_reports(registry, pytest_report)
    written = write_outputs(registry, reports, result_source, args.output, args.format)
    for path in written:
        print(f"wrote {path}")
    return pytest_code


if __name__ == "__main__":
    raise SystemExit(main())
