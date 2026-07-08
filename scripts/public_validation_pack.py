"""Validate public analog drop-test data packs for Lenovo DropStudy.

Public papers and solver examples are useful for regression evidence, but they
must not be promoted to final Lenovo H1-12 delivery evidence.  This adapter
turns digitized public curves into a structured, auditable report while keeping
the provenance explicitly non-certified.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


REGISTRY_SCHEMA_VERSION = "lenovo_drop_public_validation_registry_v1"
PACK_SCHEMA_VERSION = "lenovo_drop_public_validation_pack_v1"
REPORT_SCHEMA_VERSION = "lenovo_drop_public_validation_report_v1"

DISALLOWED_PROVENANCE_LABELS = {
    "certified_h112_contact_validation",
    "lenovo_h112_raw_histories_public",
    "lenovo_hwpa_certified",
}


def _read_json(path: Path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def _write_json(path: Path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _slug(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        raise ValueError("slug input must not be empty")
    return text


def load_registry(path: Path):
    registry = _read_json(Path(path))
    if registry.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        raise ValueError(f"registry schema_version must be {REGISTRY_SCHEMA_VERSION}")
    cases = registry.get("candidate_cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("registry candidate_cases must be a non-empty list")
    return registry


def _case_by_id(registry, case_id: str):
    for case in registry["candidate_cases"]:
        if case.get("id") == case_id:
            return case
    raise ValueError(f"unknown public validation case_id {case_id!r}")


def _candidate_metrics(case):
    metrics = (
        case.get("usable_metrics_if_digitized")
        or case.get("usable_metrics_if_obtained")
        or case.get("usable_metrics_if_run")
        or []
    )
    if not isinstance(metrics, list) or not metrics:
        raise ValueError(f"case {case.get('id')} has no usable metrics")
    return [str(metric) for metric in metrics]


def template_manifest(registry_path: Path, case_id: str):
    registry = load_registry(registry_path)
    case = _case_by_id(registry, case_id)
    provenance_label = case.get("provenance_label", "academic_digitized_non_certified")
    if provenance_label in DISALLOWED_PROVENANCE_LABELS:
        raise ValueError(f"public case {case_id} uses disallowed provenance label")

    metrics = []
    for metric in _candidate_metrics(case):
        metric_id = _slug(metric)
        metrics.append({
            "name": metric_id,
            "source_file": f"{metric_id}.csv",
            "x_column": "time_s",
            "value_column": "value",
            "comparison_column": None,
            "acceptance": {
                "peak_relative_error_max": None,
                "peak_absolute_error_max": None,
            },
            "notes": metric,
        })

    return {
        "schema_version": PACK_SCHEMA_VERSION,
        "case_id": case_id,
        "registry_file": str(Path(registry_path)),
        "provenance": {
            "label": provenance_label,
            "source_title": case.get("title"),
            "source_url": case.get("source_url"),
            "doi": case.get("doi"),
            "digitization_status": "template_pending_data",
            "raw_data_public": False,
        },
        "metrics": metrics,
        "limitations": [
            case.get("not_final_delivery_reason", "not a certified Lenovo H1-12 dataset")
        ],
        "delivery_claim": {
            "final_h112_delivery_ready": False,
            "allowed_usage": "public_analog_validation_only",
        },
    }


def write_template(registry_path: Path, case_id: str, output_dir: Path, *, overwrite=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = template_manifest(registry_path, case_id)
    manifest_path = output_dir / "public_validation_pack.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} already exists")

    _write_json(manifest_path, manifest)
    for metric in manifest["metrics"]:
        csv_path = output_dir / metric["source_file"]
        if csv_path.exists() and not overwrite:
            raise FileExistsError(f"{csv_path} already exists")
        csv_path.write_text("time_s,value\n", encoding="utf-8")
    return manifest


def _validate_provenance(provenance):
    if not isinstance(provenance, dict):
        raise ValueError("pack provenance must be an object")
    label = str(provenance.get("label", ""))
    if not label:
        raise ValueError("pack provenance.label is required")
    if label in DISALLOWED_PROVENANCE_LABELS:
        raise ValueError(f"public validation pack cannot use provenance label {label!r}")
    if bool(provenance.get("certified_h112_contact_validation", False)):
        raise ValueError("public validation pack cannot claim certified H1-12 validation")
    return label


def _validate_delivery_claim(claim):
    if claim is None:
        return {
            "final_h112_delivery_ready": False,
            "allowed_usage": "public_analog_validation_only",
        }
    if not isinstance(claim, dict):
        raise ValueError("delivery_claim must be an object")
    if bool(claim.get("final_h112_delivery_ready", False)):
        raise ValueError("public validation pack cannot claim final H1-12 delivery readiness")
    out = dict(claim)
    out["final_h112_delivery_ready"] = False
    out.setdefault("allowed_usage", "public_analog_validation_only")
    return out


def _read_table(path: Path):
    suffix = path.suffix.lower()
    delimiter = "\t" if suffix == ".tsv" else ","
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"{path} is empty")
    reader = csv.DictReader(lines, delimiter=delimiter)
    if reader.fieldnames is None:
        raise ValueError(f"{path} has no header")
    fieldnames = [name.strip() for name in reader.fieldnames]
    if any(not name for name in fieldnames):
        raise ValueError(f"{path} has an empty header")
    if len(set(fieldnames)) != len(fieldnames):
        raise ValueError(f"{path} has duplicate headers after whitespace stripping")
    rows = []
    for row in reader:
        clean = {}
        for key, value in row.items():
            if key is None:
                continue
            clean_key = key.strip()
            clean[clean_key] = value.strip() if isinstance(value, str) else value
        rows.append(clean)
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return fieldnames, rows


def _numeric_series(rows, column, *, source: str):
    values = []
    for index, row in enumerate(rows, start=2):
        value = row.get(column)
        if value is None or str(value).strip() == "":
            raise ValueError(f"{source} row {index} column {column} is empty")
        try:
            values.append(float(value))
        except ValueError as exc:
            raise ValueError(
                f"{source} row {index} column {column} is not numeric") from exc
    return values


def _require_column(headers, column, *, metric_name: str):
    column = str(column).strip() if column is not None else ""
    if not column:
        raise ValueError(f"metric {metric_name} requires a column name")
    if column not in headers:
        raise ValueError(f"metric {metric_name} missing column {column!r}")
    return column


def _monotonic_non_decreasing(values):
    return all(b >= a for a, b in zip(values, values[1:]))


def _peak_summary(x_values, values):
    peak_index = max(range(len(values)), key=lambda i: abs(values[i]))
    return {
        "sample_count": len(values),
        "min": min(values),
        "max": max(values),
        "peak_abs": abs(values[peak_index]),
        "value_at_peak_abs": values[peak_index],
        "x_at_peak_abs": x_values[peak_index],
    }


def _metric_report(metric, pack_dir: Path):
    if not isinstance(metric, dict):
        raise ValueError("each metric must be an object")
    name = str(metric.get("name", ""))
    if not name:
        raise ValueError("metric.name is required")
    source_file = metric.get("source_file")
    if not source_file:
        raise ValueError(f"metric {name} requires source_file")
    table_path = pack_dir / str(source_file)
    headers, rows = _read_table(table_path)
    x_column = _require_column(headers, metric.get("x_column", "time_s"), metric_name=name)
    value_column = _require_column(headers, metric.get("value_column", "value"), metric_name=name)

    x_values = _numeric_series(rows, x_column, source=str(table_path))
    values = _numeric_series(rows, value_column, source=str(table_path))
    if len(x_values) != len(values):
        raise ValueError(f"metric {name} x/value length mismatch")

    summary = _peak_summary(x_values, values)
    summary["x_monotonic_non_decreasing"] = _monotonic_non_decreasing(x_values)

    acceptance = metric.get("acceptance") or {}
    if not isinstance(acceptance, dict):
        raise ValueError(f"metric {name} acceptance must be an object")

    comparison_column = metric.get("comparison_column")
    comparison = None
    passed = True
    reasons = []
    warnings = []
    if comparison_column:
        _require_column(headers, comparison_column, metric_name=name)
        comparison_values = _numeric_series(rows, comparison_column, source=str(table_path))
        comparison_summary = _peak_summary(x_values, comparison_values)
        peak_error = abs(comparison_summary["peak_abs"] - summary["peak_abs"])
        denominator = max(abs(summary["peak_abs"]), 1.0e-30)
        peak_relative_error = peak_error / denominator
        comparison = {
            "column": comparison_column,
            "summary": comparison_summary,
            "peak_absolute_error": peak_error,
            "peak_relative_error": peak_relative_error,
        }

        rel_limit = acceptance.get("peak_relative_error_max")
        abs_limit = acceptance.get("peak_absolute_error_max")
        has_limit = rel_limit is not None or abs_limit is not None
        if rel_limit is not None and peak_relative_error > float(rel_limit):
            passed = False
            reasons.append("peak_relative_error_exceeds_limit")
        if abs_limit is not None and peak_error > float(abs_limit):
            passed = False
            reasons.append("peak_absolute_error_exceeds_limit")
        if not has_limit:
            warnings.append("comparison_has_no_error_limit")

    if not summary["x_monotonic_non_decreasing"]:
        passed = False
        reasons.append("x_axis_not_monotonic")

    return {
        "name": name,
        "source_file": str(source_file),
        "x_column": x_column,
        "value_column": value_column,
        "summary": summary,
        "comparison": comparison,
        "passed": passed,
        "reasons": reasons,
        "warnings": warnings,
    }


def validate_pack(manifest_path: Path, *, registry_path: Path | None = None):
    manifest_path = Path(manifest_path)
    pack = _read_json(manifest_path)
    if pack.get("schema_version") != PACK_SCHEMA_VERSION:
        raise ValueError(f"pack schema_version must be {PACK_SCHEMA_VERSION}")
    case_id = str(pack.get("case_id", ""))
    if not case_id:
        raise ValueError("pack case_id is required")

    raw_registry_file = registry_path if registry_path is not None else pack.get("registry_file")
    registry_case = None
    if raw_registry_file:
        registry_file = Path(raw_registry_file)
        registry = load_registry(registry_file)
        registry_case = _case_by_id(registry, case_id)

    provenance_label = _validate_provenance(pack.get("provenance", {}))
    delivery_claim = _validate_delivery_claim(pack.get("delivery_claim"))
    metrics = pack.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("pack metrics must be a non-empty list")

    metric_reports = [_metric_report(metric, manifest_path.parent) for metric in metrics]
    passed = all(metric["passed"] for metric in metric_reports)
    metric_count = len(metric_reports)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "case_id": case_id,
        "registry_case_title": registry_case.get("title") if registry_case else None,
        "source_url": (
            (registry_case or {}).get("source_url")
            or (pack.get("provenance") or {}).get("source_url")
        ),
        "provenance": {
            "label": provenance_label,
            "certified_h112_contact_validation": False,
        },
        "delivery_claim": delivery_claim,
        "validation_usage": "public_analog_validation_only",
        "final_h112_delivery_ready": False,
        "metric_count": metric_count,
        "passed": passed,
        "metrics": metric_reports,
        "limitations": pack.get("limitations", []),
    }


def write_report(manifest_path: Path, output_path: Path, *, registry_path: Path | None = None):
    report = validate_pack(manifest_path, registry_path=registry_path)
    _write_json(output_path, report)
    return report


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Validate public analog drop-test data packs")
    parser.add_argument("--registry", type=Path,
                        default=Path("docs/drop_study/public_validation_case_registry.json"))
    parser.add_argument("--write-template", type=Path,
                        help="directory to receive a public validation pack template")
    parser.add_argument("--case-id",
                        help="public validation case id for --write-template")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manifest", type=Path,
                        help="public validation pack manifest to validate")
    parser.add_argument("--output", type=Path,
                        help="JSON report path for --manifest")
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.write_template:
        if not args.case_id:
            parser.error("--write-template requires --case-id")
        write_template(
            args.registry,
            args.case_id,
            args.write_template,
            overwrite=args.overwrite,
        )
        return 0
    if args.manifest:
        if not args.output:
            parser.error("--manifest requires --output")
        write_report(args.manifest, args.output, registry_path=args.registry)
        return 0
    parser.error("provide --write-template or --manifest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
