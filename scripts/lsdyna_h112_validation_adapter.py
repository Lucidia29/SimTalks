"""Convert LS-DYNA H1-12 reference histories to SimTalks validation JSON.

The adapter expects LS-DYNA/binout/LS-PrePost histories that have already been
exported to CSV or TSV. It does not parse binary d3plot or binout files.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SCHEMA_VERSION = "lsdyna_h112_reference_manifest_v1"
OUTPUT_SCHEMA_VERSION = "lenovo_h112_contact_validation_v1"

REQUIRED_LOCATIONS = (
    "front_edge",
    "rear_edge",
    "upside_down_front_edge",
    "upside_down_rear_edge",
)

REQUIRED_METRICS = (
    "sphere_block_force_time_history",
    "block_uut_force_time_history",
    "active_contact_area",
    "mean_contact_pressure",
    "max_nodal_contact_pressure",
    "block_rotation",
    "energy_balance",
)

HISTORY_COLUMNS = (
    "time_s",
    "sphere_block_force",
    "block_patch_force",
    "block_patch_active_contact_area_m2",
    "block_patch_mean_pressure_Pa",
    "block_patch_max_pressure_Pa",
    "block_rotation_norm_rad",
    "total_tracked_energy",
)

DEFAULT_MODEL_REFERENCE = {
    "h112_model": "contact-v6",
    "solver_model": "rigid_sphere_block_six_dof_finite_face_contact_v6",
}

ALIASES = {
    "time_s": ("time_s", "time", "t", "Time", "TIME"),
    "sphere_block_force_time_history": (
        "sphere_block_force_time_history",
        "sphere_block_force",
        "impactor_block_force",
        "impactor_block_force_N",
        "ball_block_force",
        "ball_block_force_N",
    ),
    "block_uut_force_time_history": (
        "block_uut_force_time_history",
        "block_patch_force",
        "block_patch_force_N",
        "block_uut_force",
        "block_uut_force_N",
        "rwforc",
        "reaction_force",
        "reaction_force_N",
    ),
    "active_contact_area": (
        "active_contact_area",
        "active_contact_area_m2",
        "block_patch_active_contact_area_m2",
        "contact_area_m2",
    ),
    "mean_contact_pressure": (
        "mean_contact_pressure",
        "mean_contact_pressure_Pa",
        "block_patch_mean_pressure_Pa",
    ),
    "max_nodal_contact_pressure": (
        "max_nodal_contact_pressure",
        "max_nodal_contact_pressure_Pa",
        "block_patch_max_pressure_Pa",
    ),
    "block_rotation": (
        "block_rotation",
        "block_rotation_norm_rad",
        "block_rotation_rad",
        "max_block_rotation_norm_rad",
    ),
    "energy_balance": (
        "energy_balance",
        "total_tracked_energy",
        "total_energy",
        "glstat_total_energy",
    ),
}


def _read_json(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("LS-DYNA reference manifest must be a JSON object")
    return raw


def _nonempty_string(value, *, name: str) -> str:
    text = str(value)
    if not text:
        raise ValueError(f"{name} must not be empty")
    return text


def _bool_field(value, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name} must be a boolean")


def _normalize_provenance(raw):
    if not isinstance(raw, dict):
        raise ValueError("manifest provenance must be an object")
    out = {
        "certified_h112_contact_validation": _bool_field(
            raw.get("certified_h112_contact_validation", False),
            name="certified_h112_contact_validation",
        )
    }
    for key in (
        "certification_id",
        "dataset_id",
        "validation_source",
        "owner",
        "revision",
        "approval_date",
    ):
        if key in raw and raw[key] is not None and str(raw[key]) != "":
            out[key] = _nonempty_string(raw[key], name=f"provenance.{key}")
    out.setdefault("validation_source", "ls_dyna_reference_history_adapter")
    if out["certified_h112_contact_validation"]:
        for key in ("certification_id", "dataset_id", "validation_source"):
            if not out.get(key):
                raise ValueError(
                    f"certified LS-DYNA H1-12 reference requires {key}")
    return out


def _normalize_location(value) -> str:
    text = _nonempty_string(value, name="location")
    text = text.lower().replace("-", "_").replace(" ", "_")
    for prefix in ("h112_weight_drop_contact_", "h112_weight_drop_"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text not in REQUIRED_LOCATIONS:
        raise ValueError(f"unsupported H1-12 location {value!r}")
    return text


def _metric_names(raw):
    if raw is None:
        return list(REQUIRED_METRICS)
    if not isinstance(raw, list):
        raise ValueError("metrics must be a list")
    metrics = []
    for item in raw:
        name = _nonempty_string(item, name="metric")
        if name not in REQUIRED_METRICS:
            raise ValueError(f"unsupported H1-12 validation metric {name!r}")
        if name not in metrics:
            metrics.append(name)
    return metrics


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
    rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return reader.fieldnames, rows


def _column_for(headers, metric):
    available = set(headers)
    for name in ALIASES[metric]:
        if name in available:
            return name
    raise ValueError(f"missing column for {metric}: expected one of {ALIASES[metric]}")


def _series(rows, column, *, source: str):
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


def _normalize_tolerances(raw):
    if raw is None:
        return {"default": {"max_relative_error": 0.15}}
    if not isinstance(raw, dict):
        raise ValueError("tolerances must be an object")
    out = {}
    for metric, record in raw.items():
        if metric != "default" and metric not in REQUIRED_METRICS:
            raise ValueError(f"unsupported tolerance metric {metric!r}")
        if not isinstance(record, dict):
            raise ValueError(f"tolerance for {metric} must be an object")
        normalized = {}
        for key in ("max_relative_error", "max_absolute_error"):
            if key in record and record[key] is not None:
                value = float(record[key])
                if value < 0.0:
                    raise ValueError(f"{metric}.{key} must be non-negative")
                normalized[key] = value
        if not normalized:
            raise ValueError(f"tolerance for {metric} must define an error limit")
        out[metric] = normalized
    return out


def convert_manifest(manifest_path: Path):
    manifest_path = Path(manifest_path)
    raw = _read_json(manifest_path)
    schema_version = raw.get("schema_version", SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")

    provenance = _normalize_provenance(raw.get("provenance", {}))
    model_reference = dict(raw.get("model_reference", DEFAULT_MODEL_REFERENCE))
    if not isinstance(model_reference, dict):
        raise ValueError("model_reference must be an object")
    model_reference.setdefault("h112_model", DEFAULT_MODEL_REFERENCE["h112_model"])
    model_reference.setdefault(
        "solver_model", DEFAULT_MODEL_REFERENCE["solver_model"])

    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest cases must be a non-empty list")

    global_tolerances = _normalize_tolerances(raw.get("tolerances"))
    out_cases = []
    covered_locations = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case[{index}] must be an object")
        location = _normalize_location(case.get("location"))
        metrics = _metric_names(case.get("metrics"))
        source_file = case.get("source_file", case.get("csv"))
        if source_file is None:
            raise ValueError(f"case[{index}] requires source_file")
        source_path = Path(source_file)
        if not source_path.is_absolute():
            source_path = manifest_path.parent / source_path
        headers, rows = _read_table(source_path)
        reference = {"time_s": _series(
            rows, _column_for(headers, "time_s"), source=str(source_path))}
        for metric in metrics:
            reference[metric] = _series(
                rows, _column_for(headers, metric), source=str(source_path))
        tolerances = _normalize_tolerances(case.get("tolerances", global_tolerances))
        out_case = {
            "location": location,
            "metrics": metrics,
            "evidence_id": str(case.get("evidence_id", f"LS-DYNA-H112-{location}")),
            "baseline_model": str(case.get("baseline_model", "ls-dyna")),
            "source_file": str(source_path),
            "reference_histories": reference,
            "tolerances": tolerances,
        }
        if "dataset_id" in case:
            out_case["dataset_id"] = _nonempty_string(
                case["dataset_id"], name=f"case[{index}].dataset_id")
        out_cases.append(out_case)
        if location not in covered_locations:
            covered_locations.append(location)

    missing_locations = [
        location for location in REQUIRED_LOCATIONS
        if location not in covered_locations
    ]
    if missing_locations:
        raise ValueError(
            "manifest missing required H1-12 locations: "
            + ", ".join(missing_locations))

    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "provenance": provenance,
        "model_reference": model_reference,
        "metrics": list(REQUIRED_METRICS),
        "cases": out_cases,
    }


def write_validation_json(manifest_path: Path, output_path: Path):
    payload = convert_manifest(manifest_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def template_manifest_payload():
    return {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "certified_h112_contact_validation": False,
            "certification_id": "",
            "dataset_id": "",
            "validation_source": "ls_dyna_h112_baseline_template_pending_data",
            "owner": "",
            "revision": "",
        },
        "model_reference": dict(DEFAULT_MODEL_REFERENCE),
        "tolerances": {
            "default": {
                "max_relative_error": 0.15,
                "max_absolute_error": 0.0,
            }
        },
        "cases": [
            {
                "location": location,
                "source_file": f"{location}.csv",
                "metrics": list(REQUIRED_METRICS),
                "evidence_id": f"LS-DYNA-H112-{location}",
                "baseline_model": "ls-dyna",
            }
            for location in REQUIRED_LOCATIONS
        ],
    }


def write_template(output_dir: Path, *, overwrite=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "lsdyna_h112_reference_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} already exists")

    payload = template_manifest_payload()
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    header = ",".join(HISTORY_COLUMNS) + "\n"
    for location in REQUIRED_LOCATIONS:
        csv_path = output_dir / f"{location}.csv"
        if csv_path.exists() and not overwrite:
            raise FileExistsError(f"{csv_path} already exists")
        csv_path.write_text(header, encoding="utf-8")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write-template", type=Path,
                        help="directory to receive an LS-DYNA H1-12 manifest and CSV headers")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.write_template is not None:
        payload = write_template(args.write_template, overwrite=args.overwrite)
        print(json.dumps({
            "output_dir": str(args.write_template),
            "case_count": len(payload["cases"]),
            "schema_version": payload["schema_version"],
        }, indent=2))
        return 0
    if args.manifest is None or args.output is None:
        parser.error("--manifest and --output are required unless --write-template is used")
    payload = write_validation_json(args.manifest, args.output)
    print(json.dumps({
        "output": str(args.output),
        "case_count": len(payload["cases"]),
        "schema_version": payload["schema_version"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
