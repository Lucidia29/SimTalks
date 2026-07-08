import json

from scripts.drop_agent_loop import (
    build_lenovo_case_manifest,
    h112_contact_validation_scope_from_json,
    select_h117_cases,
)
from scripts.lsdyna_h112_validation_adapter import (
    HISTORY_COLUMNS,
    convert_manifest,
    write_validation_json,
    write_template,
)


LOCATIONS = (
    "front_edge",
    "rear_edge",
    "upside_down_front_edge",
    "upside_down_rear_edge",
)


def _write_lsdyna_csv(path, *, omit_column=None):
    columns = [
        "time_s",
        "sphere_block_force",
        "block_patch_force",
        "block_patch_active_contact_area_m2",
        "block_patch_mean_pressure_Pa",
        "block_patch_max_pressure_Pa",
        "block_rotation_norm_rad",
        "total_tracked_energy",
    ]
    if omit_column is not None:
        columns.remove(omit_column)
    rows = [
        {
            "time_s": 0.0,
            "sphere_block_force": 0.0,
            "block_patch_force": 0.0,
            "block_patch_active_contact_area_m2": 0.0,
            "block_patch_mean_pressure_Pa": 0.0,
            "block_patch_max_pressure_Pa": 0.0,
            "block_rotation_norm_rad": 0.0,
            "total_tracked_energy": 1.0,
        },
        {
            "time_s": 0.001,
            "sphere_block_force": 100.0,
            "block_patch_force": 90.0,
            "block_patch_active_contact_area_m2": 0.0025,
            "block_patch_mean_pressure_Pa": 40000.0,
            "block_patch_max_pressure_Pa": 50000.0,
            "block_rotation_norm_rad": 0.01,
            "total_tracked_energy": 1.02,
        },
    ]
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(str(row[col]) for col in columns))
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_manifest(path, *, bad_csv=False):
    for location in LOCATIONS:
        _write_lsdyna_csv(
            path.parent / f"{location}.csv",
            omit_column="block_patch_max_pressure_Pa"
            if bad_csv and location == "front_edge" else None,
        )
    path.write_text(json.dumps({
        "schema_version": "lsdyna_h112_reference_manifest_v1",
        "provenance": {
            "certified_h112_contact_validation": True,
            "certification_id": "LS-DYNA-H112-SMOKE-001",
            "dataset_id": "LS-DYNA-H112-SMOKE-DB-001",
            "validation_source": "ls_dyna_smoke_reference",
            "owner": "SimTalks V&V",
            "revision": "smoke",
        },
        "model_reference": {
            "h112_model": "contact-v6",
            "solver_model": (
                "rigid_sphere_block_six_dof_finite_face_contact_v6"),
        },
        "tolerances": {
            "default": {
                "max_relative_error": 0.15,
                "max_absolute_error": 1.0e-9,
            }
        },
        "cases": [
            {
                "location": location,
                "source_file": f"{location}.csv",
                "evidence_id": f"LS-DYNA-H112-{location}",
            }
            for location in LOCATIONS
        ],
    }), encoding="utf-8")


def test_lsdyna_h112_adapter_converts_csv_histories(tmp_path):
    manifest_file = tmp_path / "lsdyna_h112_manifest.json"
    output_file = tmp_path / "h112_validation.json"
    _write_manifest(manifest_file)

    payload = write_validation_json(manifest_file, output_file)

    assert payload["schema_version"] == "lenovo_h112_contact_validation_v1"
    assert payload["provenance"]["certified_h112_contact_validation"] is True
    assert len(payload["cases"]) == 4
    first = payload["cases"][0]
    assert first["location"] == "front_edge"
    assert first["reference_histories"]["time_s"] == [0.0, 0.001]
    assert first["reference_histories"]["max_nodal_contact_pressure"] == [
        0.0, 50000.0]
    assert first["tolerances"]["default"]["max_relative_error"] == 0.15

    case_manifest = build_lenovo_case_manifest(
        select_h117_cases(1, include_convertible=False),
        run_h112=True,
        h112_model="contact-v6",
        duration_s=0.001,
        record_interval=7,
    )
    scope = h112_contact_validation_scope_from_json(output_file, case_manifest)
    assert scope["metadata_ready"] is True
    assert scope["adequate_case_coverage"] is True
    assert scope["adequate_metric_coverage"] is True


def test_lsdyna_h112_adapter_rejects_missing_metric_column(tmp_path):
    manifest_file = tmp_path / "bad_lsdyna_h112_manifest.json"
    _write_manifest(manifest_file, bad_csv=True)

    try:
        convert_manifest(manifest_file)
    except ValueError as exc:
        assert "missing column for max_nodal_contact_pressure" in str(exc)
    else:
        raise AssertionError("missing LS-DYNA metric column should fail")


def test_lsdyna_h112_adapter_writes_template_and_converts_filled_histories(tmp_path):
    payload = write_template(tmp_path)

    manifest_file = tmp_path / "lsdyna_h112_reference_manifest.json"
    assert manifest_file.exists()
    assert payload["schema_version"] == "lsdyna_h112_reference_manifest_v1"
    assert [case["location"] for case in payload["cases"]] == list(LOCATIONS)

    for location in LOCATIONS:
        csv_file = tmp_path / f"{location}.csv"
        assert csv_file.exists()
        header = csv_file.read_text(encoding="utf-8").splitlines()[0]
        assert header.split(",") == list(HISTORY_COLUMNS)
        _write_lsdyna_csv(csv_file)

    output_file = tmp_path / "h112_validation.json"
    validation = write_validation_json(manifest_file, output_file)

    assert output_file.exists()
    assert validation["schema_version"] == "lenovo_h112_contact_validation_v1"
    assert validation["provenance"]["certified_h112_contact_validation"] is False
    assert len(validation["cases"]) == 4
    assert validation["cases"][0]["reference_histories"]["time_s"] == [0.0, 0.001]
