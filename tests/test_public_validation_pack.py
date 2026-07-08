import json

from scripts.public_validation_pack import (
    PACK_SCHEMA_VERSION,
    REPORT_SCHEMA_VERSION,
    validate_pack,
    write_report,
    write_template,
)


REGISTRY = "docs/drop_study/public_validation_case_registry.json"


def _write_csv(path):
    path.write_text(
        "\n".join([
            " time_s , experimental_g , lsdyna_g ",
            " 0.000 , 0.0 , 0.0 ",
            " 0.001 , 120.0 , 130.0 ",
            " 0.002 , 199.8 , 232.8 ",
            " 0.003 , 80.0 , 90.0 ",
        ]),
        encoding="utf-8",
    )


def _write_pack(path, *, provenance_label="academic_digitized_non_certified", final_ready=False):
    _write_csv(path.parent / "impact_acceleration.csv")
    payload = {
        "schema_version": PACK_SCHEMA_VERSION,
        "case_id": "3c_products_lsdyna_drop_public_pdf",
        "registry_file": REGISTRY,
        "provenance": {
            "label": provenance_label,
            "source_url": "https://www.dynalook.com/conferences/international-conf-2004/14-2.pdf",
            "digitization_status": "figure_digitized_smoke",
            "raw_data_public": False,
        },
        "metrics": [
            {
                "name": "impact_acceleration_g",
                "source_file": "impact_acceleration.csv",
                "x_column": "time_s",
                "value_column": "experimental_g",
                "comparison_column": "lsdyna_g",
                "acceptance": {
                    "peak_relative_error_max": 0.20,
                },
            }
        ],
        "limitations": [
            "public 3C drop case, not Lenovo H1-12 hard-block impact",
        ],
        "delivery_claim": {
            "final_h112_delivery_ready": final_ready,
            "allowed_usage": "public_analog_validation_only",
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_write_template_for_public_validation_case(tmp_path):
    out_dir = tmp_path / "template"

    manifest = write_template(
        REGISTRY,
        "3c_products_lsdyna_drop_public_pdf",
        out_dir,
    )

    manifest_path = out_dir / "public_validation_pack.json"
    assert manifest_path.exists()
    assert manifest["schema_version"] == PACK_SCHEMA_VERSION
    assert manifest["case_id"] == "3c_products_lsdyna_drop_public_pdf"
    assert manifest["delivery_claim"]["final_h112_delivery_ready"] is False
    for metric in manifest["metrics"]:
        assert (out_dir / metric["source_file"]).exists()


def test_validate_public_digitized_pack_reports_peak_error(tmp_path):
    manifest_path = tmp_path / "public_validation_pack.json"
    output_path = tmp_path / "public_validation_report.json"
    _write_pack(manifest_path)

    report = write_report(manifest_path, output_path, registry_path=REGISTRY)

    assert output_path.exists()
    assert report["schema_version"] == REPORT_SCHEMA_VERSION
    assert report["case_id"] == "3c_products_lsdyna_drop_public_pdf"
    assert report["registry_case_title"] == "Simulation and Verification of the Drop Test of 3C Products"
    assert report["passed"] is True
    assert report["final_h112_delivery_ready"] is False

    metric = report["metrics"][0]
    assert metric["summary"]["peak_abs"] == 199.8
    assert metric["comparison"]["summary"]["peak_abs"] == 232.8
    assert metric["comparison"]["peak_relative_error"] < 0.20


def test_validate_public_pack_rejects_certified_h112_claim(tmp_path):
    manifest_path = tmp_path / "public_validation_pack.json"
    _write_pack(manifest_path, provenance_label="certified_h112_contact_validation")

    try:
        validate_pack(manifest_path, registry_path=REGISTRY)
    except ValueError as exc:
        assert "cannot use provenance label" in str(exc)
    else:
        raise AssertionError("public validation pack should reject certified H1-12 provenance")


def test_validate_public_pack_rejects_final_delivery_claim(tmp_path):
    manifest_path = tmp_path / "public_validation_pack.json"
    _write_pack(manifest_path, final_ready=True)

    try:
        validate_pack(manifest_path, registry_path=REGISTRY)
    except ValueError as exc:
        assert "cannot claim final H1-12 delivery readiness" in str(exc)
    else:
        raise AssertionError("public validation pack should reject final delivery readiness")


def test_validate_public_pack_fails_out_of_tolerance_comparison(tmp_path):
    manifest_path = tmp_path / "public_validation_pack.json"
    _write_pack(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["metrics"][0]["acceptance"]["peak_relative_error_max"] = 0.01
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_pack(manifest_path, registry_path=REGISTRY)

    assert report["passed"] is False
    assert report["metrics"][0]["reasons"] == ["peak_relative_error_exceeds_limit"]


def test_validate_public_pack_warns_on_comparison_without_error_limit(tmp_path):
    manifest_path = tmp_path / "public_validation_pack.json"
    _write_pack(manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["metrics"][0]["acceptance"] = {}
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_pack(manifest_path, registry_path=REGISTRY)

    assert report["passed"] is True
    assert report["metrics"][0]["warnings"] == ["comparison_has_no_error_limit"]
