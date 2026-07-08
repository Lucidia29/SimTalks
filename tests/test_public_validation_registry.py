import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "docs" / "drop_study" / "public_validation_case_registry.json"


def _registry():
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def test_public_validation_registry_keeps_h112_as_internal_ppt_item():
    data = _registry()

    assert data["schema_version"] == "lenovo_drop_public_validation_registry_v1"
    assert "PPT remains the authority" in data["authority_note"]

    h112 = data["h112_primary_definition"]
    assert h112["internal_id"] == "H1-12"
    assert h112["is_public_standard"] is False
    assert h112["test_family"] == "localized weight drop impact on a resting electronic product"
    assert h112["nominal_impactor_mass_kg"] == 2.5
    assert h112["nominal_drop_height_m"] == 0.25
    assert h112["hard_block_size_mm"] == [100.0, 50.0, 20.0]


def test_public_validation_candidates_include_nearest_practical_sources():
    data = _registry()
    ids = {case["id"] for case in data["candidate_cases"]}

    assert {
        "notebook_cover_glass_lcd_whole_machine_ball_drop",
        "thin_glass_ball_drop_lsdyna_dic",
        "portable_device_hopkinson_impact",
        "3c_products_lsdyna_drop_public_pdf",
        "ansys_lsdyna_drop_test_smoke",
    }.issubset(ids)


def test_public_validation_candidates_never_claim_final_h112_delivery():
    data = _registry()

    for case in data["candidate_cases"]:
        assert case["provenance_label"] != "certified_h112_contact_validation"
        assert case["public_data_availability"] != "lenovo_h112_raw_histories_public"
        assert case["not_final_delivery_reason"]


def test_public_validation_registry_has_actionable_metrics_or_next_use():
    data = _registry()

    for case in data["candidate_cases"]:
        assert case["rank"] >= 1
        assert case["source_url"].startswith("https://")
        assert case["recommended_use"]
        metrics = case.get("usable_metrics_if_digitized") or case.get("usable_metrics_if_obtained") or case.get("usable_metrics_if_run")
        assert metrics
