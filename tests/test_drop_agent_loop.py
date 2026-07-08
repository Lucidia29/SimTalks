import json

import numpy as np

from scripts.drop_agent_loop import (
    _read_mesh_json,
    _read_mesh_npz,
    acceptance_scope_from_region_rules,
    build_lenovo_case_manifest,
    classify_risk,
    correlation_scope_from_json,
    h112_contact_assumption_diagnostics,
    h112_contact_pressure_diagnostics,
    h112_contact_validation_scope_from_json,
    h112_contact_validation_scope_with_response_comparison,
    load_region_risk_rules,
    make_proxy_fem,
    main,
    material_element_groups,
    material_risk_diagnostics,
    material_risk_rules_from_mesh,
    orient_nodes_for_drop,
    public_validation_scope_from_reports,
    proxy_named_regions,
    proxy_laptop_mesh,
    region_response_for_report,
    region_risk_diagnostics,
    region_response_summary,
    select_h117_cases,
    validate_named_regions,
)
from simtalks.solid.drop_study import DropStudyResult


def _write_mesh_npz(path, *, nodes, elems, regions=None, material=None,
                    provenance=None):
    payload = {
        "nodes": np.asarray(nodes, dtype=np.float64),
        "elements": np.asarray(elems, dtype=np.int64),
    }
    material = material or {}
    for key, field in (
        ("E", "material_E"),
        ("nu", "material_nu"),
        ("rho", "material_rho"),
        ("global_damping", "material_global_damping"),
        ("allowable_von_mises_Pa", "material_allowable_von_mises_Pa"),
        ("allowable_principal_tensile_stress_Pa",
         "material_allowable_principal_tensile_stress_Pa"),
    ):
        if key in material:
            payload[field] = np.asarray(material[key], dtype=np.float64)
    if regions is not None:
        names = list(regions)
        offsets = [0]
        node_ids = []
        for name in names:
            ids = np.asarray(regions[name], dtype=np.int64).reshape(-1)
            node_ids.extend(ids.tolist())
            offsets.append(len(node_ids))
        payload["region_names"] = np.asarray(names, dtype=np.str_)
        payload["region_offsets"] = np.asarray(offsets, dtype=np.int64)
        payload["region_node_ids"] = np.asarray(node_ids, dtype=np.int64)
    if provenance:
        field_map = {
            "geometry_source": "geometry_source",
            "certification_id": "geometry_certification_id",
            "product_id": "geometry_product_id",
            "mesh_source": "geometry_mesh_source",
            "component_region_source": "geometry_component_region_source",
            "revision": "geometry_revision",
        }
        if "certified_lenovo_geometry" in provenance:
            payload["geometry_certified_lenovo"] = np.asarray(
                int(bool(provenance["certified_lenovo_geometry"])),
                dtype=np.int64,
            )
        for key, field in field_map.items():
            if key in provenance:
                payload[field] = np.asarray(str(provenance[key]), dtype=np.str_)
    np.savez(path, **payload)


def _write_correlation_json(path, *, certified=True, standards=None,
                            certification_id="LENOVO-CORR-SMOKE-001",
                            dataset_id="LENOVO-DROP-CORR-SMOKE-DB-001",
                            correlation_source="contract_smoke_fixture"):
    provenance = {
        "certified_lenovo_correlation": certified,
        "owner": "Lenovo HWPA",
        "revision": "smoke",
    }
    if certification_id is not None:
        provenance["certification_id"] = certification_id
    if dataset_id is not None:
        provenance["dataset_id"] = dataset_id
    if correlation_source is not None:
        provenance["correlation_source"] = correlation_source
    if standards is None:
        standards = [
            {
                "standard": "H1-17 Bare System Drop Test",
                "test_count": 12,
                "max_response_error_pct": 12.0,
                "correlation_rating": "accepted",
            },
            {
                "standard": "H1-12 Weight Drop Test",
                "test_count": 4,
                "max_response_error_pct": 15.0,
                "correlation_rating": "accepted",
            },
        ]
    path.write_text(json.dumps({
        "schema_version": "lenovo_drop_correlation_v1",
        "provenance": provenance,
        "standards": standards,
    }), encoding="utf-8")


def _write_public_validation_report(
    path,
    *,
    passed=True,
    final_h112_delivery_ready=False,
    certified_h112_contact_validation=False,
    metric_warnings=None,
):
    metric_warnings = metric_warnings or []
    path.write_text(json.dumps({
        "schema_version": "lenovo_drop_public_validation_report_v1",
        "case_id": "3c_products_lsdyna_drop_public_pdf",
        "registry_case_title": "Simulation and Verification of the Drop Test of 3C Products",
        "source_url": "https://www.dynalook.com/conferences/international-conf-2004/14-2.pdf",
        "provenance": {
            "label": "academic_digitized_non_certified",
            "certified_h112_contact_validation": certified_h112_contact_validation,
        },
        "validation_usage": "public_analog_validation_only",
        "final_h112_delivery_ready": final_h112_delivery_ready,
        "metric_count": 1,
        "passed": passed,
        "metrics": [
            {
                "name": "impact_acceleration_g",
                "passed": passed,
                "warnings": metric_warnings,
            }
        ],
        "limitations": [
            "public 3C drop case, not Lenovo H1-12 hard-block impact",
        ],
    }), encoding="utf-8")


def _write_h112_contact_validation_json(
    path,
    *,
    certified=True,
    locations=None,
    metrics=None,
    certification_id="LENOVO-H112-CONTACT-SMOKE-001",
    dataset_id="LENOVO-H112-CONTACT-SMOKE-DB-001",
    validation_source="contract_smoke_fixture_not_real_validation",
    h112_model="contact-v6",
    solver_model="rigid_sphere_block_six_dof_finite_face_contact_v6",
    response_by_location=None,
    tolerances=None,
):
    provenance = {
        "certified_h112_contact_validation": certified,
        "owner": "Lenovo HWPA",
        "revision": "smoke",
    }
    if certification_id is not None:
        provenance["certification_id"] = certification_id
    if dataset_id is not None:
        provenance["dataset_id"] = dataset_id
    if validation_source is not None:
        provenance["validation_source"] = validation_source
    if locations is None:
        locations = [
            "front_edge",
            "rear_edge",
            "upside_down_front_edge",
            "upside_down_rear_edge",
        ]
    if metrics is None:
        metrics = [
            "sphere_block_force_time_history",
            "block_uut_force_time_history",
            "active_contact_area",
            "mean_contact_pressure",
            "max_nodal_contact_pressure",
            "block_rotation",
            "energy_balance",
        ]
    case_entries = []
    for location in locations:
        entry = {
            "location": location,
            "metrics": metrics,
            "evidence_id": f"H112-{location}",
        }
        if response_by_location and location in response_by_location:
            response = response_by_location[location]
            reference = {"time_s": response["time_s"]}
            reference.update(response["metrics"])
            entry["reference_histories"] = reference
            entry["tolerances"] = tolerances or {
                "default": {
                    "max_relative_error": 1.0e-9,
                    "max_absolute_error": 1.0e-9,
                }
            }
        case_entries.append(entry)
    path.write_text(json.dumps({
        "schema_version": "lenovo_h112_contact_validation_v1",
        "provenance": provenance,
        "model_reference": {
            "h112_model": h112_model,
            "solver_model": solver_model,
        },
        "metrics": metrics,
        "cases": case_entries,
    }), encoding="utf-8")


def _h112_response_by_location_from_report(report):
    out = {}
    for result in report["results"]:
        if result["standard_meta"]["standard"] != "H1-12 Weight Drop Test":
            continue
        location = result["standard_meta"]["location"]
        response = result["h112_contact_validation_response"]
        assert response["available"] is True
        assert response["finite"] is True
        out[location] = response
    return out


def _write_certified_delivery_mesh_json(path):
    nodes, elems = proxy_laptop_mesh()
    regions = {
        name: [int(value) for value in np.asarray(ids, dtype=np.int64)]
        for name, ids in proxy_named_regions(nodes).items()
    }
    elem_ids = (np.arange(elems.shape[0], dtype=np.int64) % 2).tolist()
    path.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "regions": regions,
        "materials": {
            "plastic_cover": {
                "E": 1.0e9,
                "nu": 0.35,
                "rho": 1100.0,
                "allowable_von_mises_Pa": 1.0e12,
            },
            "metal_frame": {
                "E": 8.0e9,
                "nu": 0.28,
                "rho": 2700.0,
                "allowable_von_mises_Pa": 1.0e12,
            },
        },
        "element_material_ids": elem_ids,
        "provenance": {
            "geometry_source": "lenovo_cad_export",
            "certified_lenovo_geometry": True,
            "certification_id": "LENOVO-GEOM-SMOKE-001",
            "product_id": "thinkpad_contract_smoke",
            "mesh_source": "certified_mesher_v1",
            "component_region_source": "plm_named_regions",
        },
        "material_failure_provenance": {
            "certified_material_failure": True,
            "certification_id": "LENOVO-MAT-SMOKE-001",
            "failure_model": "linear_allowable_failure_index_v1",
            "calibration_dataset_id": "LENOVO-MAT-DROP-SMOKE-DB-001",
            "material_source": "lenovo_material_database",
        },
    }), encoding="utf-8")


def _write_certified_region_rules_json(path):
    path.write_text(json.dumps({
        "acceptance_provenance": {
            "criteria_source": "lenovo_hwpa_acceptance_matrix",
            "certified_lenovo_acceptance": True,
            "certification_id": "LENOVO-ACCEPT-SMOKE-001",
            "standard_reference": "H1-12/H1-17",
            "owner": "Lenovo HWPA",
            "revision": "smoke",
        },
        "regions": {
            "lcd_panel": {
                "max_displacement_m": 1.0,
                "max_speed_mps": 1.0e6,
                "max_von_mises_Pa": 1.0e20,
            },
            "battery_pack": {
                "max_displacement_m": 1.0,
                "max_speed_mps": 1.0e6,
                "max_von_mises_Pa": 1.0e20,
            },
        },
    }), encoding="utf-8")


def test_orientation_changes_proxy_drop_geometry():
    nodes, _ = proxy_laptop_mesh()
    bottom = orient_nodes_for_drop(nodes, "bottom")
    right = orient_nodes_for_drop(nodes, "right")
    assert np.min(bottom[:, 2]) == 0.0
    assert np.min(right[:, 2]) == 0.0
    assert not np.allclose(bottom, right)


def test_proxy_named_regions_cover_h112_required_regions():
    nodes, _ = proxy_laptop_mesh()
    regions = validate_named_regions(proxy_named_regions(nodes),
                                     n_node=nodes.shape[0])
    assert regions["hard_block_front_edge"].size > 0
    assert regions["lcd_panel"].size > 0
    assert regions["battery_pack"].size > 0
    assert regions["hard_block_front_edge"].max() < nodes.shape[0]


def test_named_region_validation_fails_on_missing_region():
    nodes, _ = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    regions.pop("battery_pack")
    try:
        validate_named_regions(regions, n_node=nodes.shape[0])
    except ValueError as exc:
        assert "missing_named_regions" in str(exc)
        assert "battery_pack" in str(exc)
    else:
        raise AssertionError("missing battery_pack region should fail validation")


def test_drop_agent_loop_generates_lenovo_report(tmp_path):
    out = tmp_path / "agent_report.json"
    manifest_out = tmp_path / "case_manifest.json"
    audit_out = tmp_path / "delivery_audit.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--record-interval", "7",
        "--output", str(out),
        "--case-manifest-output", str(manifest_out),
        "--delivery-audit-output", str(audit_out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    audit = json.loads(audit_out.read_text(encoding="utf-8"))
    assert report["scenario"] == "lenovo_dropstudy_proxy_agent"
    assert report["case_count"] == 5
    assert report["case_manifest"]["schema_version"] == "lenovo_drop_case_manifest_v1"
    assert report["case_manifest"]["case_count"] == report["case_count"]
    assert manifest == report["case_manifest"]
    assert manifest["counts_by_standard"]["H1-12 Weight Drop Test"] == 4
    assert manifest["h112_model"] == "contact-v6"
    assert audit == report["delivery_readiness"]
    assert audit["schema_version"] == "lenovo_drop_delivery_readiness_v1"
    assert audit["verdict"] == "not_ready_for_final_delivery"
    assert audit["proxy_workflow_ready"] is True
    assert audit["final_delivery_ready"] is False
    audit_checks = {check["id"]: check for check in audit["checks"]}
    assert audit_checks["manifest_result_alignment"]["status"] == "pass"
    assert audit_checks["ppt_standard_case_coverage"]["status"] == "pass"
    assert audit_checks["real_lenovo_geometry"]["status"] == "missing"
    assert audit_checks["calibrated_acceptance_criteria"]["status"] == "missing"
    assert audit_checks["h112_full_body_contact_physics"]["status"] == "partial"
    assert audit_checks["h112_full_body_contact_physics"]["delivery_blocker"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "sphere_block_contact_present"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "six_dof_block_contact_present"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "small_angle_monitor_present"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "small_angle_assumption_ok"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "pressure_area_monitor_present"] is True
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "pressure_area_available_all_cases"] is True
    assert report["h112_contact_validation_scope"]["mode"] == (
        "missing_h112_contact_validation")
    assert report["h112_contact_validation_scope"][
        "certified_h112_contact_validation"] is False
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "certified_h112_contact_validation"] is False
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "h112_contact_validation_ready"] is False
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "h112_contact_validation_scope"]["missing_locations"] == [
            "front_edge",
            "rear_edge",
            "upside_down_front_edge",
            "upside_down_rear_edge",
        ]
    assert report["acceptance_scope"]["mode"] == "default_uncalibrated_proxy_limits"
    assert report["acceptance_scope"]["certified_lenovo_acceptance"] is False
    assert report["correlation_scope"]["mode"] == "missing_experimental_correlation"
    assert report["correlation_scope"]["certified_lenovo_correlation"] is False
    assert audit_checks["experimental_correlation"]["status"] == "missing"
    assert audit_checks["experimental_correlation"]["evidence"][
        "missing_standards"] == [
            "H1-17 Bare System Drop Test",
            "H1-12 Weight Drop Test",
        ]
    assert report["public_validation_scope"]["mode"] == (
        "missing_public_analog_validation")
    assert audit_checks["public_analog_validation_evidence"]["status"] == "missing"
    assert audit_checks["public_analog_validation_evidence"]["delivery_blocker"] is False
    blocking_ids = {gap["id"] for gap in audit["blocking_gaps"]}
    assert "real_lenovo_geometry" in blocking_ids
    assert "experimental_correlation" in blocking_ids
    manifest_by_id = {
        case["case_id"]: case for case in manifest["cases"]
    }
    assert {result["case_id"] for result in report["results"]} == set(manifest_by_id)
    for result in report["results"]:
        assert manifest_by_id[result["case_id"]]["execution_case_name"] == result["case"]
    assert report["region_rules_scope"] == "default_uncalibrated_proxy_limits"
    assert report["warnings"][0]["code"] == "uncalibrated_proxy_region_rules"
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "softened_target_contact_stiffness" in warning_codes
    assert "h112_contact_v6_unvalidated_six_dof_contact" in warning_codes
    softened = [warning for warning in report["warnings"]
                if warning["code"] == "softened_target_contact_stiffness"][0]
    assert {item["surface"] for item in softened["surfaces"]} >= {
        "steel_plate",
        "lauan_wood",
    }
    standards = {r["standard_meta"]["standard"] for r in report["results"]}
    assert "H1-17 Bare System Drop Test" in standards
    assert "H1-12 Weight Drop Test" in standards
    h117 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-17 Bare System Drop Test"][0]
    assert h117["region_response"]["lcd_panel"]["temporal_mode"] == "peak_over_steps"
    assert h117["region_risk_diagnostics"]["available"] is True
    h112_cases = [r for r in report["results"]
                  if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"]
    assert len(h112_cases) == 4
    assert {r["standard_meta"]["location"] for r in h112_cases} == {
        "front_edge",
        "rear_edge",
        "upside_down_front_edge",
        "upside_down_rear_edge",
    }
    h112 = h112_cases[0]
    assert h112["standard_meta"]["model"] == (
        "rigid_sphere_block_six_dof_finite_face_contact_v6")
    assert h112["standard_meta"]["impactor_mass_kg"] == 2.5
    assert h112["standard_meta"]["impactor_radius_m"] == 0.0425
    assert h112["standard_meta"]["drop_height_m"] == 0.25
    assert h112["standard_meta"]["block_size_m"] == [0.1, 0.05, 0.02]
    assert h112["standard_meta"]["load_region"] in {
        "hard_block_front_edge",
        "hard_block_rear_edge",
    }
    assert h112["standard_meta"]["block_patch_contact_model"] == (
        "six_dof_sphere_block_surface_area_contact_v6")
    assert h112["standard_meta"]["impactor_contact_model"] == (
        "spherical_impactor_top_face_contact_v6")
    assert h112["standard_meta"]["sphere_block_contact_enabled"] is True
    assert h112["standard_meta"]["block_patch_contact_weighting"] in {
        "surface_tributary_area_v6",
        "uniform_node_area_fallback_v6",
    }
    assert h112["standard_meta"]["block_patch_contact_area_total_m2"] >= 0.0
    assert h112["standard_meta"]["block_rotation_enabled"] is True
    assert h112["standard_meta"]["block_six_dof_enabled"] is True
    assert h112["standard_meta"]["block_tangential_penalty_enabled"] is True
    assert h112["standard_meta"]["block_rotational_inertia_axis1_kgm2"] > 0.0
    assert h112["standard_meta"]["block_rotational_inertia_axis3_kgm2"] > 0.0
    assert h112["standard_meta"]["contact_node_count"] >= h112["standard_meta"]["load_node_count"]
    assert "battery_pack" in h112["standard_meta"]["required_named_regions"]
    assert h112["region_response"]["lcd_panel"]["node_count"] > 0
    assert h112["region_response"]["battery_pack"]["node_count"] > 0
    assert "max_von_mises_Pa" in h112["region_response"]["lcd_panel"]
    assert h112["region_response"]["lcd_panel"]["temporal_mode"] == "peak_over_steps"
    assert h112["region_risk_diagnostics"]["available"] is True
    assert h112["region_risk_diagnostics"]["risk_count"] == 0
    assert h112["max_penetration_m"] >= 0.0
    assert h112["energy_diagnostics"]["available"] is True
    assert h112["energy_diagnostics"]["finite"] is True
    assert h112["energy_diagnostics"]["initial_total_tracked_energy_J"] > 0.0
    assert "max_positive_relative_growth" in h112["energy_diagnostics"]
    assumptions = h112["h112_contact_assumption_diagnostics"]
    assert assumptions["available"] is True
    assert assumptions["finite"] is True
    assert assumptions["block_six_dof_enabled"] is True
    assert assumptions["small_angle_assumption_ok"] is True
    assert assumptions["penalty_energy_components_available"] is True
    assert assumptions["max_tangential_spring_energy_fraction"] >= 0.0
    pressure = h112["h112_contact_pressure_diagnostics"]
    assert pressure["available"] is True
    assert pressure["finite"] is True
    assert pressure["pressure_area_available"] is True
    assert pressure["max_nodal_contact_pressure_Pa"] >= 0.0
    assert pressure["max_active_contact_area_m2"] >= 0.0
    assert "suggestions" in h112


def test_drop_agent_loop_accepts_public_analog_validation_report(tmp_path):
    public_report_file = tmp_path / "public_validation_report.json"
    out = tmp_path / "agent_report_public_validation.json"
    _write_public_validation_report(public_report_file)

    rc = main([
        "--limit-h117", "1",
        "--duration", "0.001",
        "--record-interval", "7",
        "--public-validation-report-json", str(public_report_file),
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scope = report["public_validation_scope"]
    assert scope["mode"] == "public_analog_validation_v1"
    assert scope["report_count"] == 1
    assert scope["passed_report_count"] == 1
    assert scope["all_public_analog_reports_passed"] is True
    assert scope["final_h112_delivery_ready"] is False
    assert scope["delivery_ready"] is False

    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    public_check = audit_checks["public_analog_validation_evidence"]
    assert public_check["status"] == "pass"
    assert public_check["delivery_blocker"] is False
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "public_analog_validation_evidence" not in blocking_ids


def test_public_validation_scope_rejects_final_delivery_claim(tmp_path):
    public_report_file = tmp_path / "bad_public_validation_report.json"
    _write_public_validation_report(
        public_report_file,
        final_h112_delivery_ready=True,
    )

    try:
        public_validation_scope_from_reports([public_report_file])
    except ValueError as exc:
        assert "cannot claim final H1-12 delivery readiness" in str(exc)
    else:
        raise AssertionError("public analog report should reject final delivery claims")


def test_public_validation_scope_rejects_certified_h112_claim(tmp_path):
    public_report_file = tmp_path / "bad_public_validation_report.json"
    _write_public_validation_report(
        public_report_file,
        certified_h112_contact_validation=True,
    )

    try:
        public_validation_scope_from_reports([public_report_file])
    except ValueError as exc:
        assert "cannot claim certified H1-12 contact validation" in str(exc)
    else:
        raise AssertionError("public analog report should reject certified H1-12 claims")


def test_case_manifest_full_lenovo_standard_coverage_without_running_solver():
    h117_specs = select_h117_cases(limit=0, include_convertible=True)
    manifest = build_lenovo_case_manifest(
        h117_specs,
        run_h112=True,
        h112_model="contact-v4",
        duration_s=0.004,
        record_interval=5,
    )
    assert manifest["schema_version"] == "lenovo_drop_case_manifest_v1"
    assert manifest["case_count"] == 120
    assert manifest["counts_by_standard"] == {
        "H1-17 Bare System Drop Test": 84,
        "H1-17 TCO Corner Drop": 32,
        "H1-12 Weight Drop Test": 4,
    }
    assert manifest["counts_by_run_path"]["run_fem_drop_study"] == 116
    assert manifest["counts_by_run_path"]["run_weight_drop_contact"] == 4
    case_ids = [case["case_id"] for case in manifest["cases"]]
    assert len(case_ids) == len(set(case_ids))
    h112_cases = [
        case for case in manifest["cases"]
        if case["standard"] == "H1-12 Weight Drop Test"
    ]
    assert {case["location"] for case in h112_cases} == {
        "front_edge",
        "rear_edge",
        "upside_down_front_edge",
        "upside_down_rear_edge",
    }
    assert all(
        case["solver_model"] == "rigid_impactor_block_surface_area_rotation_contact_v4"
        for case in h112_cases
    )
    assert all(
        case["contact_weighting_contract"]
        == "surface_tributary_area_v4_or_uniform_node_area_fallback_v4"
        for case in h112_cases
    )
    assert all(case["surface"] == "steel_plate" for case in h112_cases)
    assert all("max_penetration_m" in case["expected_outputs"] for case in h112_cases)
    assert all("energy_diagnostics" in case["expected_outputs"] for case in h112_cases)
    assert all("execution_case_name" in case for case in manifest["cases"])
    assert "battery_pack" in h112_cases[0]["required_named_regions"]
    assert "no_glass_crack" in h112_cases[0]["acceptance"]


def test_region_response_summary_reports_motion_by_region():
    fem = make_proxy_fem("bottom")
    regions = validate_named_regions(proxy_named_regions(fem.positions()),
                                     n_node=fem.n_node)
    initial = fem.positions().copy()
    fem.set_velocity(np.ones((fem.n_node, 3)))
    summary = region_response_summary(fem, regions, initial)
    assert summary["lcd_panel"]["node_count"] == len(regions["lcd_panel"])
    assert summary["lcd_panel"]["max_speed_mps"] > 0.0
    assert summary["lcd_panel"]["max_von_mises_Pa"] >= 0.0


def test_region_response_for_report_prefers_temporal_peak():
    fem = make_proxy_fem("bottom")
    regions = validate_named_regions(proxy_named_regions(fem.positions()),
                                     n_node=fem.n_node)
    initial = fem.positions().copy()
    result = DropStudyResult(
        case_name="fake_temporal_region",
        dt=1.0e-6,
        steps=1,
        peak_contact_force=1.0,
        max_penetration=0.0,
        peak_acceleration=1.0,
        peak_von_mises=1.0,
        final_kinetic_energy=0.0,
        final_strain_energy=0.0,
        histories={
            "region_response_peak": {
                "lcd_panel": {
                    "node_count": 3,
                    "max_displacement_m": 0.123,
                    "mean_displacement_m": 0.050,
                    "max_speed_mps": 9.0,
                    "mean_speed_mps": 4.0,
                    "max_von_mises_Pa": 456.0,
                    "mean_von_mises_Pa": 100.0,
                    "temporal_mode": "peak_over_steps",
                }
            }
        },
    )
    response = region_response_for_report(result, fem, regions, initial)
    assert response["lcd_panel"]["max_displacement_m"] == 0.123
    assert response["lcd_panel"]["max_von_mises_Pa"] == 456.0


def test_region_risk_diagnostics_flags_region_thresholds():
    response = {
        "lcd_panel": {
            "node_count": 4,
            "max_displacement_m": 2.0e-3,
            "mean_displacement_m": 1.0e-3,
            "max_speed_mps": 0.5,
            "mean_speed_mps": 0.1,
            "max_von_mises_Pa": 42.0,
            "mean_von_mises_Pa": 21.0,
        }
    }
    rules = {
        "lcd_panel": {
            "max_displacement_m": 1.0e-3,
            "suggestion": "add LCD edge sponge",
        }
    }
    diag = region_risk_diagnostics(response, rules)
    assert diag["risk_count"] == 1
    assert diag["risks"][0]["region"] == "lcd_panel"
    assert diag["risks"][0]["reason"] == "region_displacement_proxy_exceeds_limit"
    assert diag["risks"][0]["suggestion"] == "add LCD edge sponge"


def test_region_risk_diagnostics_flags_region_stress_thresholds():
    response = {
        "top_cover": {
            "node_count": 4,
            "max_displacement_m": 0.0,
            "mean_displacement_m": 0.0,
            "max_speed_mps": 0.0,
            "mean_speed_mps": 0.0,
            "max_von_mises_Pa": 123.0,
            "mean_von_mises_Pa": 40.0,
        }
    }
    rules = {
        "top_cover": {
            "max_von_mises_Pa": 100.0,
            "suggestion": "strengthen top cover",
        }
    }
    diag = region_risk_diagnostics(response, rules)
    assert diag["risk_count"] == 1
    assert diag["risks"][0]["metric"] == "max_von_mises_Pa"
    assert diag["risks"][0]["reason"] == "region_stress_proxy_exceeds_limit"


def test_drop_agent_loop_keeps_equivalent_h112_fallback(tmp_path):
    out = tmp_path / "agent_report_equivalent.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--h112-model", "equivalent",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112_cases = [r for r in report["results"]
                  if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"]
    assert len(h112_cases) == 4
    h112 = h112_cases[0]
    assert h112["standard_meta"]["model"] == "equivalent_half_sine_force_v0"
    assert h112["standard_meta"]["impulse_Ns"] > 0.0
    assert h112["region_response"]["lcd_panel"]["temporal_mode"] == "peak_over_steps"
    assert "max_von_mises_Pa" in h112["region_response"]["lcd_panel"]
    assert h112["energy_diagnostics"]["available"] is False
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["h112_full_body_contact_physics"]["status"] == "missing"
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "h112_model_is_proxy"] is True


def test_drop_agent_loop_keeps_contact_v1_fallback(tmp_path):
    out = tmp_path / "agent_report_contact_v1.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--h112-model", "contact-v1",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["standard_meta"]["model"] == "rigid_impactor_block_patch_contact_v1"
    assert h112["standard_meta"]["block_patch_contact_model"] == "uniform_patch_v1"
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["h112_full_body_contact_physics"]["status"] == "missing"
    assert audit_checks["h112_full_body_contact_physics"]["evidence"][
        "h112_model_is_proxy"] is True


def test_drop_agent_loop_keeps_contact_v2_fallback(tmp_path):
    out = tmp_path / "agent_report_contact_v2.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--h112-model", "contact-v2",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["standard_meta"]["model"] == (
        "rigid_impactor_block_spatial_footprint_contact_v2")
    assert h112["standard_meta"]["block_patch_contact_model"] == "spatial_footprint_v2"
    assert h112["standard_meta"]["block_rotation_enabled"] is False
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "h112_rigid_block_no_rotation" in warning_codes


def test_drop_agent_loop_keeps_contact_v3_fallback(tmp_path):
    out = tmp_path / "agent_report_contact_v3.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--h112-model", "contact-v3",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["standard_meta"]["model"] == (
        "rigid_impactor_block_spatial_rotation_contact_v3")
    assert h112["standard_meta"]["block_patch_contact_model"] == "spatial_footprint_rotation_v3"
    assert h112["standard_meta"]["block_patch_contact_weighting"] == "uniform_node_footprint_v2"
    assert h112["standard_meta"]["block_rotation_enabled"] is True
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "h112_contact_v3_limited_rigid_body" in warning_codes


def test_drop_agent_loop_keeps_contact_v5_fallback(tmp_path):
    out = tmp_path / "agent_report_contact_v5.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--h112-model", "contact-v5",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["standard_meta"]["model"] == (
        "rigid_sphere_block_surface_area_rotation_contact_v5")
    assert h112["standard_meta"]["block_patch_contact_model"] == (
        "sphere_block_surface_area_rotation_v5")
    assert h112["standard_meta"]["block_six_dof_enabled"] is False
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "h112_contact_v5_reduced_body_contact" in warning_codes


def test_drop_agent_loop_accepts_regions_json_override(tmp_path):
    fem = make_proxy_fem("bottom")
    regions = proxy_named_regions(fem.positions())
    regions_file = tmp_path / "regions.json"
    regions_file.write_text(json.dumps({"regions": regions}), encoding="utf-8")
    out = tmp_path / "agent_report_regions.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--regions-json", str(regions_file),
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["standard_meta"]["load_region"] == "hard_block_front_edge"
    assert h112["region_response"]["structural_frame"]["node_count"] > 0


def test_drop_agent_loop_accepts_mesh_json_with_regions(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(orient_nodes_for_drop(nodes, "bottom"))
    mesh_file = tmp_path / "mesh.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
        "regions": regions,
    }), encoding="utf-8")
    out = tmp_path / "agent_report_mesh.json"
    rc = main([
        "--mesh-json", str(mesh_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["case_count"] == 5
    assert "external Tet4 mesh JSON" in report["model_scope"]
    assert report["geometry_scope"]["mode"] == "external_tet4_mesh"
    assert report["geometry_scope"]["certified_lenovo_geometry"] is False
    h112_cases = [r for r in report["results"]
                  if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"]
    assert len(h112_cases) == 4
    assert h112_cases[0]["region_response"]["lcd_panel"]["node_count"] > 0


def test_drop_agent_loop_accepts_certified_geometry_provenance_json(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    mesh_file = tmp_path / "certified_mesh.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
        "regions": regions,
        "provenance": {
            "geometry_source": "lenovo_cad_export",
            "certified_lenovo_geometry": True,
            "certification_id": "LENOVO-GEOM-001",
            "product_id": "thinkpad_proxy_contract",
            "mesh_source": "certified_mesher_v1",
            "component_region_source": "plm_named_regions",
        },
    }), encoding="utf-8")
    out = tmp_path / "agent_report_certified_geometry.json"
    rc = main([
        "--mesh-json", str(mesh_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    geometry = report["geometry_scope"]
    assert geometry["certified_lenovo_geometry"] is True
    assert geometry["certification_id"] == "LENOVO-GEOM-001"
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["real_lenovo_geometry"]["status"] == "pass"
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "real_lenovo_geometry" not in blocking_ids
    assert "experimental_correlation" in blocking_ids


def test_mesh_json_certified_geometry_requires_certification_id(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "bad_certified_mesh.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
        "provenance": {
            "geometry_source": "lenovo_cad_export",
            "certified_lenovo_geometry": True,
        },
    }), encoding="utf-8")
    try:
        _read_mesh_json(mesh_file)
    except ValueError as exc:
        assert "requires certification_id" in str(exc)
    else:
        raise AssertionError("certified geometry without id should fail")


def test_mesh_json_accepts_geometry_prefixed_provenance_aliases(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "alias_certified_mesh.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
        "geometry_provenance": {
            "geometry_source": "lenovo_cad_export",
            "geometry_certified_lenovo": 1,
            "geometry_certification_id": "LENOVO-GEOM-ALIAS-001",
            "geometry_product_id": "thinkpad_alias_contract",
        },
    }), encoding="utf-8")
    _, _, _, material = _read_mesh_json(mesh_file)
    provenance = material["_mesh_provenance"]
    assert provenance["certified_lenovo_geometry"] is True
    assert provenance["certification_id"] == "LENOVO-GEOM-ALIAS-001"
    assert provenance["product_id"] == "thinkpad_alias_contract"


def test_mesh_npz_rejects_bad_geometry_certification_flag(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "bad_geometry_flag.npz"
    _write_mesh_npz(
        mesh_file,
        nodes=nodes,
        elems=elems,
        material={"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
    )
    with np.load(mesh_file, allow_pickle=False) as base:
        payload = {name: base[name] for name in base.files}
    payload["geometry_certified_lenovo"] = np.asarray(2, dtype=np.int64)
    np.savez(mesh_file, **payload)
    try:
        _read_mesh_npz(mesh_file)
    except ValueError as exc:
        assert "must be 0 or 1" in str(exc)
    else:
        raise AssertionError("invalid geometry certification flag should fail")


def test_drop_agent_loop_accepts_mesh_npz_with_regions(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    mesh_file = tmp_path / "mesh.npz"
    _write_mesh_npz(
        mesh_file,
        nodes=nodes,
        elems=elems,
        regions=regions,
        material={"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
        provenance={
            "geometry_source": "lenovo_cad_export",
            "certified_lenovo_geometry": True,
            "certification_id": "LENOVO-NPZ-GEOM-001",
            "product_id": "thinkpad_npz_proxy_contract",
        },
    )
    _, _, loaded_regions, material = _read_mesh_npz(mesh_file)
    assert isinstance(loaded_regions["lcd_panel"], np.ndarray)
    assert material["E"] == 2.0e9
    assert material["_mesh_provenance"]["certified_lenovo_geometry"] is True
    assert material["_mesh_provenance"]["certification_id"] == "LENOVO-NPZ-GEOM-001"
    out = tmp_path / "agent_report_mesh_npz.json"
    rc = main([
        "--mesh-npz", str(mesh_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["case_count"] == 5
    assert "external Tet4 mesh NPZ" in report["model_scope"]
    assert report["geometry_scope"]["certified_lenovo_geometry"] is True
    h117 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-17 Bare System Drop Test"][0]
    assert h117["region_response"]["lcd_panel"]["temporal_mode"] == "peak_over_steps"
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["region_response"]["lcd_panel"]["node_count"] > 0


def test_drop_agent_loop_reports_elementwise_multi_material_npz(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    elem_ids = np.arange(elems.shape[0], dtype=np.int64) % 2
    mesh_file = tmp_path / "multi_material_mesh.npz"
    _write_mesh_npz(mesh_file, nodes=nodes, elems=elems, regions=regions)
    with np.load(mesh_file, allow_pickle=False) as base:
        payload = {name: base[name] for name in base.files}
    payload.update({
        "material_names": np.asarray(["plastic_cover", "metal_frame"], dtype=np.str_),
        "material_E": np.asarray([1.0e9, 8.0e9], dtype=np.float64),
        "material_nu": np.asarray([0.35, 0.28], dtype=np.float64),
        "material_rho": np.asarray([1100.0, 2700.0], dtype=np.float64),
        "material_global_damping": np.asarray([0.0, 0.0], dtype=np.float64),
        "element_material_ids": elem_ids,
    })
    np.savez(mesh_file, **payload)

    _, _, _, material = _read_mesh_npz(mesh_file)
    assert material["_material_mode"] == "elementwise_isotropic_v1"
    assert material["_material_count"] == 2
    assert material["E"].shape == (elems.shape[0],)
    assert set(np.unique(material["E"])) == {1.0e9, 8.0e9}
    assert 1.0e9 < material["_effective_E"] < 8.0e9
    assert abs(sum(material["_material_volume_fractions"]) - 1.0) < 1.0e-12

    out = tmp_path / "agent_report_multi_material_npz.json"
    rc = main([
        "--mesh-npz", str(mesh_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["material_scope"]["mode"] == "elementwise_isotropic_v1"
    assert report["material_scope"]["material_count"] == 2
    assert "element-wise" in report["material_scope"]["solver_material_note"]
    assert report["material_scope"]["E_voigt_bound"] == report["material_scope"]["E"]
    assert report["material_scope"]["E_reuss_bound"] < report["material_scope"]["E"]
    assert report["material_scope"]["stiffness_contrast"] == 8.0
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "homogenized_multi_material_solver" not in warning_codes


def test_drop_agent_loop_material_allowables_can_trigger_risk(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    elem_ids = np.arange(elems.shape[0], dtype=np.int64) % 2
    mesh_file = tmp_path / "multi_material_allowables.npz"
    _write_mesh_npz(mesh_file, nodes=nodes, elems=elems, regions=regions)
    with np.load(mesh_file, allow_pickle=False) as base:
        payload = {name: base[name] for name in base.files}
    payload.update({
        "material_names": np.asarray(["plastic_cover", "metal_frame"], dtype=np.str_),
        "material_E": np.asarray([1.0e9, 8.0e9], dtype=np.float64),
        "material_nu": np.asarray([0.35, 0.28], dtype=np.float64),
        "material_rho": np.asarray([1100.0, 2700.0], dtype=np.float64),
        "element_material_ids": elem_ids,
        "material_allowable_von_mises_Pa": np.asarray([1.0e-9, 1.0e12],
                                                       dtype=np.float64),
    })
    np.savez(mesh_file, **payload)

    mesh_data = _read_mesh_npz(mesh_file)
    groups = material_element_groups(mesh_data)
    rules = material_risk_rules_from_mesh(mesh_data)
    assert set(groups) == {"plastic_cover", "metal_frame"}
    assert rules["plastic_cover"]["max_von_mises_Pa"] == 1.0e-9

    out = tmp_path / "agent_report_material_risk.json"
    rc = main([
        "--mesh-npz", str(mesh_file),
        "--limit-h117", "1",
        "--duration", "0.002",
        "--stress-limit", "1e20",
        "--acceleration-limit", "1e20",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    result = report["results"][0]
    assert result["material_response"]["plastic_cover"]["temporal_mode"] == "peak_over_steps"
    assert result["material_risk_diagnostics"]["available"] is True
    assert result["material_risk_diagnostics"]["rule_count"] == 2
    assert result["material_risk_diagnostics"]["risk_count"] >= 1
    assert result["status"] == "risk"
    assert "material_allowable_proxy_exceeds_limit" in result["reasons"]
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncalibrated_material_failure_rules" in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    material_check = audit_checks["material_allowables_and_failure"]
    assert material_check["status"] == "partial"
    assert material_check["evidence"]["material_allowable_rules_present"] is True
    assert material_check["evidence"]["certified_material_failure"] is False


def test_drop_agent_loop_certified_material_failure_provenance_closes_material_audit(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    regions = proxy_named_regions(nodes)
    elem_ids = np.arange(elems.shape[0], dtype=np.int64) % 2
    mesh_file = tmp_path / "certified_material_failure.npz"
    _write_mesh_npz(mesh_file, nodes=nodes, elems=elems, regions=regions)
    with np.load(mesh_file, allow_pickle=False) as base:
        payload = {name: base[name] for name in base.files}
    payload.update({
        "material_names": np.asarray(["plastic_cover", "metal_frame"], dtype=np.str_),
        "material_E": np.asarray([1.0e9, 8.0e9], dtype=np.float64),
        "material_nu": np.asarray([0.35, 0.28], dtype=np.float64),
        "material_rho": np.asarray([1100.0, 2700.0], dtype=np.float64),
        "element_material_ids": elem_ids,
        "material_allowable_von_mises_Pa": np.asarray([1.0e12, 1.0e12],
                                                       dtype=np.float64),
        "material_failure_certified_lenovo": np.asarray(1, dtype=np.int64),
        "material_failure_certification_id": np.asarray(
            "LENOVO-MAT-001", dtype=np.str_),
        "material_failure_source": np.asarray(
            "lenovo_material_database", dtype=np.str_),
        "material_failure_model": np.asarray(
            "linear_allowable_failure_index_v1", dtype=np.str_),
        "material_failure_calibration_dataset_id": np.asarray(
            "LENOVO-MAT-DROP-DB-001", dtype=np.str_),
    })
    np.savez(mesh_file, **payload)

    out = tmp_path / "agent_report_certified_material.json"
    rc = main([
        "--mesh-npz", str(mesh_file),
        "--limit-h117", "1",
        "--duration", "0.001",
        "--stress-limit", "1e20",
        "--acceleration-limit", "1e20",
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    failure_scope = report["material_scope"]["failure_scope"]
    assert failure_scope["mode"] == "certified_material_failure_v1"
    assert failure_scope["certified_material_failure"] is True
    assert failure_scope["certification_id"] == "LENOVO-MAT-001"
    assert failure_scope["failure_model"] == "linear_allowable_failure_index_v1"
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncalibrated_material_failure_rules" not in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["material_allowables_and_failure"]["status"] == "pass"
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "material_allowables_and_failure" not in blocking_ids
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"


def test_mesh_json_certified_material_failure_requires_required_evidence(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "bad_material_failure.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {
            "E": 2.0e9,
            "nu": 0.30,
            "rho": 1200.0,
            "allowable_von_mises_Pa": 4.0e7,
        },
        "material_failure_provenance": {
            "certified_material_failure": True,
            "certification_id": "LENOVO-MAT-001",
            "calibration_dataset_id": "LENOVO-MAT-DROP-DB-001",
        },
    }), encoding="utf-8")
    try:
        _read_mesh_json(mesh_file)
    except ValueError as exc:
        assert "requires failure_model" in str(exc)
    else:
        raise AssertionError("certified material failure without model should fail")


def test_correlation_certification_requires_dataset_id(tmp_path):
    manifest = build_lenovo_case_manifest(
        select_h117_cases(1, include_convertible=False),
        run_h112=True,
        h112_model="contact-v5",
        duration_s=0.001,
        record_interval=7,
    )
    correlation_file = tmp_path / "bad_correlation.json"
    _write_correlation_json(correlation_file, dataset_id=None)

    try:
        correlation_scope_from_json(correlation_file, manifest)
    except ValueError as exc:
        assert "requires dataset_id" in str(exc)
    else:
        raise AssertionError("certified correlation without dataset should fail")


def test_correlation_ignores_extra_nonexecuted_standard_coverage(tmp_path):
    manifest = build_lenovo_case_manifest(
        select_h117_cases(1, include_convertible=False),
        run_h112=True,
        h112_model="contact-v5",
        duration_s=0.001,
        record_interval=7,
    )
    correlation_file = tmp_path / "correlation_with_extra_standard.json"
    _write_correlation_json(correlation_file, standards=[
        {
            "standard": "H1-17 Bare System Drop Test",
            "test_count": 12,
            "max_response_error_pct": 12.0,
            "correlation_rating": "accepted",
        },
        {
            "standard": "H1-12 Weight Drop Test",
            "test_count": 4,
            "max_response_error_pct": 15.0,
            "correlation_rating": "accepted",
        },
        {
            "standard": "future_nonexecuted_standard",
            "test_count": 1,
            "max_response_error_pct": 20.0,
            "correlation_rating": "not_used_by_current_manifest",
        },
    ])

    scope = correlation_scope_from_json(correlation_file, manifest)

    assert scope["adequate_standard_coverage"] is True
    assert scope["missing_standards"] == []
    assert "future_nonexecuted_standard" in scope["covered_standards"]


def test_drop_agent_loop_uncertified_correlation_remains_delivery_blocker(tmp_path):
    correlation_file = tmp_path / "uncertified_correlation.json"
    _write_correlation_json(correlation_file, certified=False)
    out = tmp_path / "agent_report_uncertified_correlation.json"

    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--correlation-json", str(correlation_file),
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["correlation_scope"]["mode"] == "partial_experimental_correlation_v1"
    assert report["correlation_scope"]["certified_lenovo_correlation"] is False
    assert report["correlation_scope"]["adequate_standard_coverage"] is True
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncertified_experimental_correlation" in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["experimental_correlation"]["status"] == "partial"
    assert audit_checks["experimental_correlation"]["delivery_blocker"] is True
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "experimental_correlation" in blocking_ids


def test_drop_agent_loop_certified_correlation_requires_executed_standard_coverage(tmp_path):
    correlation_file = tmp_path / "h117_only_correlation.json"
    _write_correlation_json(correlation_file, standards=[{
        "standard": "H1-17",
        "test_count": 12,
        "max_response_error_pct": 12.0,
        "correlation_rating": "accepted",
    }])
    out = tmp_path / "agent_report_h117_only_correlation.json"

    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--correlation-json", str(correlation_file),
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["correlation_scope"]["certified_lenovo_correlation"] is True
    assert report["correlation_scope"]["adequate_standard_coverage"] is False
    assert report["correlation_scope"]["missing_standards"] == [
        "H1-12 Weight Drop Test"
    ]
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["experimental_correlation"]["status"] == "partial"
    assert audit_checks["experimental_correlation"]["delivery_blocker"] is True


def test_drop_agent_loop_certified_correlation_closes_experimental_audit(tmp_path):
    correlation_file = tmp_path / "certified_correlation.json"
    _write_correlation_json(correlation_file)
    out = tmp_path / "agent_report_certified_correlation.json"

    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--correlation-json", str(correlation_file),
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["correlation_scope"]["mode"] == "certified_experimental_correlation_v1"
    assert report["correlation_scope"]["certified_lenovo_correlation"] is True
    assert report["correlation_scope"]["adequate_standard_coverage"] is True
    assert report["correlation_scope"]["provenance"]["certification_id"] == (
        "LENOVO-CORR-SMOKE-001")
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncertified_experimental_correlation" not in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["experimental_correlation"]["status"] == "pass"
    assert audit_checks["experimental_correlation"]["delivery_blocker"] is False
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "experimental_correlation" not in blocking_ids
    assert "h112_full_body_contact_physics" in blocking_ids
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"


def test_h112_contact_validation_certification_requires_dataset_id(tmp_path):
    manifest = build_lenovo_case_manifest(
        select_h117_cases(1, include_convertible=False),
        run_h112=True,
        h112_model="contact-v6",
        duration_s=0.001,
        record_interval=7,
    )
    validation_file = tmp_path / "bad_h112_contact_validation.json"
    _write_h112_contact_validation_json(validation_file, dataset_id=None)

    try:
        h112_contact_validation_scope_from_json(validation_file, manifest)
    except ValueError as exc:
        assert "requires dataset_id" in str(exc)
    else:
        raise AssertionError(
            "certified H1-12 contact validation without dataset should fail")


def test_h112_contact_validation_rejects_string_certified_flag(tmp_path):
    manifest = build_lenovo_case_manifest(
        select_h117_cases(1, include_convertible=False),
        run_h112=True,
        h112_model="contact-v6",
        duration_s=0.001,
        record_interval=7,
    )
    validation_file = tmp_path / "string_flag_h112_contact_validation.json"
    _write_h112_contact_validation_json(validation_file)
    payload = json.loads(validation_file.read_text(encoding="utf-8"))
    payload["provenance"]["certified_h112_contact_validation"] = "true"
    validation_file.write_text(json.dumps(payload), encoding="utf-8")

    try:
        h112_contact_validation_scope_from_json(validation_file, manifest)
    except ValueError as exc:
        assert "must be a boolean" in str(exc)
    else:
        raise AssertionError(
            "string H1-12 contact validation certification flag should fail")


def test_drop_agent_loop_partial_h112_contact_validation_remains_blocker(tmp_path):
    validation_file = tmp_path / "partial_h112_contact_validation.json"
    _write_h112_contact_validation_json(
        validation_file,
        locations=["front_edge", "rear_edge", "upside_down_front_edge"],
        metrics=[
            "sphere_block_force_time_history",
            "block_uut_force_time_history",
            "active_contact_area",
            "mean_contact_pressure",
            "block_rotation",
            "energy_balance",
        ],
    )
    out = tmp_path / "agent_report_partial_h112_validation.json"

    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--h112-contact-validation-json", str(validation_file),
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scope = report["h112_contact_validation_scope"]
    assert scope["mode"] == "partial_h112_contact_validation_v1"
    assert scope["certified_h112_contact_validation"] is True
    assert scope["adequate_case_coverage"] is False
    assert scope["adequate_metric_coverage"] is False
    assert scope["missing_locations"] == ["upside_down_rear_edge"]
    assert scope["missing_metrics"] == ["max_nodal_contact_pressure"]
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncertified_h112_contact_validation" in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    h112_check = audit_checks["h112_full_body_contact_physics"]
    assert h112_check["status"] == "partial"
    assert h112_check["delivery_blocker"] is True
    assert h112_check["evidence"]["h112_contact_validation_ready"] is False
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "h112_full_body_contact_physics" in blocking_ids


def test_h112_contact_validation_response_mismatch_fails_comparison():
    scope = {
        "source_file": "synthetic.json",
        "certified_h112_contact_validation": True,
        "adequate_case_coverage": True,
        "adequate_metric_coverage": True,
        "h112_model_matches_current": True,
        "solver_model_matches_current": True,
        "required_locations": ["front_edge"],
        "required_metrics": ["sphere_block_force_time_history"],
        "case_coverage": [{
            "location": "front_edge",
            "reference_histories": {
                "time_s": [0.0, 1.0],
                "sphere_block_force_time_history": [0.0, 10.0],
            },
            "tolerances": {
                "default": {"max_relative_error": 0.01}
            },
        }],
    }
    results = [{
        "standard_meta": {
            "standard": "H1-12 Weight Drop Test",
            "location": "front_edge",
        },
        "h112_contact_validation_response": {
            "available": True,
            "finite": True,
            "time_s": [0.0, 1.0],
            "metrics": {
                "sphere_block_force_time_history": [0.0, 20.0],
            },
        },
    }]

    out = h112_contact_validation_scope_with_response_comparison(scope, results)

    assert out["metadata_ready"] is True
    assert out["delivery_ready"] is False
    assert out["response_comparison"]["adequate_response_comparison"] is False
    assert out["response_comparison"]["failed_metric_count"] == 1
    assert out["response_comparison"]["comparisons"][0]["status"] == "fail"


def test_drop_agent_loop_complete_h112_validation_metadata_without_response_remains_blocker(tmp_path):
    mesh_file = tmp_path / "certified_delivery_mesh.json"
    rules_file = tmp_path / "certified_region_rules.json"
    correlation_file = tmp_path / "certified_correlation.json"
    validation_file = tmp_path / "metadata_only_h112_contact_validation.json"
    _write_certified_delivery_mesh_json(mesh_file)
    _write_certified_region_rules_json(rules_file)
    _write_correlation_json(correlation_file)
    _write_h112_contact_validation_json(validation_file)
    out = tmp_path / "agent_report_metadata_only_h112_validation.json"

    rc = main([
        "--mesh-json", str(mesh_file),
        "--region-rules-json", str(rules_file),
        "--correlation-json", str(correlation_file),
        "--h112-contact-validation-json", str(validation_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--record-interval", "7",
        "--stress-limit", "1e20",
        "--acceleration-limit", "1e20",
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scope = report["h112_contact_validation_scope"]
    assert scope["mode"] == "partial_h112_contact_validation_v1"
    assert scope["certified_h112_contact_validation"] is True
    assert scope["adequate_case_coverage"] is True
    assert scope["adequate_metric_coverage"] is True
    assert scope["h112_model_matches_current"] is True
    assert scope["solver_model_matches_current"] is True
    assert scope["metadata_ready"] is True
    assert scope["response_comparison"]["adequate_response_comparison"] is False
    assert scope["response_comparison"]["missing_response_locations"] == [
        "front_edge",
        "rear_edge",
        "upside_down_front_edge",
        "upside_down_rear_edge",
    ]
    assert scope["delivery_ready"] is False
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncertified_h112_contact_validation" in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    h112_check = audit_checks["h112_full_body_contact_physics"]
    assert h112_check["status"] == "partial"
    assert h112_check["delivery_blocker"] is True
    assert h112_check["evidence"]["h112_contact_validation_ready"] is False
    assert h112_check["evidence"][
        "adequate_contact_validation_response_comparison"] is False
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "h112_full_body_contact_physics" in blocking_ids
    assert report["delivery_readiness"]["final_delivery_ready"] is False
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"


def test_drop_agent_loop_certified_h112_response_comparison_closes_h112_audit(tmp_path):
    mesh_file = tmp_path / "certified_delivery_mesh.json"
    rules_file = tmp_path / "certified_region_rules.json"
    correlation_file = tmp_path / "certified_correlation.json"
    validation_file = tmp_path / "certified_h112_contact_validation.json"
    bootstrap_out = tmp_path / "agent_report_bootstrap_h112_response.json"
    out = tmp_path / "agent_report_certified_h112_validation.json"
    _write_certified_delivery_mesh_json(mesh_file)
    _write_certified_region_rules_json(rules_file)
    _write_correlation_json(correlation_file)

    rc = main([
        "--mesh-json", str(mesh_file),
        "--region-rules-json", str(rules_file),
        "--correlation-json", str(correlation_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--record-interval", "7",
        "--stress-limit", "1e20",
        "--acceleration-limit", "1e20",
        "--output", str(bootstrap_out),
    ])
    assert rc == 0
    bootstrap_report = json.loads(bootstrap_out.read_text(encoding="utf-8"))
    response_by_location = _h112_response_by_location_from_report(
        bootstrap_report)
    _write_h112_contact_validation_json(
        validation_file,
        response_by_location=response_by_location,
    )

    rc = main([
        "--mesh-json", str(mesh_file),
        "--region-rules-json", str(rules_file),
        "--correlation-json", str(correlation_file),
        "--h112-contact-validation-json", str(validation_file),
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--record-interval", "7",
        "--stress-limit", "1e20",
        "--acceleration-limit", "1e20",
        "--output", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scope = report["h112_contact_validation_scope"]
    assert scope["mode"] == "certified_h112_contact_validation_v1"
    assert scope["certified_h112_contact_validation"] is True
    assert scope["adequate_case_coverage"] is True
    assert scope["adequate_metric_coverage"] is True
    assert scope["h112_model_matches_current"] is True
    assert scope["solver_model_matches_current"] is True
    assert scope["metadata_ready"] is True
    assert scope["response_comparison"]["adequate_response_comparison"] is True
    assert scope["response_comparison"]["failed_metric_count"] == 0
    assert scope["response_comparison"]["compared_metric_count"] == 28
    assert scope["delivery_ready"] is True
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncertified_h112_contact_validation" not in warning_codes
    assert "h112_contact_v6_unvalidated_six_dof_contact" not in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    h112_check = audit_checks["h112_full_body_contact_physics"]
    assert h112_check["status"] == "pass"
    assert h112_check["delivery_blocker"] is False
    assert h112_check["evidence"]["current_diagnostics_ok"] is True
    assert h112_check["evidence"]["h112_contact_validation_ready"] is True
    assert h112_check["evidence"][
        "adequate_contact_validation_response_comparison"] is True
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "h112_full_body_contact_physics" not in blocking_ids
    assert report["delivery_readiness"]["final_delivery_ready"] is True
    assert report["delivery_readiness"]["verdict"] == "ready_for_final_delivery"


def test_material_risk_diagnostics_flags_allowable_thresholds():
    response = {
        "plastic_cover": {
            "max_von_mises_Pa": 12.0,
            "max_principal_tensile_stress_Pa": 3.0,
        }
    }
    rules = {
        "plastic_cover": {
            "max_von_mises_Pa": 10.0,
            "suggestion": "increase cover rib thickness",
        }
    }
    diag = material_risk_diagnostics(response, rules)
    assert diag["risk_count"] == 1
    assert diag["risks"][0]["material"] == "plastic_cover"
    assert diag["risks"][0]["reason"] == "material_von_mises_proxy_exceeds_allowable"
    assert diag["risks"][0]["suggestion"] == "increase cover rib thickness"


def test_drop_agent_loop_region_rules_json_can_trigger_risk(tmp_path):
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(json.dumps({
        "regions": {
            "lcd_panel": {
                "max_speed_mps": 0.0,
                "suggestion": "tight LCD speed rule tripped",
            }
        }
    }), encoding="utf-8")
    out = tmp_path / "agent_report_region_risk.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--region-rules-json", str(rules_file),
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["risk_count"] > 0
    h112 = [r for r in report["results"]
            if r["standard_meta"]["standard"] == "H1-12 Weight Drop Test"][0]
    assert h112["status"] == "risk"
    assert "region_proxy_exceeds_limit" in h112["reasons"]
    assert any("tight LCD speed rule tripped" in s for s in h112["suggestions"])
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncalibrated_custom_region_rules" in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["calibrated_acceptance_criteria"]["status"] == "partial"
    assert audit_checks["calibrated_acceptance_criteria"]["evidence"][
        "certified_lenovo_acceptance"] is False


def test_drop_agent_loop_accepts_certified_region_rules_provenance(tmp_path):
    rules_file = tmp_path / "certified_rules.json"
    rules_file.write_text(json.dumps({
        "acceptance_provenance": {
            "criteria_source": "lenovo_hwpa_acceptance_matrix",
            "certified_lenovo_acceptance": True,
            "certification_id": "LENOVO-ACCEPT-001",
            "standard_reference": "H1-12/H1-17",
            "owner": "Lenovo HWPA",
            "revision": "A",
        },
        "regions": {
            "lcd_panel": {
                "max_displacement_m": 1.0,
                "max_speed_mps": 1.0e6,
                "max_von_mises_Pa": 1.0e20,
                "suggestion": "certified LCD acceptance action",
            }
        }
    }), encoding="utf-8")
    out = tmp_path / "agent_report_certified_rules.json"
    rc = main([
        "--limit-h117", "1",
        "--run-h112",
        "--duration", "0.001",
        "--region-rules-json", str(rules_file),
        "--output", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["acceptance_scope"]["certified_lenovo_acceptance"] is True
    assert report["acceptance_scope"]["certification_id"] == "LENOVO-ACCEPT-001"
    warning_codes = {warning["code"] for warning in report["warnings"]}
    assert "uncalibrated_proxy_region_rules" not in warning_codes
    assert "uncalibrated_custom_region_rules" not in warning_codes
    audit_checks = {
        check["id"]: check for check in report["delivery_readiness"]["checks"]
    }
    assert audit_checks["calibrated_acceptance_criteria"]["status"] == "pass"
    blocking_ids = {
        gap["id"] for gap in report["delivery_readiness"]["blocking_gaps"]
    }
    assert "calibrated_acceptance_criteria" not in blocking_ids
    assert report["delivery_readiness"]["verdict"] == "not_ready_for_final_delivery"


def test_region_rules_certified_acceptance_requires_certification_id(tmp_path):
    rules_file = tmp_path / "bad_certified_rules.json"
    rules_file.write_text(json.dumps({
        "acceptance_provenance": {
            "criteria_source": "lenovo_hwpa_acceptance_matrix",
            "certified_lenovo_acceptance": True,
        },
        "regions": {
            "lcd_panel": {"max_displacement_m": 1.0}
        }
    }), encoding="utf-8")
    try:
        acceptance_scope_from_region_rules(rules_file)
    except ValueError as exc:
        assert "requires certification_id" in str(exc)
    else:
        raise AssertionError("certified acceptance without id should fail")


def test_region_rules_json_rejects_negative_limit(tmp_path):
    rules_file = tmp_path / "bad_rules.json"
    rules_file.write_text(json.dumps({
        "lcd_panel": {"max_displacement_m": -1.0}
    }), encoding="utf-8")
    try:
        load_region_risk_rules(rules_file)
    except ValueError as exc:
        assert "must be non-negative" in str(exc)
    else:
        raise AssertionError("negative region threshold should fail")


def test_h112_mesh_json_without_regions_fails_loudly(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "mesh_without_regions.json"
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
    }), encoding="utf-8")
    out = tmp_path / "agent_report_missing_regions.json"
    try:
        main([
            "--mesh-json", str(mesh_file),
            "--limit-h117", "1",
            "--run-h112",
            "--duration", "0.001",
            "--output", str(out),
        ])
    except ValueError as exc:
        assert "missing_named_regions" in str(exc)
    else:
        raise AssertionError("H1-12 mesh JSON without regions should fail")


def test_h112_mesh_npz_without_regions_fails_loudly(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "mesh_without_regions.npz"
    _write_mesh_npz(
        mesh_file,
        nodes=nodes,
        elems=elems,
        material={"E": 2.0e9, "nu": 0.30, "rho": 1200.0},
    )
    out = tmp_path / "agent_report_missing_regions_npz.json"
    try:
        main([
            "--mesh-npz", str(mesh_file),
            "--limit-h117", "1",
            "--run-h112",
            "--duration", "0.001",
            "--output", str(out),
        ])
    except ValueError as exc:
        assert "missing_named_regions" in str(exc)
    else:
        raise AssertionError("H1-12 mesh NPZ without regions should fail")


def test_mesh_json_validation_rejects_bad_node_shape(tmp_path):
    mesh_file = tmp_path / "bad_nodes.json"
    mesh_file.write_text(json.dumps({
        "nodes": [[0.0, 0.0]],
        "elements": [[0, 0, 0, 0]],
    }), encoding="utf-8")
    try:
        _read_mesh_json(mesh_file)
    except ValueError as exc:
        assert "nodes must be" in str(exc)
    else:
        raise AssertionError("bad node shape should fail")


def test_mesh_json_validation_rejects_element_id_out_of_range(tmp_path):
    mesh_file = tmp_path / "bad_elements.json"
    mesh_file.write_text(json.dumps({
        "nodes": [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        "elements": [[0, 1, 2, 99]],
    }), encoding="utf-8")
    try:
        _read_mesh_json(mesh_file)
    except ValueError as exc:
        assert "element node id out of range" in str(exc)
    else:
        raise AssertionError("out-of-range element node id should fail")


def test_mesh_inputs_reject_invalid_material_properties(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_json = tmp_path / "bad_material.json"
    mesh_json.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {"E": -1.0, "nu": 0.30, "rho": 1200.0},
    }), encoding="utf-8")
    try:
        _read_mesh_json(mesh_json)
    except ValueError as exc:
        assert "E must be positive" in str(exc)
    else:
        raise AssertionError("negative JSON material stiffness should fail")

    mesh_npz = tmp_path / "bad_material.npz"
    _write_mesh_npz(
        mesh_npz,
        nodes=nodes,
        elems=elems,
        material={"E": 2.0e9, "nu": 0.60, "rho": 1200.0},
    )
    try:
        _read_mesh_npz(mesh_npz)
    except ValueError as exc:
        assert "nu must be" in str(exc)
    else:
        raise AssertionError("invalid NPZ Poisson ratio should fail")

    bad_allowable_json = tmp_path / "bad_allowable.json"
    bad_allowable_json.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "material": {
            "E": 2.0e9,
            "nu": 0.30,
            "rho": 1200.0,
            "allowable_von_mises_Pa": -1.0,
        },
    }), encoding="utf-8")
    try:
        _read_mesh_json(bad_allowable_json)
    except ValueError as exc:
        assert "allowable_von_mises_Pa must be positive" in str(exc)
    else:
        raise AssertionError("negative material allowable should fail")


def test_mesh_npz_validation_rejects_bad_region_offsets(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "bad_regions.npz"
    np.savez(
        mesh_file,
        nodes=nodes,
        elements=elems,
        region_names=np.asarray(["lcd_panel"], dtype=np.str_),
        region_offsets=np.asarray([0, 2, 3], dtype=np.int64),
        region_node_ids=np.asarray([0, 1], dtype=np.int64),
    )
    try:
        _read_mesh_npz(mesh_file)
    except ValueError as exc:
        assert "region_offsets length" in str(exc)
    else:
        raise AssertionError("bad NPZ region offsets should fail")


def test_mesh_npz_validation_rejects_bad_material_assignment(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "bad_material_assignment.npz"
    np.savez(
        mesh_file,
        nodes=nodes,
        elements=elems,
        material_names=np.asarray(["plastic", "metal"], dtype=np.str_),
        material_E=np.asarray([1.0e9, 8.0e9], dtype=np.float64),
        material_nu=np.asarray([0.35, 0.28], dtype=np.float64),
        material_rho=np.asarray([1100.0, 2700.0], dtype=np.float64),
        element_material_ids=np.full(elems.shape[0], 2, dtype=np.int64),
    )
    try:
        _read_mesh_npz(mesh_file)
    except ValueError as exc:
        assert "element_material_ids out of range" in str(exc)
    else:
        raise AssertionError("out-of-range element material id should fail")


def test_mesh_json_accepts_named_element_materials(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_file = tmp_path / "multi_material_mesh.json"
    names = ["plastic"] * elems.shape[0]
    names[::2] = ["metal"] * len(names[::2])
    mesh_file.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
        "materials": {
            "plastic": {
                "E": 1.0e9,
                "nu": 0.35,
                "rho": 1100.0,
                "allowable_von_mises_Pa": 4.0e7,
            },
            "metal": {"E": 8.0e9, "nu": 0.28, "rho": 2700.0},
        },
        "element_material_names": names,
    }), encoding="utf-8")
    _, _, _, material = _read_mesh_json(mesh_file)
    assert material["_material_mode"] == "elementwise_isotropic_v1"
    assert material["_material_count"] == 2
    assert set(np.unique(material["E"])) == {1.0e9, 8.0e9}
    assert 1.0e9 < material["_effective_E"] < 8.0e9
    assert material["_material_risk_rules"]["plastic"]["max_von_mises_Pa"] == 4.0e7


def test_mesh_input_rejects_json_and_npz_together(tmp_path):
    nodes, elems = proxy_laptop_mesh()
    mesh_json = tmp_path / "mesh.json"
    mesh_npz = tmp_path / "mesh.npz"
    mesh_json.write_text(json.dumps({
        "nodes": nodes.tolist(),
        "elements": elems.tolist(),
    }), encoding="utf-8")
    _write_mesh_npz(mesh_npz, nodes=nodes, elems=elems)
    out = tmp_path / "agent_report_two_meshes.json"
    try:
        main([
            "--mesh-json", str(mesh_json),
            "--mesh-npz", str(mesh_npz),
            "--limit-h117", "1",
            "--output", str(out),
        ])
    except ValueError as exc:
        assert "use only one" in str(exc)
    else:
        raise AssertionError("JSON and NPZ mesh inputs should be mutually exclusive")


def _fake_result_with_energy(energy):
    return DropStudyResult(
        case_name="fake_energy_case",
        dt=1.0e-6,
        steps=2,
        peak_contact_force=1.0,
        max_penetration=0.0,
        peak_acceleration=1.0,
        peak_von_mises=1.0,
        final_kinetic_energy=1.0,
        final_strain_energy=1.0,
        histories={"total_tracked_energy": np.asarray(energy, dtype=np.float64)},
    )


def _fake_h112_six_dof_result(rotation_history, *, pressure_available=True):
    n = len(rotation_history)
    pressure_area = np.ones(n, dtype=np.float64) if pressure_available else np.zeros(
        n, dtype=np.float64)
    pressure = np.ones(n, dtype=np.float64) if pressure_available else np.zeros(
        n, dtype=np.float64)
    return DropStudyResult(
        case_name="fake_h112_six_dof_case",
        dt=1.0e-6,
        steps=max(n - 1, 1),
        peak_contact_force=1.0,
        max_penetration=0.0,
        peak_acceleration=1.0,
        peak_von_mises=1.0,
        final_kinetic_energy=1.0,
        final_strain_energy=1.0,
        histories={
            "block_six_dof_enabled": True,
            "block_rotation_vector_rad": np.asarray(
                rotation_history, dtype=np.float64),
            "block_patch_normal_force": np.ones(n, dtype=np.float64),
            "block_patch_tangential_force": np.zeros(n, dtype=np.float64),
            "block_patch_normal_spring_energy": np.ones(n, dtype=np.float64),
            "block_patch_tangential_spring_energy": np.zeros(n, dtype=np.float64),
            "block_patch_pressure_available": pressure_available,
            "block_patch_active_contact_area_m2": pressure_area,
            "block_patch_mean_pressure_Pa": pressure,
            "block_patch_max_pressure_Pa": pressure,
            "block_patch_contact_area_total_m2": float(pressure_available),
            "block_patch_contact_weighting": (
                "surface_tributary_area_v6"
                if pressure_available else "uniform_node_area_fallback_v6"
            ),
            "total_tracked_energy": np.ones(n, dtype=np.float64),
        },
    )


def test_agent_flags_excessive_energy_growth():
    result = _fake_result_with_energy([1.0, 12.5])
    status, reasons, suggestions = classify_risk(
        result,
        stress_limit=1.0e9,
        acceleration_limit=1.0e9,
        energy_growth_limit=10.0,
    )
    assert status == "risk"
    assert "energy_growth_proxy_exceeds_limit" in reasons
    assert any("artificial energy injection" in s for s in suggestions)


def test_agent_flags_non_finite_energy_history():
    result = _fake_result_with_energy([1.0, np.nan])
    status, reasons, suggestions = classify_risk(
        result,
        stress_limit=1.0e9,
        acceleration_limit=1.0e9,
        energy_growth_limit=10.0,
    )
    assert status == "risk"
    assert "non_finite_energy_history" in reasons
    assert any("energy histories" in s for s in suggestions)


def test_h112_contact_assumption_diagnostics_tracks_small_angle_limit():
    result = _fake_h112_six_dof_result([[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]])
    diag = h112_contact_assumption_diagnostics(result)
    assert diag["available"] is True
    assert diag["finite"] is True
    assert diag["small_angle_assumption_ok"] is True
    assert np.isclose(diag["max_block_rotation_norm_rad"], 0.10)


def test_h112_contact_pressure_diagnostics_requires_area_history():
    result = _fake_h112_six_dof_result(
        [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]],
        pressure_available=False,
    )
    diag = h112_contact_pressure_diagnostics(result)
    assert diag["available"] is True
    assert diag["finite"] is True
    assert diag["pressure_area_available"] is False
    assert diag["pressure_area_model"] == "unavailable_without_surface_area"


def test_agent_flags_h112_small_angle_assumption_exceeded():
    result = _fake_h112_six_dof_result([[0.0, 0.0, 0.0], [0.30, 0.0, 0.0]])
    status, reasons, suggestions = classify_risk(
        result,
        stress_limit=1.0e9,
        acceleration_limit=1.0e9,
        energy_growth_limit=10.0,
    )
    assert status == "risk"
    assert "h112_small_angle_assumption_exceeded" in reasons
    assert any("finite-rotation" in s for s in suggestions)


def test_agent_flags_h112_pressure_area_unavailable():
    result = _fake_h112_six_dof_result(
        [[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]],
        pressure_available=False,
    )
    status, reasons, suggestions = classify_risk(
        result,
        stress_limit=1.0e9,
        acceleration_limit=1.0e9,
        energy_growth_limit=10.0,
    )
    assert status == "risk"
    assert "h112_contact_pressure_area_unavailable" in reasons
    assert any("contact pressure" in s for s in suggestions)
