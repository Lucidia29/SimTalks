# DropStudy Agent Workflow

This document describes the current minimal Agent orchestration for the Lenovo
drop-study project.

## Inputs

Current proxy inputs are generated from built-in Lenovo standard definitions:

- H1-17 case records from `lenovo_h117_bare_system_cases`.
- H1-12 contact-v6 impact cases from `lenovo_h112_contact_cases`.
- H1-12 equivalent impact cases from `lenovo_h112_equivalent_cases` as a
  traceable fallback.
- A coarse proxy FEM body from `scripts/drop_agent_loop.py`.
- Optional external Tet4 mesh NPZ with:
  - `nodes`: `(n, 3)` float array in SI units,
  - `elements`: `(m, 4)` integer Tet4 node ids,
  - optional material scalar arrays: `material_E`, `material_nu`,
    `material_rho`, `material_global_damping`,
  - optional element-material arrays: `material_names`, per-material
    `material_E`, `material_nu`, `material_rho`,
    `material_global_damping`, and `element_material_ids`,
  - optional per-material allowable arrays:
    `material_allowable_von_mises_Pa` and
    `material_allowable_principal_tensile_stress_Pa`,
  - optional compressed region arrays: `region_names`, `region_offsets`,
    `region_node_ids`,
  - optional geometry provenance scalars: `geometry_source`,
    `geometry_certified_lenovo`, `geometry_certification_id`,
    `geometry_product_id`, `geometry_mesh_source`,
    `geometry_component_region_source`, `geometry_revision`,
  - optional material-failure provenance scalars:
    `material_failure_certified_lenovo`,
    `material_failure_certification_id`, `material_failure_source`,
    `material_failure_model`, `material_failure_calibration_dataset_id`,
    `material_failure_standard_reference`, `material_failure_owner`,
    `material_failure_revision`, `material_failure_approval_date`.
  - known material fields are validated on read: `E > 0`,
    `-1 < nu < 0.5`, `rho > 0`, `global_damping >= 0`, and material
    allowables `> 0` when provided.
- Optional external Tet4 mesh JSON with:
  - `nodes`: `(n, 3)` coordinates in SI units,
  - `elements`: `(m, 4)` Tet4 node ids,
  - optional `material`: `E`, `nu`, `rho`, `global_damping`,
    `allowable_von_mises_Pa`, and
    `allowable_principal_tensile_stress_Pa`,
  - optional multi-material `materials` plus `element_material_ids` or
    `element_material_names`. Each material can also carry
    `allowable_von_mises_Pa`, `allowable_principal_tensile_stress_Pa`, and a
    rule-specific `suggestion`,
  - optional `regions`: node-id lists keyed by named region,
  - optional `provenance` or `geometry_provenance` object. If
    `certified_lenovo_geometry` is `true`, `certification_id` is required.
    JSON also accepts NPZ-style aliases such as `geometry_certified_lenovo`
    and `geometry_certification_id`,
  - optional `material_failure_provenance`, `failure_provenance`, or
    `material_provenance` object. If `certified_material_failure` is `true`,
    `certification_id`, `failure_model`, and `calibration_dataset_id` are
    required.
- Optional experimental-correlation JSON via `--correlation-json` with:
  - `schema_version = lenovo_drop_correlation_v1`,
  - `provenance.certified_lenovo_correlation`,
    `provenance.certification_id`, `provenance.dataset_id`, and
    `provenance.correlation_source`,
  - `standards` or `standard_coverage` entries with `standard`, optional
    `test_count`, `max_response_error_pct`, and `correlation_rating`.
  Certified evidence is accepted only when it covers every standard actually
  executed in the current manifest, for example both H1-17 and H1-12 when
  `--run-h112` is enabled.
- Optional H1-12 contact-validation JSON via
  `--h112-contact-validation-json` with:
  - `schema_version = lenovo_h112_contact_validation_v1`,
  - `provenance.certified_h112_contact_validation`,
    `provenance.certification_id`, `provenance.dataset_id`, and
    `provenance.validation_source`,
  - `model_reference.h112_model = contact-v6`,
  - `model_reference.solver_model =
    rigid_sphere_block_six_dof_finite_face_contact_v6`,
  - `metrics` covering `sphere_block_force_time_history`,
    `block_uut_force_time_history`, `active_contact_area`,
    `mean_contact_pressure`, `max_nodal_contact_pressure`, `block_rotation`,
    and `energy_balance`,
  - `cases` or `case_coverage` covering the executed H1-12 locations:
    `front_edge`, `rear_edge`, `upside_down_front_edge`, and
    `upside_down_rear_edge`,
  - per-case `reference_histories` or `reference_response` with `time_s` and
    required metric arrays,
  - per-case `tolerances` with `max_relative_error` and/or
    `max_absolute_error` for each metric or a `default` tolerance.
  This evidence is accepted only when it is certified, covers every executed
  H1-12 contact location and required metric, references the current contact-v6
  solver model, and the current simulation histories pass the external
  reference-history comparison.
- Proxy named regions:
  - `hard_block_front_edge`,
  - `hard_block_rear_edge`,
  - `lcd_panel`,
  - `battery_pack`,
  - `top_cover`,
  - `bottom_cover`,
  - `hinge`,
  - `io_left`,
  - `io_right`,
  - `structural_frame`.

Real delivery inputs still need:

- product CAD/mesh,
- named regions for LCD, battery, structural vendors, covers, IO ports, hinges,
  and display areas,
- calibrated material allowables and component risk thresholds,
- Lenovo HWPA-confirmed test points,
- Lenovo/HWPA physical drop-test correlation evidence for the executed
  standards,
- certified H1-12 contact-validation evidence from a real high-fidelity
  explicit baseline or Lenovo/HWPA physical contact-validation dataset.

## Workflow

1. Expand the selected Lenovo standard into case metadata.
   The same expansion also builds `case_manifest` with stable case ids, counts
   by standard, run path, solver model, expected outputs, and H1-12 acceptance
   criteria.
2. Build a `FemSolid` model from the proxy body, `--mesh-npz`, or
   `--mesh-json`. NPZ is the preferred non-demo transport for larger meshes;
   JSON is kept as a readable debug contract.
3. Map the surface preset to a rigid-plane target:
   - lauan wood,
   - concrete with vinyl carpet,
   - steel plate.
4. Rotate the proxy body so the requested H1-17 face/corner points downward.
5. Run `run_fem_drop_study` for H1-17 rigid-plane drop cases. When a named
   region map is available, H1-17 also records temporal named-region peaks.
6. Run `run_weight_drop_contact` for H1-12 by default:
   - a rigid impactor starts at the 25 cm free-fall impact speed,
  - a rigid hard block transfers load through a rectangular spatial footprint
    into the named
     `hard_block_front_edge` or `hard_block_rear_edge` UUT patch,
   - the default contact-v6 path adds explicit spherical impactor geometry for
     the steel-ball/block pair and advances the hard block with 3D translation,
     3D small-angle rotation, finite bottom-face normal contact, and a
     tangential penalty tie over active contact nodes,
   - contact nodes are weighted with boundary Tet4 surface tributary areas
     clipped to the rectangular hard-block footprint, with a uniform fallback,
   - the UUT has body gravity and a steel support target.
   - the four PPT-derived locations are generated: front edge, rear edge,
     upside-down front edge, and upside-down rear edge.
7. Optionally run the previous spherical impactor plus two-tilt-DOF path with
   `--h112-model contact-v5`, the surface-area two-tilt-DOF path with
   `--h112-model contact-v4`, the no-rotation spatial footprint path with
   `--h112-model contact-v2`, the small-angle rotation uniform-node path with
   `--h112-model contact-v3`, the old uniform-patch path with
   `--h112-model contact-v1`, or the older `run_equivalent_weight_drop` path
   with `--h112-model equivalent`.
8. Classify risk with stress, acceleration, contact, tracked-energy, material,
   and component-region proxy checks. Region proxies include displacement, speed,
   and mapped element von Mises stress. For H1-12 contact-v6, contact-v5,
   contact-v4, contact-v3, contact-v2, contact-v1, the equivalent fallback,
   and H1-17 cases with a region map, these regional values are time-step peak
   values, not final-frame values.
   The reported mean metrics are spatial means of each node or mapped element's
   temporal peak envelope. When element-material assignments are supplied, the
   solver also records time-step peak material-group response envelopes for
   von Mises stress and tensile principal stress. Optional material allowables
   can trip case-level `material_allowable_proxy_exceeds_limit` risks.
   H1-12 contact-v6 results also include
   `h112_contact_assumption_diagnostics`; if the six-DOF hard-block rotation
   exceeds the small-angle limit, the case is marked `risk` with
   `h112_small_angle_assumption_exceeded`.
   They also include `h112_contact_pressure_diagnostics`; if the v6 path cannot
   recover a surface-area basis for contact pressure, the case is marked `risk`
   with `h112_contact_pressure_area_unavailable`.
9. Read optional `--correlation-json` evidence and compare its standard
   coverage against the generated `case_manifest`.
10. Read optional `--h112-contact-validation-json` evidence and compare its
   location, metric, and model coverage against the generated `case_manifest`.
11. Write a JSON report with case metadata, the embedded `case_manifest`, the
   embedded `delivery_readiness` audit, peak histories, named-region response
   summaries, material response summaries, status, reasons, suggestions,
   material scope, region-rule scope, `correlation_scope`,
   `h112_contact_validation_scope`, and warning metadata. With the built-in
   default rules,
   the report marks `region_rules_scope = default_uncalibrated_proxy_limits`
   and emits an `uncalibrated_proxy_region_rules` warning because these proxy
   thresholds are not Lenovo/HWPA calibrated acceptance limits.

## Command

```powershell
python scripts\drop_agent_loop.py --limit-h117 2 --run-h112 --output out\drop_study\agent_report.json
```

Use `--include-convertible` to include stand, tent, and tablet product modes.
Use `--h112-model contact-v6` to use the default six-DOF hard-block path with
explicit spherical impactor geometry and finite bottom-face contact.
Use `--h112-model contact-v5` to force the previous spherical-impactor plus
surface-area weighted two-tilt-DOF hard-block path.
Use `--h112-model contact-v4` to force the previous surface-area weighted
hard-block contact path without explicit spherical impactor geometry.
Use `--h112-model contact-v3` to force the previous small-angle rotation path
with uniform contact-node weights.
Use `--h112-model contact-v2` to force the no-rotation spatial footprint path.
Use `--h112-model contact-v1` to force the older uniform-patch contact path.
Use `--h112-model equivalent` to force the old half-sine fallback path.
Use `--regions-json` to pass an explicit node-region map for the current proxy
mesh contract.
Use `--mesh-json` to pass an external Tet4 mesh with optional material and
regions.
Use `--mesh-npz` to pass the same contract in binary form. `--mesh-json` and
`--mesh-npz` are mutually exclusive.
Use `--region-rules-json` to override component-region risk thresholds and
region-specific suggestions. The same JSON may contain
`acceptance_provenance` or `criteria_provenance`; when
`certified_lenovo_acceptance` is `true`, a non-empty `certification_id` is
required. Uncertified custom rules are reported as partial calibration evidence,
not final Lenovo/HWPA acceptance criteria.
Use `--stress-limit` to enable a global whole-model stress proxy. The default
is effectively disabled so that component-region and material allowables are
not shadowed by a coarse global threshold.
Use `--case-manifest-output` to write the generated case manifest as a
standalone JSON artifact for delivery planning or downstream orchestration.
Use `--delivery-audit-output` to write the generated delivery-readiness audit
as a standalone JSON artifact for final-review workflows.
Use `--correlation-json` to supply external Lenovo/HWPA experimental
correlation evidence. The delivery audit only marks `experimental_correlation`
as passed when the evidence is certified and covers every executed standard.
Use `--h112-contact-validation-json` to supply external H1-12 contact physics
validation evidence. The delivery audit only marks
`h112_full_body_contact_physics` as passed when the evidence is certified,
covers every executed H1-12 contact location and required metric, references
the current contact-v6 solver model, and the current v6 runtime diagnostics
also pass the small-angle and pressure-area checks.

## Current Limitations

- The model is a coarse proxy body, not a Lenovo CAD model.
- External Tet4 mesh JSON and NPZ inputs are supported, but real CAD healing,
  meshing, and automatic component-region extraction are still missing.
- External meshes can carry geometry provenance metadata. The delivery audit
  only marks `real_lenovo_geometry` as passed when the input explicitly states
  `certified_lenovo_geometry` and provides a `certification_id`.
- Region-rule JSON can carry acceptance provenance metadata. The delivery audit
  only marks `calibrated_acceptance_criteria` as passed when the input
  explicitly states `certified_lenovo_acceptance` and provides a
  `certification_id`. Plain custom region thresholds remain useful for
  screening, but they are not final acceptance criteria.
- Named regions are generated for the proxy mesh or loaded as node ids from
  JSON/NPZ.
- Multi-material metadata can be loaded from JSON/NPZ. `FemSolid` now accepts
  element-wise isotropic `E`, `nu`, and `rho` arrays, reported as
  `material_scope.mode = elementwise_isotropic_v1`. The report also includes
  Voigt/Reuss stiffness bounds and stiffness contrast as input diagnostics.
  Material-group temporal peak response and optional allowable checks are
  reported when material assignments are supplied. Mesh inputs can carry
  certified material-failure provenance; the delivery audit only marks
  `material_allowables_and_failure` as passed when both material allowable
  rules and certified material-failure provenance are present. Material
  nonlinearity, damage evolution, and bonded interfaces remain out of scope.
- H1-12 contact-v6 has explicit spherical impactor geometry and separate
  sphere/block plus block/UUT contact histories. The block/UUT side now tracks
  a six-DOF rigid hard-block state, finite bottom-face normal contact, and
  tangential penalty forces over the selected rectangular footprint. It
  estimates contact-node weights from clipped boundary surface tributary areas
  and falls back to uniform node weights when a valid surface patch cannot be
  recovered. The Agent reports the maximum hard-block rotation norm, the
  small-angle assumption limit, and the tangential spring-energy fraction so
  this reduced model cannot silently operate outside its assumptions. The Agent
  also reports active contact area plus mean and nodal contact pressure when
  surface-tributary contact areas are available; pressure is not fabricated
  when the model falls back to uniform node weighting. It is still a reduced
  selected-node penalty contact, not a robust validated 3D body-body contact
  engine with general contact search, calibrated pressure/area V&V, deformable
  hard-block geometry, frictional slip law, edge/corner gouging, or
  experimental H1-12 validation. Reports include
  `h112_contact_validation_response` per H1-12 case and
  `h112_contact_validation_scope`; without certified real validation evidence
  and passing response-history comparison, it remains
  `missing_h112_contact_validation` or
  `partial_h112_contact_validation_v1`, and
  `h112_full_body_contact_physics` remains a final-delivery blocker. Reports
  emit `h112_contact_v6_unvalidated_six_dof_contact` for this default path
  unless certified H1-12 contact validation with passing response comparison is
  supplied, and
  `h112_contact_area_weight_fallback` if any surface-area case falls back to
  uniform weights.
- The risk classifier uses global stress/acceleration proxies plus
  component-region displacement, speed, stress thresholds, and optional
  material allowable proxies. These are still proxy thresholds, not calibrated
  Lenovo acceptance allowables.
- Experimental-correlation evidence is contract-level only unless backed by a
  real Lenovo/HWPA physical-test database. The
  `out/drop_study/certified_correlation.json` smoke file proves schema and
  audit behavior; it is not real Lenovo test evidence.
- H1-12 contact-validation tests include synthetic contract fixtures under the
  test temporary directory. They prove schema, response-comparison, and audit
  behavior only; they are not real Lenovo/HWPA validation evidence and are
  intentionally not written as final-ready representative `out/drop_study`
  reports.
- Rigid target contact stiffness and damping are softened numerical proxy
  values in the Agent presets. Reports emit
  `softened_target_contact_stiffness` so these peak force/acceleration/stress
  values are not mistaken for calibrated floor or steel-plate acceptance
  evidence.
- The energy diagnostic tracks current model energy terms, but does not yet
  account for all damping/friction work as a strict conservation proof.
- Suggestions are rule-linked but not yet geometry-aware.
- Host-side contact and diagnostics are not GPU scalable.

## Evidence

Covered by:

Focused Agent validation gate:

```text
python -m pytest -q tests/test_drop_agent_loop.py
56 passed in 43.09s
```

Expanded local gate:

```text
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py
134 passed in 63.28s
```

NPZ input smoke report:

```text
python scripts/drop_agent_loop.py --mesh-npz out/drop_study/proxy_mesh_input.npz --limit-h117 1 --run-h112 --duration 0.001 --output out/drop_study/agent_report_mesh_npz.json
case_count = 5
risk_count = 0
H1-17 and H1-12 region_response.lcd_panel.temporal_mode = peak_over_steps
H1-12 model = rigid_sphere_block_six_dof_finite_face_contact_v6
H1-12 impactor_contact_model = spherical_impactor_top_face_contact_v6
H1-12 block_patch_contact_weighting = surface_tributary_area_v6
H1-12 h112_contact_assumption_diagnostics.small_angle_assumption_ok = true
H1-12 h112_contact_assumption_diagnostics.max_tangential_spring_energy_fraction = 0.00017124882935636433
H1-12 h112_contact_pressure_diagnostics.pressure_area_available = true
H1-12 h112_contact_pressure_diagnostics.max_nodal_contact_pressure_Pa = 2175057.427716859
```

Multi-material NPZ smoke report:

```text
python scripts/drop_agent_loop.py --mesh-npz out/drop_study/proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out/drop_study/agent_report_multimaterial_npz.json
case_count = 5
risk_count = 0
material_scope.mode = elementwise_isotropic_v1
material_scope.material_names = plastic_cover,metal_frame
material_scope.E_voigt_bound = 4.5e9
material_scope.E_reuss_bound = 1.7777777778e9
H1-12 model = rigid_sphere_block_six_dof_finite_face_contact_v6
H1-12 impactor_contact_model = spherical_impactor_top_face_contact_v6
H1-12 block_patch_contact_model = six_dof_sphere_block_surface_area_contact_v6
H1-12 block_patch_contact_weighting = surface_tributary_area_v6
H1-12 h112_contact_assumption_diagnostics.small_angle_assumption_ok = true
H1-12 h112_contact_pressure_diagnostics.pressure_area_available = true
material_response groups = plastic_cover,metal_frame
material_response.plastic_cover.temporal_mode = peak_over_steps
warnings = uncalibrated_proxy_region_rules,softened_target_contact_stiffness,h112_contact_v6_unvalidated_six_dof_contact
```

Material allowable risk smoke report:

```text
python scripts/drop_agent_loop.py --mesh-npz out/drop_study/proxy_mesh_multimaterial_allowables.npz --limit-h117 1 --duration 0.002 --stress-limit 1e20 --acceleration-limit 1e20 --output out/drop_study/agent_report_material_allowable_npz.json
case_count = 1
risk_count = 1
reason = material_allowable_proxy_exceeds_limit
first material risk = plastic_cover / max_von_mises_Pa
warning = uncalibrated_material_failure_rules
delivery_readiness.material_allowables_and_failure.status = partial
```

Case manifest smoke report:

```text
python scripts/drop_agent_loop.py --limit-h117 2 --run-h112 --output out/drop_study/agent_report.json --case-manifest-output out/drop_study/case_manifest.json --delivery-audit-output out/drop_study/delivery_readiness_audit.json
report.case_count = 6
report.case_manifest.case_count = 6
standalone manifest.case_count = 6
manifest.h112_model = contact-v6
manifest.counts_by_standard = H1-17 Bare System Drop Test: 2, H1-12 Weight Drop Test: 4
first H1-12 solver_model = rigid_sphere_block_six_dof_finite_face_contact_v6
h112_contact_validation_scope.mode = missing_h112_contact_validation
```

Delivery-readiness audit smoke report:

```text
schema_version = lenovo_drop_delivery_readiness_v1
verdict = not_ready_for_final_delivery
proxy_workflow_ready = true
final_delivery_ready = false
blocking_gap_count = 5
blocking_gaps = real_lenovo_geometry, calibrated_acceptance_criteria, material_allowables_and_failure, h112_full_body_contact_physics, experimental_correlation
h112_full_body_contact_physics.status = partial
h112_full_body_contact_physics.evidence.certified_h112_contact_validation = false
h112_full_body_contact_physics.evidence.h112_contact_validation_ready = false
h112_full_body_contact_physics.evidence.adequate_contact_validation_response_comparison = false
```

Certified-geometry provenance smoke report:

```text
python scripts/drop_agent_loop.py --mesh-json out/drop_study/proxy_certified_geometry_mesh.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out/drop_study/agent_report_certified_geometry.json --delivery-audit-output out/drop_study/delivery_readiness_audit_certified_geometry.json
geometry_scope.certified_lenovo_geometry = true
delivery_readiness.real_lenovo_geometry.status = pass
delivery_readiness.verdict = not_ready_for_final_delivery
delivery_readiness.blocking_gap_count = 4
remaining blocking gaps = calibrated_acceptance_criteria, material_allowables_and_failure, h112_full_body_contact_physics, experimental_correlation
h112_full_body_contact_physics.status = partial
h112_contact_validation_scope.mode = missing_h112_contact_validation
```

Certified-geometry plus certified-acceptance smoke report:

```text
python scripts/drop_agent_loop.py --mesh-json out/drop_study/proxy_certified_geometry_mesh.json --region-rules-json out/drop_study/certified_region_rules.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out/drop_study/agent_report_certified_geometry_acceptance.json --delivery-audit-output out/drop_study/delivery_readiness_audit_certified_geometry_acceptance.json
acceptance_scope.mode = certified_lenovo_acceptance_v1
acceptance_scope.certified_lenovo_acceptance = true
acceptance_scope.certification_id = LENOVO-ACCEPT-001
delivery_readiness.real_lenovo_geometry.status = pass
delivery_readiness.calibrated_acceptance_criteria.status = pass
delivery_readiness.verdict = not_ready_for_final_delivery
delivery_readiness.blocking_gap_count = 3
remaining blocking gaps = material_allowables_and_failure, h112_full_body_contact_physics, experimental_correlation
h112_full_body_contact_physics.status = partial
h112_contact_validation_scope.mode = missing_h112_contact_validation
```

Certified-geometry, certified-acceptance, and certified-material smoke report:

```text
python scripts/drop_agent_loop.py --mesh-json out/drop_study/proxy_certified_geometry_material_mesh.json --region-rules-json out/drop_study/certified_region_rules.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out/drop_study/agent_report_certified_geometry_acceptance_material.json --delivery-audit-output out/drop_study/delivery_readiness_audit_certified_geometry_acceptance_material.json
material_scope.mode = elementwise_isotropic_v1
material_scope.failure_scope.mode = certified_material_failure_v1
material_scope.failure_scope.certified_material_failure = true
delivery_readiness.real_lenovo_geometry.status = pass
delivery_readiness.calibrated_acceptance_criteria.status = pass
delivery_readiness.material_allowables_and_failure.status = pass
delivery_readiness.verdict = not_ready_for_final_delivery
delivery_readiness.blocking_gap_count = 2
remaining blocking gaps = h112_full_body_contact_physics, experimental_correlation
h112_full_body_contact_physics.status = partial
h112_contact_validation_scope.mode = missing_h112_contact_validation
```

Certified-geometry, certified-acceptance, certified-material, and certified
correlation contract smoke report:

```text
python scripts/drop_agent_loop.py --mesh-json out/drop_study/proxy_certified_geometry_material_mesh.json --region-rules-json out/drop_study/certified_region_rules.json --correlation-json out/drop_study/certified_correlation.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out/drop_study/agent_report_certified_geometry_acceptance_material_correlation.json --delivery-audit-output out/drop_study/delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json
correlation_scope.mode = certified_experimental_correlation_v1
correlation_scope.certified_lenovo_correlation = true
correlation_scope.adequate_standard_coverage = true
delivery_readiness.real_lenovo_geometry.status = pass
delivery_readiness.calibrated_acceptance_criteria.status = pass
delivery_readiness.material_allowables_and_failure.status = pass
delivery_readiness.experimental_correlation.status = pass
delivery_readiness.verdict = not_ready_for_final_delivery
delivery_readiness.blocking_gap_count = 1
remaining blocking gaps = h112_full_body_contact_physics
h112_full_body_contact_physics.status = partial
h112_contact_validation_scope.mode = missing_h112_contact_validation
h112_full_body_contact_physics.evidence.h112_contact_validation_ready = false
h112_full_body_contact_physics.evidence.adequate_contact_validation_response_comparison = false
```

Full manifest coverage is tested without running all 120 simulations:

```text
case_count = 120
H1-17 Bare System Drop Test = 84
H1-17 TCO Corner Drop = 32
H1-12 Weight Drop Test = 4
run_fem_drop_study = 116
run_weight_drop_contact = 4
```
