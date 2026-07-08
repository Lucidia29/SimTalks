# Gemini 3.1 Pro Review 40: H1-12 v6 Contact Pressure/Area Diagnostics-v1

Date: 2026-07-08

Model: Gemini 3.1 Pro (High)

Command mode: `agy.exe --print`

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`
- `out/drop_study/agent_report.json`
- `out/drop_study/delivery_readiness_audit.json`
- `out/drop_study/agent_report_certified_geometry_acceptance_material_correlation.json`
- `out/drop_study/delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`

## Gemini Verdict

Accepted. No blockers for this checkpoint.

## Gemini Findings

- The pressure/area diagnostic is technically coherent for the current
  surface-tributary-area v6 approximation.
- It is correct to report pressure as unavailable when contact-v6 falls back to
  uniform node weights. Computing pressure without area support would fabricate
  bad data.
- It is correct to mark unavailable area-backed pressure as a case risk through
  `h112_contact_pressure_area_unavailable`.
- It is correct not to hard-gate pressure magnitude yet, because no calibrated
  Lenovo/HWPA pressure allowable exists.
- The delivery audit remains conservative: the strongest smoke audit still
  reports `verdict = not_ready_for_final_delivery`,
  `final_delivery_ready = false`, and keeps
  `h112_full_body_contact_physics` as the blocking gap.

## Gemini Minor Notes

- Add an explicit solver test that forces the v6 fallback to uniform node
  weights and verifies pressure is unavailable rather than fabricated.
- Future work should correlate `max_mean_contact_pressure_Pa` and
  `max_nodal_contact_pressure_Pa` against calibrated material/physical-test
  limits before turning pressure magnitude into a hard gate.

## Codex Disposition

- Added
  `test_weight_drop_contact_six_dof_pressure_unavailable_on_area_fallback` to
  force v6 surface-area fallback and verify:
  - `block_patch_contact_weighting = uniform_node_area_fallback_v6`,
  - `block_patch_pressure_available = false`,
  - `block_patch_contact_area_total_m2 = 0`,
  - mean and max pressure histories are zero rather than fabricated.
- Existing Agent tests cover `h112_contact_pressure_area_unavailable` risk
  classification.
- Local gates after disposition:
  - `python -m pytest -q tests/test_drop_study.py -k "pressure or six_dof"`
    -> `3 passed, 35 deselected in 0.71s`
  - `python -m pytest -q tests/test_drop_agent_loop.py -k "pressure"`
    -> `2 passed, 48 deselected in 0.53s`
  - `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
    -> `88 passed in 39.04s`
  - `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
    -> `128 passed in 58.45s`

Final delivery remains blocked by `h112_full_body_contact_physics`.
