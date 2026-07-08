# Gemini 3.1 Pro Review 37: Experimental Correlation Evidence-v1

Date: 2026-07-08

Model: Gemini 3.1 Pro (High)

Command mode: `agy.exe --print`

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`
- `out/drop_study/certified_correlation.json`
- `out/drop_study/agent_report.json`
- `out/drop_study/delivery_readiness_audit.json`
- `out/drop_study/agent_report_certified_geometry_acceptance_material_correlation.json`
- `out/drop_study/delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`

## Gemini Verdict

Accepted. The implementation establishes the correlation evidence contract and
audit mechanisms while maintaining strict delivery safety.

## Gemini Findings

- The correlation contract avoids overclaiming final Lenovo experimental
  validation because the smoke fixture is labelled as a contract fixture rather
  than real Lenovo test data.
- Requiring `certification_id`, `dataset_id`, and `correlation_source` provides
  traceability for future real production data.
- The delivery-readiness audit remains conservative: `experimental_correlation`
  is still a blocker unless evidence is both certified and fully covers the
  executed manifest standards.
- The strongest audit correctly remains `not_ready_for_final_delivery` because
  `h112_full_body_contact_physics` is still a blocker.
- No blockers or major findings were raised.

## Gemini Minor Suggestions

- Add coverage for correlation data that includes standards not in the current
  manifest.
- Keep partial-coverage and malformed-evidence negative tests in place.
- Ensure `correlation_scope` makes the smoke-fixture status clear enough for
  downstream automation.

## Codex Disposition

- Added
  `test_correlation_ignores_extra_nonexecuted_standard_coverage`.
- Existing tests already cover uncertified evidence, certified evidence missing
  required dataset id, certified evidence missing H1-12 coverage, and certified
  evidence that closes only `experimental_correlation`.
- `out/drop_study/certified_correlation.json` uses
  `correlation_source = contract_smoke_fixture_not_real_lenovo_test_data`, and
  each standard entry states that it must be replaced with real Lenovo/HWPA
  physical correlation evidence before delivery.
- Refreshed local gates after disposition:
  - `python -m pytest -q tests/test_drop_agent_loop.py`
    -> `45 passed in 39.30s`
  - `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
    -> `80 passed in 40.10s`
  - `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
    -> `120 passed in 60.36s`

No code blocker remains from this review. Final delivery remains blocked by
`h112_full_body_contact_physics`.
