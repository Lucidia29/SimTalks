# Gemini 3.1 Pro Review 35: Acceptance and Material Failure Provenance

Date: 2026-07-08

Model: Gemini 3.1 Pro (High)

Command mode: `agy.exe --print`

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`
- `out/drop_study/certified_region_rules.json`
- `out/drop_study/proxy_certified_geometry_material_mesh.json`
- `out/drop_study/agent_report_certified_geometry_acceptance_material.json`
- `out/drop_study/delivery_readiness_audit_certified_geometry_acceptance_material.json`

## Gemini Verdict

Pass. No blockers or major findings.

Gemini found the provenance tracking requirements implemented accurately and
conservatively.

## Gemini Findings

- Acceptance states are correctly enforced: certified acceptance requires
  `certification_id`; audit status is `pass` for certified rules, `partial` for
  custom uncertified rules, and `missing` for defaults.
- Material-failure states are correctly enforced: certified material failure
  requires `certification_id`, `failure_model`, and
  `calibration_dataset_id`. The audit requires both material rules and certified
  failure provenance before returning `pass`.
- Final delivery readiness is not overstated. Even when geometry, acceptance,
  and material evidence pass, `h112_full_body_contact_physics` and
  `experimental_correlation` remain blocking gaps, and the verdict remains
  `not_ready_for_final_delivery`.
- Backward compatibility is preserved for legacy region-rule JSON and mesh
  JSON/NPZ formats through aliases and optional metadata.
- Tests are meaningful for the provenance contracts, including partial and pass
  audit states and required-field rejection.
- Documentation is accurate and does not overclaim. It explicitly keeps
  material nonlinearity, damage evolution, robust solid contact, and real
  validation outside the current solver claim.

## Minor Suggestion

- Certification flags currently accept boolean literals and integer `0`/`1`.
  This is strict and suitable for machine-authored data. For more forgiving
  manual JSON editing, future work may optionally accept string values such as
  `"true"`, `"false"`, `"1"`, and `"0"`.

## Codex Disposition

- No code change required for the minor suggestion in this node. The current
  strict parsing is preferred for certification evidence because it avoids
  ambiguous manual input.
- The previous `agentapi` path failed because `ANTIGRAVITY_LS_ADDRESS` was not
  set, but the direct `agy.exe --print` path successfully completed this review.
