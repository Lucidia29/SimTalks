# Gemini Review 20 - Lenovo External Mesh JSON

Reviewer: Antigravity / Gemini 3.1 Pro
Date: 2026-07-08
Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/PROJECT_PLAN.md`
- `docs/drop_study/AGENT_WORKFLOW.md`

## Verdict

Pass for current proxy demo / partial L4 external-input contract.

## Findings

- No blocker: the external mesh JSON contract is clear and moves the Agent
  beyond a proxy-only workflow.
- No blocker: rotating external mesh coordinates while keeping node ids stable
  preserves named-region maps.
- Major: the initial implementation parsed mesh JSON repeatedly inside case
  loops. This would be too expensive for large real product meshes.
- Minor: negative tests for malformed mesh arrays were missing.

## Actions Taken

- Cached parsed mesh JSON once at `run_agent` scope and passed the parsed data
  into each case model builder.
- Kept independent FEM construction per case so each simulation still has a
  clean state.
- Added malformed mesh tests for bad node shape and out-of-range element node
  ids.

## Local Gate After Fixes

```text
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py
30 passed in 11.04s

python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py
67 passed in 30.18s

python scripts/drop_agent_loop.py --mesh-json out/drop_study/proxy_mesh_input.json --limit-h117 1 --run-h112 --duration 0.001 --output out/drop_study/agent_report_mesh.json
case_count = 5
risk_count = 0
```

## Final-delivery Gaps Reconfirmed

- Real CAD healing and automated meshing are still upstream of this JSON
  contract.
- Large product meshes should eventually use a binary container such as NPZ,
  HDF5, or VTK instead of JSON.
- Component-region extraction from CAD part names is still required for final
  delivery.
