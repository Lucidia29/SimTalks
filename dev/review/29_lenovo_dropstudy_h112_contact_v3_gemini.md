# Gemini 3.1 Pro Review 29: H1-12 Hard-Block Tilt Contact-v3

Date: 2026-07-08

## Scope

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`

## Round 1 Verdict

Conditional pass.

Gemini verified that the small-angle contact-v3 kinematics and contact torque
equations are mathematically consistent:

- block normal displacement:
  `q_block + theta_axis1 * v - theta_axis2 * u`
- torque about footprint axes:
  `tau_axis1 = -sum(F_i * v_i)`,
  `tau_axis2 = sum(F_i * u_i)`

Main condition:

- Contact-v3 needed a contact-node CFL guard for non-uniform nodal masses. The
  previous pair-level patch mass bound could be too permissive when one contact
  node was much lighter than the patch average.

Low/informational findings:

- Rotational gravity potential is omitted at second order and is negligible
  for the small-angle proxy.
- Lateral friction/slip and full 3D ball/block/UUT contact remain out of
  scope and must stay explicitly documented.

## Fixes Applied

- Added `_recommended_weighted_node_dt`.
- `run_weight_drop_contact` now limits time step by:
  `dt <= safety * min_i sqrt(m_i / (K_patch * w_i))`.
- Added `test_weight_drop_contact_dt_uses_lightest_weighted_contact_node`.
- Kept report warning `h112_contact_v3_limited_rigid_body` and documentation
  for the remaining proxy limitations.

## Round 2 Verdict

Clean pass.

Gemini verified the CFL finding is resolved, limitations are adequately
documented, and no new blockers were introduced.

Gemini-ran evidence:

```text
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py
61 passed in 68.50s
```

Local Codex evidence:

```text
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py
61 passed in 69.51s

python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py
101 passed in 87.94s
```
