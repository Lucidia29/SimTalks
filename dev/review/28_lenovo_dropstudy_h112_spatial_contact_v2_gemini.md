# Gemini 3.1 Pro Review 28: H1-12 Spatial Footprint Contact-v2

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

Gemini confirmed H1-12 contact-v2 is a meaningful proxy step beyond
contact-v1, but found three issues:

1. High: footprint normal tolerance was too wide and could select nodes on the
   opposite cover of a thin UUT.
2. Medium: contact stiffness was weighted by nodal mass, which could bias
   multi-material contact toward denser materials.
3. Medium: the hard block still has no rotational DOFs, so edge/corner gouging
   and block tilt are not represented.

Gemini also added direct verification tests for footprint selection, tilted
axes, and zero-damping energy drift.

## Fixes Applied

- Changed footprint normal filtering to use seed-surface normal spread capped
  at `5.0e-4 m`.
- Added `test_block_footprint_nodes_do_not_select_opposite_thin_cover`.
- Replaced mass-proportional contact weights with uniform contact-node weights.
- Added contact histories:
  - `block_patch_contact_weights`,
  - `block_patch_contact_weighting`.
- Added report warning `h112_rigid_block_no_rotation` for the default
  contact-v2 path.
- Documented that uniform contact-node weighting is still a proxy for future
  tributary-area contact integration.

## Round 2 Verdict

Clean pass.

Gemini verified that all previous findings are resolved sufficiently for a
proxy automation step and found no new blocker.

Gemini-ran evidence:

```text
Local target gate
57/57 passed

Expanded gate
97/97 passed
```

Local Codex evidence:

```text
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py
57 passed in 55.51s

python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py
97 passed in 73.62s
```
