# Gemini Review 14 - Lenovo DropStudy L0/L1

Reviewer: Antigravity / Gemini 3.1 Pro  
Date: 2026-07-08  
Scope:

- `docs/drop_study/LENOVO_REQUIREMENTS.md`
- `docs/drop_study/PROJECT_PLAN.md`
- `simtalks/solid/drop_study.py`
- `tests/test_drop_study.py`

## Verdict

Conditional pass with blockers.

## Findings

- Blocker: peak acceleration and peak von Mises were tied to
  `record_interval`, so sparse history output could miss the damaging instant.
- Blocker: Coulomb friction was a sharp step at low tangential velocity, which
  can induce chatter in explicit contact.
- Blocker / performance: current v0 performs host-side contact and stress
  diagnostics; scalable GPU DropStudy needs Warp-side reduction and contact
  assembly.
- Major: convertible stand, tent, and tablet modes were not represented in the
  case-generation API.
- Major: tests were closer to smoke tests than physical V&V; more physics
  gates are needed before L2/L3.
- Scope warning: H1-12 weight drop is not covered by rigid-plane v0 and must
  remain a separate L3 development item.
- Scope warning: Lenovo acceptance depends on plastic deformation, glass crack,
  cover crack, display function, and battery mark proxies; these are not solved
  by linear elastic v0.

## Actions Taken

- Updated `run_fem_drop_study` to update peak acceleration and peak von Mises
  every solver step, independent of `record_interval`.
- Added low-speed friction regularization via
  `RigidPlaneTarget.friction_regularization_mps`.
- Added `LenovoDropCaseSpec.product_mode` and `product_modes` expansion for
  H1-17 convertible modes.
- Expanded `tests/test_drop_study.py` from 6 to 9 tests, adding regression
  coverage for convertible expansion, regularized friction, and peak metric
  independence from history interval.
- Documented L1 limitations and deferred GPU/H1-12/material-nonlinearity work
  in `docs/drop_study/PROJECT_PLAN.md`.

## Local Gate After Fixes

```text
python -m pytest -q tests/test_drop_study.py
9 passed in 1.93s

python -m pytest -q tests/test_drop_study.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py
26 passed in 5.79s
```
