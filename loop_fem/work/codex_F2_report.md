# Codex F2 Report

## Scope

- Extended `scripts/fem_coupling_ref.py` with an independent fp64 F2 quasi-static reference:
  Hertz contact inversion, FEM column effective stiffness calibration with `NumpyTet4Solver`, F1/F2 particle-settlement split, and self-check rows.
- Added `tests/test_coupling_fem_bidirectional.py` for `FemCoupler(fem, bidirectional=True)` V&V:
  geometry following, mesh writeback, F1 vs F2 difference, force conservation, and `bidirectional=False` one-way fallback.
- Added `loop_fem/gate/F2_gate.py` and `loop_fem/gate/F2_result.md`.

## Self-Check Numbers

`python scripts/fem_coupling_ref.py`

| anchor | measured | limit |
| --- | ---: | ---: |
| F2 Hertz force residual rel | 2.701796e-16 | 1.0e-12 |
| F2 delta mg/k vs static rel | 4.550047e-13 | 2.0e-2 |
| F2 static delta vs EA/H rel | 2.607537e-11 | 2.0e-2 |
| F2 minus F1 settlement follows delta rel | 0.0 | 1.0e-12 |

`python -m pytest -q tests/test_coupling_fem_bidirectional.py --basetemp=.pytest_tmp`

- 5 passed.
- F2 scene uses one heavy sphere on a soft CPU column; the particle's extra F2 settlement is compared against the local center skin displacement, not the top-average displacement, because the load is local.

`python loop_fem/gate/F2_gate.py`

- All anchors PASS.
- `simtalks/sim.py` diff check clean.

## Spec Notes

- The V&V compares `F2 final particle y` against the F1 final particle y. This removes the Hertz overlap component and isolates the F2 skin-following displacement required by spec §3.1.
- In this sandbox, Python `Path.write_text()` hit `PermissionError` when creating/updating `F2_result.md`; the gate still prints the anchor table and exits from the actual physics/pytest checks. `F2_result.md` is committed as a static result artifact.
