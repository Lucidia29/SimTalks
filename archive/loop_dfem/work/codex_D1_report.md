# Codex D1 FD Report

## Scope
- Implemented independent centered finite-difference golden reference for `fem_forward(scene, theta)`.
- Public API only: `d1_scene()` and `fem_forward(...)`.
- No adjoint or gradient API used.

## Result
- Baseline theta: `E=1.0e7`, `nu=0.0`
- Baseline `L`: `4.383484725849e-05`
- Converged `dL/dE`: `-4.383484769610e-12`
- Converged `dL/dnu`: `-2.478053109933e-06`
- `dL/dE < 0`: PASS

## Consistency
- `dL/dE` adjacent relative differences:
  - `h/E 1e-2 -> 1e-3`: `9.900e-05`
  - `h/E 1e-3 -> 1e-4`: `9.901e-07`
- `dL/dnu` adjacent relative differences:
  - `h 1e-2 -> 1e-3`: `1.281e-04`
  - `h 1e-3 -> 1e-4`: `1.347e-06`

## Verification
- Command: `python loop_dfem/work/fd_reference_fem.py`
- Status: PASS
- Output JSON: `loop_dfem/work/golden_D1.json`
