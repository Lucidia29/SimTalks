# Stage review request - structural FEM modal/vibration solver

Reviewer requested by Rui: Antigravity default Gemini PRO 3.1.

## Execution status

Executed after Rui explicitly approved sending the listed workspace source files
to Antigravity/Gemini for review. `agy` is available and can select Gemini 3.1
Pro.

Checked locally:

- `antigravity` command: not found
- `gemini` command: not found
- `agy` command: found at `C:\Users\Rui\AppData\Local\agy\bin\agy.exe`
- `agy --print "请只输出 OK"`: returned `OK`
- `agy --model "gemini 3.1 pro" --print ...`: model argument accepted
- Antigravity GUI app: installed at
  `C:\Users\Rui\AppData\Local\Programs\antigravity\Antigravity.exe`
- tool discovery: no Antigravity or Gemini review tool
- plugin install candidates: no Antigravity or Gemini plugin
- workspace `.env`: no Gemini key name detected
- process environment: no Gemini/Google API key name detected

Attempted non-interactive review command shape:

```powershell
agy --model "gemini 3.1 pro" --print "<review prompt>" --print-timeout 5m
```

Result: blocked before execution because it would send workspace code to an
external model endpoint without explicit disclosure approval. Rui then approved
the disclosure, and the review was rerun successfully.

## Review package

Files to review:

- `simtalks/solid/fem_modal.py`
- `tests/test_fem_modal.py`
- `simtalks/solid/__init__.py`
- `dev/plans/STRUCTURAL_MODAL_SOLVER_PLAN.md`

## Required review questions

1. Is the Tet4 stiffness block
   `V * (lambda outer(grad_a, grad_b) + mu outer(grad_b, grad_a)
   + mu dot(grad_a, grad_b) I)` consistent with
   `sigma=lambda tr(eps) I + 2 mu eps` and
   `f_a = V sigma grad_N_a`?
2. Does the mass-normalization transform correctly solve
   `K phi = omega^2 M phi` for both lumped and consistent mass?
3. Are fixed-node/fixed-DOF constraints applied by elimination without leaking
   constrained DOFs into returned modes?
4. Are modal projection, free-vibration reconstruction, and harmonic response
   formulas dimensionally correct for mass-normalized modes?
5. Are the tests sufficient for a minimal research-grade solver, and what
   missing cases should block promotion beyond MVP?

## Gemini review result

Round 1 command:

```powershell
agy --model "gemini 3.1 pro" --print "<adversarial review prompt>" --print-timeout 5m
```

Round 1 verdict: **No blockers**.

Findings:

- Medium: `project_initial_state` / `free_vibration_response` did not reject
  nonzero constrained initial DOFs.
- Medium: `frequency_response` did not guard singular denominators at undamped
  resonance or zero-frequency rigid modes.
- Medium: damped free-vibration path was untested.
- Medium: `fixed_dofs` boolean-mask detection should use `dtype.kind == "b"`.
- Low: `nodal_mass` was assembled but not exposed/used.
- Low: `_result_or_solve` could silently reuse a restricted cached modal result.

Fixes:

- Added constrained-DOF zero validation for projected initial displacement and
  velocity.
- Added singular harmonic-response guard with explicit `ValueError`.
- Added damped free-vibration envelope test.
- Switched boolean mask detection to `dofs.dtype.kind == "b"`.
- Exposed `nodal_mass` as an observable.
- Removed implicit modal-result reuse; response helpers solve fresh unless
  modes are passed explicitly.
- Removed the remaining write-only `_last_result` dead code after follow-up
  review.

Round 2 verdict after fixes: **Clean Pass**. Gemini reported all prior findings
fixed, no remaining blockers, and no new high/medium issues.

## Local gates

- `python -m pytest -q tests/test_fem_modal.py`
  - 11 passed
- `python -m pytest -q tests/test_fem_modal.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py`
  - 44 passed
- `python -m pytest -q --assert=plain tests/test_coupling_fem_review_fixes.py`
  - 6 passed

Known environment issue:

- Standard `python -m pytest -q tests/test_coupling_fem_review_fixes.py`
  fails during collection before running tests. The traceback points to
  `C:\_Projects\SimTalks\...` while the active repo is
  `C:\_Projects\_SimTalks\...`; the same test passes with
  `--assert=plain`. This is treated as a pytest assertion-rewrite/Warp source
  extraction cache/path issue, not a modal solver failure.
