# Structural FEM modal/vibration solver plan

## Scope

Add a small-scale structural modal analysis solver under `simtalks.solid`.
This is a CPU/numpy Tet4 linear-elastic solver for vibration and modal
analysis. It complements the existing Warp explicit solver instead of replacing
it.

## Staged loop

### Stage 0 - contract

- Keep the implementation standalone in `simtalks/solid/fem_modal.py`.
- Reuse the framework style: deterministic, explicit capabilities metadata, and
  direct numpy V&V tests.
- Do not touch DEM, coupling, scene runner, or external solver adapters.

### Stage 1 - modal kernel

- Assemble dense global stiffness `K` for constant-strain Tet4 isotropic linear
  elasticity.
- Assemble either lumped or consistent mass `M`.
- Apply fixed-node or fixed-DOF constraints by DOF elimination.
- Solve `K phi = omega^2 M phi` through mass-normalized symmetric eigenproblems
  using only `numpy.linalg`.
- Return mass-normalized full-field modes with constrained DOFs restored as zero.

### Stage 2 - vibration analysis

- Project initial displacement/velocity onto modal coordinates.
- Reconstruct undamped or underdamped free-vibration response by modal
  superposition.
- Compute harmonic frequency response to nodal force fields with modal damping.

### Stage 3 - V&V gate

- Rigid-body check: unconstrained single Tet4 has six near-zero modes.
- Mass-orthogonality check: returned modes satisfy `Phi.T M Phi = I`.
- Closed-form anchor: fixed-free slender bar first axial frequency approaches
  `sqrt(E/rho)/(4L)`.
- Frequency response sanity: response peaks near the first mode under end load.

## Non-goals

- Sparse assembly/eigensolvers.
- Implicit transient integration.
- Nonlinear geometry, plasticity, damping matrix assembly, contact, or coupling.
- Production-scale meshing workflows.

## Antigravity/Gemini review status

The requested verifier is callable through `agy`:

- interactive: `agy`, then `/model` -> `gemini 3.1 pro`;
- non-interactive: `agy --model "gemini 3.1 pro" --print "<review prompt>"`.

The review request is recorded in `dev/review/13_structural_modal_gemini.md`.
Initial execution was blocked by the permission layer until Rui explicitly
approved code disclosure to Antigravity/Gemini. After approval, Gemini 3.1 Pro
reviewed the implementation, findings were fixed, and Gemini follow-up review
reported Clean Pass.

## Stage result

Implemented:

- `simtalks/solid/fem_modal.py`
- `tests/test_fem_modal.py`
- public exports in `simtalks/solid/__init__.py`

Local gates:

- modal MVP: 11 passed
- solid/ABI regression slice: 44 passed
- known Warp coupling review test passes with `--assert=plain`: 6 passed
