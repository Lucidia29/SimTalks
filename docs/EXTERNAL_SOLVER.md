# External-solver adapters — validate the framework on a trusted backend

**Status**: decision + R6 prototype (2026-06-19). Companion to
[R5b_SOLVER_ABI_DESIGN.md](R5b_SOLVER_ABI_DESIGN.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Decision

Stop chasing bit/numeric parity between our own DEM solver and commercial codes.
Instead, **wrap mature commercial solvers (Rocky, EDEM, ZWDEM) as backends behind the
Solver ABI and validate / demo the *framework* on top of that trusted forward.**

### Why

1. **Numeric "matching" is partly impossible — and not our value.** Two validation
   cases (EDEM screw conveyor; Rocky angle-of-repose) surfaced differences that are
   **valid model-convention divergences, not bugs**. Concretely, at strict same-config
   (both Hertz + Mindlin-Deresiewicz + shared packed init, μ_r=0.3) the repose angle
   was **SimTalks 18.67° vs Rocky 37.53°** — both clean cones (R²>0.99). Isolation
   showed the base contact matches (both flat at μ_r≈0) and the entire gap is the
   rolling-resistance model: our reduced-radius CDT (textbook Ai et al.) vs Rocky's
   "Type A: Constant Moment", which is ~2× stronger and **non-portable by μ_r value**.
   You cannot "align" two equally-valid conventions, and doing so is not where SimTalks
   differentiates.
2. **The moat is the layer, not the solver** — agent-native orchestration + differentiable
   calibration/optimization. A trusted backend means *the numbers are the commercial
   software's numbers* → instant credibility, effort back on the differentiator.
3. **The architecture already anticipated this** — the Solver ABI has an external-adapter
   slot; this just promotes it to a first-class, prioritized path.

## Design

```
agent-native orchestration  (LLM-driven setup / iterate / analyze)
        │
        ▼
   Solver ABI  (simtalks.core.solver)  ◄── one contract, capabilities()-dispatched
        │
   ┌────┴───────────────┐
   ▼                    ▼
 own solvers       external adapters         GradientProvider (separate)
 (particle/…,      (RockyDEM, EDEM, ZWDEM)   surrogate / finite-difference
  native adjoint)   = trusted numerics        around ANY forward, incl. black-box
```

- An adapter presents `capabilities()` / `from_spec()` / `observe()` honestly. The
  numerics are the backend's; the adapter **does not reimplement physics**.
- **Differentiability is preserved without native adjoints.** Per the ABI, diff is a
  *separate* `GradientProvider`, not a solver method. Around a black-box backend it is
  **surrogate or finite-difference** gradients — which is exactly the capability the
  commercial tools lack. This reframes the moat *more* defensibly: "SimTalks adds
  differentiable calibration/optimization to the solver you already trust."
- **The own differentiable solver is NOT abandoned — it is decoupled from the critical
  path.** It stays a parallel long-game whose native adjoints are the premium (exact,
  cheap-gradient) option, and whose no-license / open nature is a strategic hedge. The
  framework demo does not wait for it to match commercial numerics.

## ABI feedback: batch vs interactive

`ExternalSolver` (`advance_to` / `next_output_time` / `can_step`) assumes an **interactive,
FMU-style** co-sim. Commercial DEM tools like Rocky are **batch**: one
`--simulate` runs the whole problem to completion. The Rocky adapter therefore implements
the base `Solver` with **`capabilities().steppable = False`** + a blocking `run()`, and
does *not* claim the interactive interface. → The ABI should grow a **`BatchSolver` /
run-to-completion variant** (declare `steppable=False`; `run()` / `results()` instead of
`advance_to`). Live field coupling with a batch backend needs the backend's own co-sim
API and is out of scope for the batch path (`coupling_fields=[]`).

## Prototype: `RockyDEM` (`simtalks/external/rocky.py`)

ANSYS Rocky as a batch black-box DEM backend. `run()` drives Rocky **fully headless** via
subprocess — `build (--script)` → `--simulate` → `export (--script)` — then reads the
exported particle centroids. Capabilities: `particle/dem`, `steppable=False`,
`state_access=observable`, `differentiable=none`, `precision=fp64`, `deterministic=True`
(CPU). Hard-won headless specifics (in [validation/.../rocky/README.md](../validation/angle_of_repose/rocky/README.md)):
`app.SaveProject` (not `project.SaveProject`, which pops a GUI dialog), hardcoded paths
(Rocky's macro sandbox `__file__` is bogus), `GetCellCenterAsArray(TimeStep)` for
positions. The case geometry/materials/process live in the Rocky build script the adapter
invokes (passed as a path, default = the angle-of-repose template); a general
spec→Rocky-script generator is the next step.

## Roadmap

1. **RockyDEM** — done (prototype): build/simulate/export headless, ABI-conforming.
2. **EDEM adapter** (EDEMpy) and **ZWDEM adapter** — same ABI surface.
3. **Generalize the build template** — spec-driven Rocky/EDEM scene generation (geometry,
   materials, motions, inputs) instead of a per-case script.
4. **Differentiable layer on the backend** — a `GradientProvider` doing surrogate/FD
   gradients around the adapter. First demo writes itself from the rolling finding:
   **auto-calibrate the backend's μ_r to a target experimental repose angle** (turns
   "can't match across codes" into "we calibrate the solver you trust").
5. **CHT / heat-sink** — same pattern over a trusted CFD/CHT backend (Fluent), + the
   differentiable optimization layer.

## Caveats

- **Licensing/cost**: demos need the user's commercial license. Fine for validation/demo;
  for product, the own no-license solver retains strategic value — keep it alive.
- **"Just a wrapper" critique**: answered only by making the agent-native + differentiable
  value crisp and real — those are what the wrapper adds and the backend lacks.
