# SimTalks Lenovo DropStudy Project Plan

Status: started 2026-07-08.

## 0. Objective

Build an Agent-native electronic-product drop-study project for the Lenovo AI
CAE scenario in `assets/2025 联想AI需求文档.pptx`.

The final target is not merely a numerical kernel. It must automate the flow:

1. Read or generate a product/test definition.
2. Expand Lenovo H1-12 and H1-17 test standards into simulation cases.
3. Run the drop/impact solver.
4. Check energy, contact, stress, acceleration, and design-rule proxies.
5. Return pass/fail evidence and optimization suggestions.
6. Pass an independent review loop with Gemini 3.1 Pro.

## 1. Ground Truth From The PPT

The CAE ask centers on:

- H1-12 Weight Drop Test: `2.5 kg` impactor from `25 cm` onto a
  `100 x 50 x 20 mm` hard block on LCD/battery/structural locations.
- H1-17 Bare System Drop Test: free-drop cases at `75 mm`, `15 cm`, `30 cm`,
  and `45 cm` over wood, concrete with vinyl carpet, or steel plate, with face
  and corner orientation expansion.
- Design-guidance checks for IO clearance, LCD hook/adhesive gaps, and OLED
  sponge/adhesive stack-up.

Detailed extraction is in `LENOVO_REQUIREMENTS.md`.

## 2. Current SimTalks Starting Point

Available:

- `FemSolid`: Tet4, small-strain, linear elastic, lumped mass, central
  difference explicit dynamics.
- `MpmImpact`: Phase-0 elastic MLS-MPM scaffold for longer-term impact/large
  deformation.
- `FemCoupler`: DEM-FEM bidirectional and dynamic surface-velocity coupling.
- Existing V&V culture: patch tests, wave speed, energy, deterministic
  coupling checks.

Missing for final Lenovo delivery:

- Rigid-plane and body-body contact as first-class solid contact.
- H1-12 full 3D steel ball / hard block / UUT contact.
- Multi-body bonded assembly semantics.
- Material nonlinearity, damage, crack/failure criteria, and display/glass
  risk model.
- Geometry/mesh ingestion and named region mapping.
- Agent-level standard expansion, result inspection, and recommendation
  generation.

## 3. Development Ladder

### L0: Requirements and Case Standardization

Deliverables:

- PPT-derived requirement document.
- Machine-readable H1-12/H1-17 case specs.
- Review prompt for Gemini to challenge requirement interpretation.

Gate:

- Every numeric standard in the PPT appears in the document or spec.
- Open questions are explicit, especially Lenovo HWPA-confirmed test points.

### L1: DropStudy v0, Rigid Plane Impact Over FemSolid

Deliverables:

- `simtalks/solid/drop_study.py`
- Drop height to impact velocity conversion.
- Rigid plane penalty contact with damping and optional friction.
- Time histories: contact force, penetration, kinetic/strain energy, peak
  acceleration, max von Mises stress.
- Unit tests for the physics wrapper and Lenovo standard expansion.

Gate:

- Height to velocity matches `sqrt(2gh)`.
- A simple elastic body impacts a rigid plane and records nonzero contact force
  without NaN.
- Stress/acceleration/contact histories are finite and have expected shape.
- Peak metrics are updated every solver step and cannot be missed by sparse
  history recording.
- Coulomb friction is regularized at low tangential speed to avoid contact
  chatter in the explicit loop.

Known L1 limitations:

- Contact assembly and diagnostics are host-side. This is acceptable for the
  first small-case gate, but it is not a GPU-performance implementation.
- Per-step max von Mises readback is used to keep peak values honest. A Warp
  reduction kernel is required before claiming scalable GPU DropStudy.
- Rigid plane contact is nodal penalty contact. It is not yet robust body-body
  contact or H1-12 block/impactor contact.

### L2: H1-17 Bare-System Case Generator

Deliverables:

- Orientation enumeration for bottom/top/right/left/front/rear and corners.
- Surface presets for lauan wood, concrete with vinyl carpet, and steel plate.
- Burn-in/power-state metadata as Agent-visible tags.
- Proxy Agent runner integration through `scripts/drop_agent_loop.py`.

Gate:

- Generated cases match H1-17 counts and heights.
- TCO corner cases generate 8 steel-plate corner drops.
- A report generated from the Agent runner contains H1-17 standard metadata,
  impact velocity, peak response values, status, reasons, and suggestions.

Status:

- Partial complete. Case generation and proxy Agent reporting are implemented.
  The demo proxy body is now rotated per face/corner orientation before each
  H1-17 run, so orientation is no longer metadata-only for the built-in proxy
  model. Real product CAD/mesh transforms and named part/region mapping remain
  open.

### L3: H1-12 Weight Drop Approximation

Deliverables:

- Hard block geometry and location metadata.
- Dropped `2.5 kg` mass from `25 cm` converted to:
  - v0 equivalent half-sine impulse/load path for traceable fallback,
  - v1 rigid impactor / hard-block / UUT patch contact path for fallback,
  - v2 rigid impactor / hard-block / spatial footprint contact path for the default
    proxy Agent workflow.
- Later: full explicit 3D steel ball / hard block / UUT contact.

Gate:

- 25 cm impact velocity is correct.
- Front/rear and upside-down variants are generated.
- LCD/battery/structural vendor probes are required, not optional.
- Equivalent H1-12 report carries mass, height, pulse duration, impulse, peak
  force, and load-node count.
- Contact-v2 H1-12 report carries mass, height, block size, block mass,
  initial impactor momentum, contact stiffnesses, load-node count, contact-node
  count, and spatial contact model metadata.
- Contact-v2 histories include impactor-block force, block-patch force,
  block-patch active node count, support contact force, rigid-body states,
  stress, acceleration, and energy.
- Contact-v2 energy diagnostics include rigid-body kinetic energy, contact
  spring energy, gravity potential energy, total tracked energy, and relative
  energy-change metrics in the Agent report.

Status:

- Partial complete. `WeightDropEquivalentCase` and
  `run_equivalent_weight_drop` provide the v0 fallback. `WeightDropContactCase`
  and `run_weight_drop_contact` now provide the default contact-v6 proxy path:
  explicit spherical impactor geometry for the steel-ball/block pair plus a
  six-DOF rigid hard block with finite bottom-face normal/tangential penalty
  contact and surface-tributary contact-node weights. The UUT has body gravity
  and optional support-plane contact. This is closer to the Lenovo H1-12
  procedure than a prescribed half-sine pulse or one average patch compression,
  and the Agent now reports small-angle and tangential penalty-energy
  diagnostics. It is still not the final validated 3D steel-ball / hard-block /
  UUT contact solver.

### L4: Agent Orchestration

Deliverables:

- A small Agent loop script that:
  - reads a JSON test standard,
  - builds cases,
  - runs `DropStudy`,
  - checks histories,
  - emits a pass/fail/risk report and suggested design changes.

Gate:

- The loop fails loudly on missing named regions or invalid energy/contact
  histories.
- The report ties every recommendation to a rule, threshold, or simulation
  observable.

Status:

- Partial complete. `scripts/drop_agent_loop.py` expands standards, runs a
  coarse proxy FEM body, classifies risk from stress/acceleration/contact
  proxies, and writes a JSON report. H1-12 now defaults to contact-v6 with
  explicit spherical impactor geometry, six-DOF hard-block state, finite
  bottom-face normal/tangential contact, and clipped surface-tributary
  contact-node weights. It can fall back to contact-v5 through
  `--h112-model contact-v5`, contact-v4 through `--h112-model contact-v4`,
  contact-v3 through `--h112-model contact-v3`, contact-v2 through
  `--h112-model contact-v2`, contact-v1 through `--h112-model contact-v1`, or
  the old equivalent pulse through `--h112-model equivalent`.
  Proxy named-region generation and validation are implemented for H1-12, and
  the report includes temporal regional displacement/speed/stress summaries for
  `hard_block_front_edge`, `lcd_panel`, `battery_pack`, covers, hinge, IO, and
  structural frame. External Tet4 mesh JSON and NPZ inputs are implemented as
  first real-preprocessor contracts. CAD healing, meshing, and automatic
  component extraction remain open. Component-region risk thresholds and
  suggestions are now configurable through `--region-rules-json`, but they are
  still proxy allowables rather than calibrated Lenovo criteria.
  Element-material assignments now also produce material-group temporal stress
  response and optional material allowable risk diagnostics, but these are
  linear-elastic proxy checks rather than plasticity, fracture, or fatigue
  criteria.

### L5: Productization And Review

Deliverables:

- Gemini 3.1 Pro review packet after each major node.
- Final review document: requirements coverage, solver scope, tests, known
  limits, and next work.
- Baseline data acquisition plan in `H112_BASELINE_DATA_ACQUISITION.md`, with
  public LS-DYNA, academic, other-solver, and certified H1-12 evidence kept in
  separate tiers.

Gate:

- Gemini review has no unresolved blocker.
- Local tests pass.
- Completion audit maps every PPT-derived requirement to current evidence or
  explicitly documented limitation.

## 4. Engineering Boundary

This project must not claim LS-DYNA/Abaqus Explicit parity until it has:

- robust solid contact,
- material nonlinearity and failure,
- named part/region mapping,
- mesh convergence evidence,
- real Lenovo-like geometry cases,
- review against experimental acceptance criteria.

The near-term product claim should be:

> Agent-native DropStudy automation for Lenovo-style electronic-product drop
> workflows, starting from rigid-plane explicit FEM and growing toward localized
> weight-drop and assembly-level risk analysis.

## 5. Loop Mode

Worker: Codex in this thread.

Verifier: Gemini 3.1 Pro through `agy`, when a review packet is ready. Review
packets must be concise and should include only the relevant source excerpts
and requirement documents.

Review checkpoints:

1. Requirement interpretation after L0.
2. Physics/API review after L1.
3. Case-generator review after L2/L3.
4. Final delivery review.

## 6. Review Log

### Gemini 3.1 Pro Review 1, 2026-07-08

Scope:

- `docs/drop_study/LENOVO_REQUIREMENTS.md`
- `docs/drop_study/PROJECT_PLAN.md`
- `simtalks/solid/drop_study.py`
- `tests/test_drop_study.py`

Verdict: conditional pass with blockers.

Findings acted on in L1:

- Peak acceleration and peak von Mises were originally tied to
  `record_interval`, which could miss the damaging instant. Fixed by updating
  peak metrics every solver step and adding a regression test.
- Coulomb friction was originally a sharp low-speed step. Fixed by adding
  `friction_regularization_mps` and a low-slip regression test.
- Convertible stand/tent/tablet modes were noted as missing from the case
  expansion path. Fixed by adding explicit `product_modes` expansion while
  keeping the default notebook case count unchanged.

Findings deferred with explicit scope:

- GPU-side von Mises/reduction and contact assembly are required for scalable
  performance, but remain beyond host-side L1.
- H1-12 localized hard-block/2.5 kg impact is not solved by L1 and remains L3.
- Material nonlinearity, glass cracking, cover cracking, and battery-mark
  criteria remain proxy-model work, not solved physics in L1.

### Gemini 3.1 Pro Review 2, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `simtalks/solid/drop_study.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`

Verdict: failed before fixes; blockers were actionable and have been partially
closed in the current worktree.

Findings acted on in L2/L3:

- H1-17 orientation expansion was originally metadata-only. Fixed for the demo
  proxy by rotating the proxy mesh so the requested face/corner points
  downward before solving each case.
- H1-12 equivalent weight-drop originally loaded a free body without support
  contact. Fixed by allowing `run_equivalent_weight_drop` to include a
  `RigidPlaneTarget` support contact and by using a steel support target in the
  Agent loop.
- Contact time-step stability needed an explicit regression. Fixed by adding a
  test showing automatic time step reduction as target stiffness increases.

Findings still open:

- H1-12 is still an equivalent half-sine pulse, not explicit ball-block-UUT
  contact.
- Agent suggestions are still simple stress/acceleration/contact proxies, not
  geometry-aware design-rule reasoning over named parts.
- Energy-balance, hourglass/locking, mesh convergence, material nonlinearity,
  and component-specific thresholds are not final-delivery grade yet.

### Gemini 3.1 Pro Follow-up Review, 2026-07-08

Scope:

- Latest L2/L3/L4 proxy Agent implementation after Review 2 fixes.

Verdict: pass for proxy demo / partial L2-L4 completion; no immediate
blockers.

Finding acted on:

- H1-12 equivalent impact with support contact did not include UUT body
  gravity, and `WeightDropEquivalentCase.gravity` used scalar semantics unlike
  `DropCase.gravity`. Fixed by making `WeightDropEquivalentCase.gravity` a
  vector, using its magnitude for impact speed, and adding body gravity to the
  equivalent-impact external force every step.

Findings still open:

- Same final-delivery gaps remain: real H1-12 multi-body contact, named
  regions, component-specific thresholds, energy/stability diagnostics,
  material failure, and GPU-scalable reductions/contact assembly.

### Codex Development Update: H1-12 Contact-v1, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`

Changes:

- Added `WeightDropContactCase` and `lenovo_h112_contact_cases`.
- Added `run_weight_drop_contact`, a minimal explicit model with a rigid
  impactor DOF, rigid hard-block DOF, block-to-UUT patch contact, UUT body
  gravity, and optional support-plane contact.
- Switched the proxy Agent H1-12 default from `equivalent_half_sine_force_v0`
  to `rigid_impactor_block_patch_contact_v1`.
- Preserved the v0 path behind `--h112-model equivalent`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `20 passed in 7.60s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `57 passed in 25.69s`
- `python scripts\drop_agent_loop.py --limit-h117 0 --include-convertible --run-h112 --output out\drop_study\agent_report_full.json`
  -> `case_count = 117`, `risk_count = 0`

### Gemini 3.1 Pro Review 3, H1-12 Contact-v1, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`

Verdict: pass for H1-12 proxy contact-v1 / partial L3-L4 completion; no
blocker.

Finding acted on:

- The final contact-v1 history sample appended zero impactor-block and
  block-patch forces, which could create a plot artifact if contact was still
  active at the final time. Fixed by recomputing final forces and penetrations
  and adding a regression test.

Findings still open:

- Extend the current tracked-energy diagnostic into a stricter energy-balance
  V&V gate with damping/contact work accounting.
- Full Lenovo delivery still needs 3D ball/block/UUT contact, real CAD/mesh
  named regions, material failure, component thresholds, and GPU-side kernels.

### Codex Development Update: H1-12 Energy Diagnostics, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`

Changes:

- Added contact-v1 energy histories:
  - impactor/block/rigid kinetic energy,
  - impactor-block and block-patch spring energy,
  - rigid-body and FEM gravity potential energy,
  - total tracked energy.
- Added Agent `energy_diagnostics` with initial/final total tracked energy,
  final relative change, maximum relative change, and maximum positive growth.
- Added energy-based risk reasons for non-finite energy history and excessive
  positive tracked-energy growth.

Local evidence:

- H1-12 proxy report: initial tracked energy `6.13125 J`, final relative
  change `-0.0842`, maximum positive growth `0.0`.
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `22 passed in 7.69s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `59 passed in 25.59s`

### Gemini 3.1 Pro Review 4, Energy Diagnostics, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`

Verdict: conditional pass for contact-v1 energy diagnostics; no blocker.

Findings acted on:

- Gemini agreed the current tracked-energy terms are self-consistent and
  suitable as an instability proxy, but noted the Agent tests did not prove
  `non_finite_energy_history` or `energy_growth_proxy_exceeds_limit` handling.
  Fixed by adding deterministic negative tests for both risk reasons.
- The equivalent H1-12 fallback now explicitly verifies graceful degradation
  with `energy_diagnostics.available == false`.

Findings still open:

- Strict conservation-grade energy balance still requires damping/friction work
  accounting and stronger V&V cases.

### Codex Development Update: H1-12 Named Regions, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added proxy named regions for `hard_block_front_edge`, `lcd_panel`,
  `battery_pack`, `top_cover`, `bottom_cover`, `hinge`, `io_left`, `io_right`,
  and `structural_frame`.
- Added named-region validation with loud failures for missing, empty, or
  out-of-range regions.
- Added optional JSON named-region input for the current proxy mesh contract.
- Changed H1-12 load-node selection from raw top nodes to the named
  `hard_block_front_edge` / `hard_block_rear_edge` regions.
- Expanded `--run-h112` from one proxy case to the four PPT-derived H1-12
  positions: front edge, rear edge, upside-down front edge, and upside-down
  rear edge.
- Added `region_response` summaries to the Agent report for each named region.

Local evidence:

- H1-12 proxy report uses `load_region = hard_block_front_edge` or
  `hard_block_rear_edge`.
- Full proxy report now contains 4 H1-12 cases:
  `front_edge`, `rear_edge`, `upside_down_front_edge`,
  `upside_down_rear_edge`.
- Region node counts in the proxy report: hard-block footprint `3`, LCD panel
  `9`, battery pack `1`, top cover `9`, bottom cover `9`, hinge `6`, left IO
  `6`, right IO `6`, structural frame `15`.
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `26 passed in 9.88s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `63 passed in 28.70s`

### Gemini 3.1 Pro Review 5, Named Regions, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/PROJECT_PLAN.md`
- `docs/drop_study/AGENT_WORKFLOW.md`

Verdict: pass for current proxy demo / partial L4 completion; no blocker.

Findings acted on:

- Previous Gemini major issue is closed: H1-12 is no longer a single
  hard-coded front-edge case. The Agent now generates four H1-12 cases:
  front edge, rear edge, upside-down front edge, and upside-down rear edge.
- Gemini confirmed named-region validation, JSON override, H1-12 expansion,
  fallback equivalent model, and energy risk tests are sufficient for current
  partial L4 coverage.

Findings still open:

- Real product delivery still needs CAD/mesh ingestion and automatic component
  region extraction, not proxy coordinate-based regions.

### Codex Development Update: External Tet4 Mesh JSON, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added `--mesh-json` input contract with `nodes`, `elements`, optional
  `material`, and optional `regions`.
- H1-17 can now run on an external Tet4 mesh without named regions.
- H1-12 requires named regions from the mesh JSON or `--regions-json`; missing
  regions fail loudly instead of silently falling back to proxy selectors.
- External mesh nodes are rotated through the same orientation path as the
  proxy model, while node ids and region maps remain stable.

Local evidence:

- External mesh-json demo:
  `python scripts\drop_agent_loop.py --mesh-json out\drop_study\proxy_mesh_input.json --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_mesh.json`
  -> `case_count = 5`, `risk_count = 0`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `30 passed in 11.04s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `67 passed in 30.18s`

### Gemini 3.1 Pro Review 6, External Mesh JSON, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/PROJECT_PLAN.md`
- `docs/drop_study/AGENT_WORKFLOW.md`

Verdict: pass for current proxy demo / partial L4 external-input contract; no
blocker.

Findings acted on:

- Gemini flagged repeated mesh JSON parsing in case loops. Fixed by parsing
  once at `run_agent` scope and reusing the parsed mesh arrays for per-case
  clean FEM construction.
- Gemini requested negative mesh parsing tests. Added tests for bad node shape
  and out-of-range element node ids.

Findings still open:

- At that checkpoint, JSON was only a first contract and not the final
  large-mesh transport. A first NPZ binary transport is now implemented in the
  NPZ External Mesh Input update below.

### Codex Development Update: Component Region Risk Rules, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added default component-region proxy thresholds for LCD, battery, covers,
  hinge, IO, and structural frame.
- Added `--region-rules-json` override for region displacement/speed thresholds
  and region-specific suggestions.
- Added `region_risk_diagnostics` to Agent reports.
- Region risks now affect case `status`, `reasons`, `suggestions`, and
  `risk_count`.

Local evidence:

- Default full proxy report: `case_count = 120`, `risk_count = 0`,
  `region_risk_diagnostics.available = true`.
- Tight LCD speed rule test triggers `region_proxy_exceeds_limit`.
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `33 passed in 17.03s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `70 passed in 35.94s`

### Gemini 3.1 Pro Review 7, Component Region Rules, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/PROJECT_PLAN.md`
- `docs/drop_study/AGENT_WORKFLOW.md`

Verdict: pass for proxy demo / partial L4 completion; no blocker or major
issue.

Findings:

- Gemini confirmed component-region rules are closer to Lenovo-style delivery
  than global stress/acceleration thresholds alone.
- The permissive rule schema and wide default thresholds are acceptable for the
  current proxy stage, but production delivery needs stricter schema validation
  and calibrated Lenovo/HWPA allowables.

### Codex Development Update: Region Stress Proxies, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added mapped element von Mises stress summaries to `region_response`:
  `max_von_mises_Pa` and `mean_von_mises_Pa`.
- Added `max_von_mises_Pa` as a supported component-region rule threshold.
- Added `region_stress_proxy_exceeds_limit` risk diagnostics.
- Fixed H1-12 contact-v1 regional metrics to report time-step peak values
  (`temporal_mode = peak_over_steps`) instead of final-frame values.
- Fixed the H1-12 equivalent fallback to use the same temporal named-region
  peak observer when `region_nodes` are provided. This prevents
  `--h112-model equivalent` from silently reverting to final-frame regional
  displacement, speed, and stress proxies.
- Updated regional mean semantics after Gemini review: `mean_displacement_m`,
  `mean_speed_mps`, and `mean_von_mises_Pa` are now spatial means of node or
  mapped-element temporal peak envelopes, not the maximum over time of each
  step's spatial mean.

Local evidence:

- Full proxy report: H1-12 `lcd_panel.max_von_mises_Pa =
  490245.0552 Pa`, `temporal_mode = peak_over_steps`,
  `lcd_panel.mean_von_mises_Pa = 233420.9819 Pa`,
  `region_risk_diagnostics.risk_count = 0`.
- Equivalent fallback report: H1-12 `lcd_panel.max_von_mises_Pa =
  432490.3453 Pa`, `temporal_mode = peak_over_steps`,
  `lcd_panel.mean_von_mises_Pa = 220939.8766 Pa`,
  `energy_diagnostics.available = false`.
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `37 passed in 21.58s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `74 passed in 39.68s`

Gemini follow-up:

- Verdict after equivalent-fallback temporal peak fix: conditional pass.
- No blocker: Gemini confirmed the previous equivalent-fallback inconsistency
  is closed.
- Major semantic issue: regional mean values were originally temporal peaks of
  spatial means. Fixed by storing node/element temporal peak envelopes and
  computing spatial means from those envelopes.
- Second follow-up verdict after the mean-semantics fix: clean pass for this
  specific fix. Gemini self-ran the full local test suite:
  `74 passed in 40.23s`.
- Major performance issue remains open for delivery: full-domain stress and
  von Mises are still computed on the host every explicit time step.
- At that checkpoint, H1-17 did not yet have temporal named-region
  observation, and equivalent fallback still degraded without tracked energy
  diagnostics. The H1-17 observation gap is closed by the H1-17 Temporal Region
  Diagnostics update below.

### Gemini 3.1 Pro Review 8, Temporal Region Peaks, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/PROJECT_PLAN.md`
- `docs/drop_study/AGENT_WORKFLOW.md`

Verdict:

- Round 1: conditional pass; no blocker for equivalent fallback, but Gemini
  found the regional mean metric semantics were not conservative enough.
- Round 2: clean pass for this specific fix after `_RegionPeakObserver` was
  updated to store node/element temporal peak envelopes.

Remaining final-delivery gaps:

- GPU-side contact, stress recovery, and reductions.
- H1-17 temporal named-region observer integration, later closed by the
  H1-17 Temporal Region Diagnostics update below.
- Full 3D steel weight / hard block / UUT contact geometry.
- Material nonlinearity, damage, glass/cover cracking, and calibrated Lenovo
  component allowables.
- Production CAD/mesh ingestion and automatic region mapping.

### Codex Development Update: H1-17 Temporal Region Diagnostics, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added optional `region_nodes` support to `run_fem_drop_study`.
- H1-17 cases now use `_RegionPeakObserver` when the Agent has a named-region
  map, producing the same `region_response_peak` schema as H1-12.
- Proxy named regions are now generated from canonical proxy node IDs before
  orientation rotation. This keeps component membership stable when the body is
  rotated into side or corner drop orientations.
- Added direct solver coverage for H1-17 temporal region peaks.
- Added Agent coverage proving H1-17 JSON reports include
  `region_response.lcd_panel.temporal_mode = peak_over_steps`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `38 passed in 34.95s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `75 passed in 53.58s`
- Full proxy report: `case_count = 120`, `risk_count = 112`,
  `region_rules_scope = default_uncalibrated_proxy_limits`,
  `warnings[0].code = uncalibrated_proxy_region_rules`,
  `H1-17 lcd_panel.temporal_mode = peak_over_steps`,
  `H1-12 risk_count = 0`.
- The new full-report risks are all component-region proxy risks triggered by
  H1-17 cases after regional diagnostics became active; the largest groups are
  battery, IO, hinge, LCD, cover, and frame displacement proxy limits. These
  thresholds remain uncalibrated proxy rules, not Lenovo/HWPA acceptance
  allowables.
- Gemini follow-up verdict: clean pass for the H1-17 region-diagnostics
  change. Gemini confirmed canonical node-ID region membership is the right
  convention for orientation rotations. Its only actionable UX recommendation
  was to label default region rules as uncalibrated proxy boundaries; the
  report now emits `uncalibrated_proxy_region_rules`.

### Codex Development Update: NPZ External Mesh Input, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added `--mesh-npz` as a binary Tet4 mesh input path.
- NPZ required arrays:
  - `nodes`: `(n, 3)` SI coordinates,
  - `elements`: `(m, 4)` Tet4 node ids.
- NPZ optional material scalar arrays:
  - `material_E`,
  - `material_nu`,
  - `material_rho`,
  - `material_global_damping`.
- Known material fields are validated at input time:
  - `E > 0`,
  - `-1 < nu < 0.5`,
  - `rho > 0`,
  - `global_damping >= 0`.
- NPZ optional region arrays:
  - `region_names`,
  - `region_offsets`,
  - `region_node_ids`.
- NPZ regions remain NumPy arrays after parsing to avoid large Python list
  conversions before validation and solver setup.
- JSON and NPZ mesh inputs are mutually exclusive.
- H1-17 can run on NPZ without regions, while H1-12 still requires named
  regions from NPZ, JSON, or `--regions-json`.
- Mesh data are parsed once at Agent scope and reused per case.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `43 passed in 37.79s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `80 passed in 56.34s`
- Full proxy report: `case_count = 120`, `risk_count = 112`,
  `warnings[0].code = uncalibrated_proxy_region_rules`.
- NPZ input demo:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_input.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_mesh_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `model_scope = external Tet4 mesh NPZ: out\drop_study\proxy_mesh_input.npz`,
  H1-17 and H1-12 `lcd_panel.temporal_mode = peak_over_steps`.
- Gemini review verdict: conditional pass in round 1, then clean pass after
  follow-up fixes. Findings acted on: material physical guards and removal of
  redundant region-node list conversions. Remaining NPZ/productization gap:
  multi-material part assignment is not implemented; HDF5 or binary VTU may be
  better than NPZ for non-Python production preprocessors.

### Codex Development Update: Multi-Material Metadata Intake, 2026-07-08

Scope:

- `scripts/drop_agent_loop.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- JSON mesh input now supports `materials` plus `element_material_ids` or
  `element_material_names`.
- NPZ mesh input now supports:
  - `material_names`,
  - per-material `material_E`,
  - per-material `material_nu`,
  - per-material `material_rho`,
  - optional per-material `material_global_damping`,
  - `element_material_ids`.
- At this checkpoint, `FemSolid` was still homogeneous, so element material
  assignments were first reduced to a Tet4-volume-fraction weighted effective
  material. This gap is closed by the `FemSolid` Elementwise Material update
  below.
- Reports include `material_scope`. At this checkpoint, multi-material input
  reported:
  - `mode = homogenized_from_element_materials_v0`,
  - material names,
  - volume fractions,
  - Voigt/Reuss stiffness bounds,
  - material stiffness contrast,
  - effective `E`, `nu`, `rho`, and damping,
  - a note that true element-wise material is not yet solved.
- Reports emit `homogenized_multi_material_solver` when multi-material input
  is degraded to one homogeneous material.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `26 passed in 38.29s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `46 passed in 40.64s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `83 passed in 58.77s`
- Multi-material NPZ demo:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `material_scope.mode = homogenized_from_element_materials_v0`,
  `material_scope.material_names = plastic_cover,metal_frame`,
  `material_scope.material_volume_fractions = 0.5,0.5`,
  `material_scope.E = 4.5e9`,
  `material_scope.E_voigt_bound = 4.5e9`,
  `material_scope.E_reuss_bound = 1.7777777778e9`,
  `material_scope.stiffness_contrast = 8.0`,
  `warnings` include `homogenized_multi_material_solver`.

Remaining gap:

- True element-wise material in `FemSolid` is not implemented yet. That still
  requires per-element `lambda`, `mu`, density/mass assembly, element CFL, stress
  recovery, and V&V updates. This gap is closed by the `FemSolid` Elementwise
  Material update below.
- Gemini review verdict: conditional pass in round 1, then clean pass after
  adding Voigt/Reuss bounds, stiffness contrast, and
  `homogenized_multi_material_solver` warning. Gemini confirmed there is no
  blocker for using this as a preprocessor metadata scaffold, but not as real
  multi-material drop physics.

### Codex Development Update: FemSolid Elementwise Material, 2026-07-08

Scope:

- `simtalks/solid/fem_explicit.py`
- `scripts/drop_agent_loop.py`
- `tests/test_fem_explicit.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- `FemSolid` now accepts scalar or `(n_elem,)` arrays for `E`, `nu`, and
  `rho`.
- Warp kernels now read per-element `lambda` and `mu` arrays for:
  - internal force,
  - strain energy,
  - stress recovery.
- Lumped nodal mass assembly now uses `rho_e * V_e / 4`.
- Stable time-step calculation now uses per-element `E_e`, `nu_e`, and `rho_e`
  and takes the global minimum CFL bound.
- Agent multi-material JSON/NPZ inputs now pass elementwise material arrays to
  `FemSolid` instead of homogenizing them.
- Reports now use `material_scope.mode = elementwise_isotropic_v1` for true
  elementwise linear isotropic material input while keeping Voigt/Reuss bounds
  and stiffness contrast as diagnostics.

Local evidence:

- `python -m pytest -q tests/test_fem_explicit.py`
  -> `7 passed in 4.56s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `46 passed in 41.60s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `86 passed in 59.28s`
- Multi-material NPZ demo:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `material_scope.mode = elementwise_isotropic_v1`,
  `material_scope.E = 4.5e9`,
  `material_scope.E_voigt_bound = 4.5e9`,
  `material_scope.E_reuss_bound = 1.7777777778e9`,
  `material_scope.stiffness_contrast = 8.0`,
  `warnings = uncalibrated_proxy_region_rules`.

Remaining gap:

- Material physics are still small-strain linear elastic. Plasticity, damage,
  brittle glass cracking, adhesive delamination, bonded interfaces, and
  material-specific calibrated allowables remain open.
- Gemini review verdict: clean pass. Gemini confirmed this closes the prior
  multi-material homogenization limitation for linear elastic materials. Minor
  open issues: host-side per-element eigenvalue CFL setup will not scale to
  production meshes, and damping remains a global scalar rather than
  material-local.

### Codex Development Update: Material Allowable Diagnostics, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`

Changes:

- Added an element-group temporal peak observer to the drop solvers.
- H1-17, H1-12 contact paths, and the H1-12 equivalent fallback can now record
  per-material response envelopes when the Agent supplies element groups.
- Material response includes:
  - `max_von_mises_Pa`,
  - `mean_von_mises_Pa`,
  - `max_principal_tensile_stress_Pa`,
  - `mean_principal_tensile_stress_Pa`,
  - `temporal_mode = peak_over_steps`.
- JSON and NPZ material inputs now accept optional material allowables:
  - `allowable_von_mises_Pa`,
  - `allowable_principal_tensile_stress_Pa`.
- Agent reports now include `material_response` and
  `material_risk_diagnostics`. Allowable violations affect case `status`,
  `reasons`, `suggestions`, and top-level `risk_count` through
  `material_allowable_proxy_exceeds_limit`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `51 passed in 43.45s`
- `python -m pytest -q tests/test_fem_explicit.py`
  -> `7 passed in 4.58s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `91 passed in 62.88s`
- Multi-material NPZ demo:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `material_response groups = plastic_cover,metal_frame`,
  `material_response.plastic_cover.temporal_mode = peak_over_steps`.
- Material allowable NPZ demo:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial_allowables.npz --limit-h117 1 --duration 0.002 --stress-limit 1e20 --acceleration-limit 1e20 --output out\drop_study\agent_report_material_allowable_npz.json`
  -> `case_count = 1`, `risk_count = 1`,
  `reason = material_allowable_proxy_exceeds_limit`,
  `first material risk = plastic_cover / max_von_mises_Pa`.

Remaining gap:

- This is still a linear-elastic allowable screening layer. It does not solve
  plastic strain accumulation, crack initiation/propagation, glass failure,
  battery indentation, adhesive delamination, or calibrated Lenovo/HWPA
  pass/fail physics.

Gemini follow-up:

- Round 1 verdict: conditional pass.
- Blocker found: H1-12 contact-v1 pair damping was active even when the 1D
  impactor-block or block-patch pair had zero penetration. Fixed by gating
  damping on positive penetration/compression and adding a regression test that
  pre-contact pair forces are zero.
- Major reporting issue found: Agent target contact stiffness/damping were
  softened relative to the physics presets without a report warning. Fixed by
  adding `softened_target_contact_stiffness` warning metadata with per-surface
  preset and Agent values.
- Semantic issue found: the old default global stress threshold could shadow
  component and material rules. Fixed by making the global stress proxy
  effectively disabled by default; users can still enable it with
  `--stress-limit`.

### Codex Development Update: H1-12 Spatial Footprint Contact-v2, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`

Changes:

- Added rectangular hard-block footprint node selection for H1-12.
- Added `spatial_footprint=True` mode to `run_weight_drop_contact`.
- Contact-v2 keeps the same one-dimensional impactor and hard-block
  translational DOFs, but distributes block-to-UUT force from each contact
  node's local compression instead of one average patch displacement.
- Added H1-12 histories:
  - `block_patch_contact_model`,
  - `block_patch_contact_node_ids`,
  - `block_patch_contact_weights`,
  - `block_patch_contact_weighting`,
  - `block_patch_active_nodes`,
  - `block_patch_max_compression`.
- Limited footprint normal selection to the seed contact surface with a
  capped tolerance so thin UUT meshes do not directly select opposite-cover
  nodes.
- Replaced mass-proportional contact stiffness weighting with uniform contact
  node weighting to avoid density-driven bias in multi-material meshes. This is
  still a proxy for tributary area, not a final contact integration scheme.
- Switched the Agent default `--h112-model` from `contact-v1` to
  `contact-v2`.
- Preserved `contact-v1` as the uniform-patch fallback and `equivalent` as the
  half-sine fallback.
- H1-12 report metadata now includes `contact_node_count` and
  `block_patch_contact_model`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `57 passed in 55.51s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `97 passed in 73.62s`
- Proxy Agent report:
  `python scripts\drop_agent_loop.py --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_spatial_footprint_contact_v2`,
  `block_patch_contact_model = spatial_footprint_v2`,
  `contact_node_count = 3`,
  `warnings = uncalibrated_proxy_region_rules, softened_target_contact_stiffness, h112_rigid_block_no_rotation`.
- Multi-material NPZ report:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_spatial_footprint_contact_v2`,
  `material_response groups = plastic_cover,metal_frame`.

Remaining gap:

- Contact-v2 is still not full H1-12 physical contact. It does not model the
  steel ball geometry, hard-block rotation, block edge/corner contact,
  self-contact, bonded assembly interfaces, or robust 3D body-body contact.
  It is a better spatial load-transfer proxy, not a final certification-grade
  contact solver.
- Uniform node weighting removes the previous density bias but is still not a
  true contact-area integration rule. Production needs surface elements or
  recovered tributary areas.

### Codex Development Update: H1-12 Hard-Block Tilt Contact-v3, 2026-07-08

Scope:

- `simtalks/solid/drop_study.py`
- `scripts/drop_agent_loop.py`
- `tests/test_drop_study.py`
- `tests/test_drop_agent_loop.py`
- `docs/drop_study/AGENT_WORKFLOW.md`
- `docs/drop_study/PROJECT_PLAN.md`

Changes:

- Added `block_rotation=True` mode to `run_weight_drop_contact`.
- Contact-v3 keeps the 1D dropped impactor, but upgrades the hard block from
  pure translation to one translational DOF plus two small-angle tilt DOFs
  about the rectangular footprint axes.
- Local block-plane displacement now includes tilt terms:
  `q_block + theta_axis1 * v - theta_axis2 * u`.
- Contact torque from the footprint nodal forces drives the block tilt
  equations with rectangular-block rotational inertia.
- Added contact-node CFL limiting:
  `dt <= safety * min_i sqrt(m_i / (K_patch * w_i))`, so non-uniform nodal
  masses in a footprint cannot bypass the stability bound.
- Added H1-12 histories:
  - `block_rotation_axis1_rad`,
  - `block_rotation_axis2_rad`,
  - `block_angular_velocity_axis1_radps`,
  - `block_angular_velocity_axis2_radps`,
  - `block_patch_torque_axis1_Nm`,
  - `block_patch_torque_axis2_Nm`,
  - `block_rotational_kinetic_energy`,
  - `block_rotational_inertia_axis1_kgm2`,
  - `block_rotational_inertia_axis2_kgm2`,
  - `block_rotation_enabled`.
- Switched the Agent default `--h112-model` from `contact-v2` to
  `contact-v3`.
- Preserved `contact-v2`, `contact-v1`, and `equivalent` as explicit
  fallbacks.
- Reports now emit `h112_contact_v3_limited_rigid_body`, making clear that
  contact-v3 is still a proxy without steel-ball geometry, yaw/slip, large
  block rotation, or full 3D body-body contact.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `61 passed in 69.51s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `101 passed in 87.94s`
- Proxy Agent report:
  `python scripts\drop_agent_loop.py --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_spatial_rotation_contact_v3`,
  `block_patch_contact_model = spatial_footprint_rotation_v3`,
  `block_rotation_enabled = true`,
  `dt = 2.10504152233376e-06`,
  `steps = 476`,
  `warnings = uncalibrated_proxy_region_rules, softened_target_contact_stiffness, h112_contact_v3_limited_rigid_body`.
- Multi-material NPZ report:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_spatial_rotation_contact_v3`,
  `material_response groups = plastic_cover,metal_frame`.

Remaining gap:

- Contact-v3 is still small-angle rigid-block tilt over nodal footprint
  springs. It does not model steel-ball geometry, yaw/slip, large block
  rotation, real surface contact integration, self-contact, bonded assembly
  interfaces, or robust 3D body-body contact.

### Codex Development Update: H1-12 Surface-Area Contact-v4, 2026-07-08

Scope:

- Upgraded the H1-12 hard-block contact path from uniform contact-node weights
  to clipped boundary-surface tributary-area weights.
- Added Tet4 boundary-face extraction and footprint rectangle clipping in the
  local hard-block contact plane.
- Preserved the contact patch as selected contact nodes. Boundary triangles
  contribute clipped surface area to adjacent contact nodes, then weights are
  normalized for nodal force distribution.
- Added `surface_area_weights=True` to `run_weight_drop_contact`.
- Added contact-v4 model metadata:
  - `block_patch_contact_model = surface_area_rotation_v4`,
  - `block_patch_contact_weighting = surface_tributary_area_v4`,
  - `block_patch_contact_areas_m2`,
  - `block_patch_contact_area_total_m2`.
- Added explicit fallback:
  `block_patch_contact_weighting = uniform_node_area_fallback_v4` when a
  positive boundary-surface area cannot be recovered for every contact node.
- Switched the Agent default `--h112-model` from `contact-v3` to `contact-v4`.
- Preserved `contact-v3`, `contact-v2`, `contact-v1`, and `equivalent` as
  explicit fallbacks.
- Reports now emit `h112_contact_v4_limited_surface_proxy`, making clear that
  contact-v4 is still a proxy without steel-ball geometry, yaw/slip, large
  block rotation, or full 3D body-body contact. Reports also emit
  `h112_contact_area_weight_fallback` if any v4 H1-12 case falls back to
  uniform contact-node weights.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `70 passed in 30.18s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `110 passed in 48.20s`
- Proxy Agent report:
  `python scripts\drop_agent_loop.py --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_surface_area_rotation_contact_v4`,
  `block_patch_contact_model = surface_area_rotation_v4`,
  `block_patch_contact_weighting = surface_tributary_area_v4`,
  `block_patch_contact_area_total_m2 = 0.0025`,
  `dt = 2.1050415223337609e-06`,
  `steps = 476`,
  `warnings = uncalibrated_proxy_region_rules, softened_target_contact_stiffness, h112_contact_v4_limited_surface_proxy`.
- NPZ Agent report:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_input.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_mesh_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `H1-12 model = rigid_impactor_block_surface_area_rotation_contact_v4`,
  `block_patch_contact_weighting = surface_tributary_area_v4`.
- Multi-material NPZ report:
  `python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json`
  -> `case_count = 5`, `risk_count = 0`,
  `material_scope.mode = elementwise_isotropic_v1`,
  `H1-12 model = rigid_impactor_block_surface_area_rotation_contact_v4`,
  `block_patch_contact_weighting = surface_tributary_area_v4`.

Remaining gap:

- Contact-v4 improves load distribution over contact-v3, but it is still not a
  full H1-12 ball/block/UUT contact solver. It does not model the steel ball
  geometry, real block yaw/slip, large rotations, local indentation/contact
  pressure, material damage, or assembly interfaces. It is suitable as the next
  Agent-native DropStudy proxy, not as final validated Lenovo acceptance
  evidence.

### Codex Development Update: Lenovo Case Manifest-v1, 2026-07-08

Scope:

- Added `build_lenovo_case_manifest` to generate a machine-readable
  `lenovo_drop_case_manifest_v1` from the same H1-17 and H1-12 standard
  expansion functions used by the solver loop.
- Embedded `case_manifest` into every Agent report and added
  `--case-manifest-output` for standalone manifest export.
- Manifest records stable `case_id`, standard, run path, solver model,
  orientation/location, drop height, surface, expected outputs, H1-12 required
  regions, and H1-12 acceptance labels.
- Added manifest summaries:
  - `case_count`,
  - `counts_by_standard`,
  - `counts_by_run_path`,
  - `h112_model`,
  - simulation control metadata.
- Reused `h112_solver_model_name` for both execution report metadata and
  manifest metadata, reducing string drift between planned and executed cases.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `36 passed in 27.92s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `70 passed in 30.18s`
- Manifest export smoke:
  `python scripts\drop_agent_loop.py --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report.json --case-manifest-output out\drop_study\case_manifest.json`
  -> `report.case_count = 5`,
  `report.case_manifest.case_count = 5`,
  `standalone manifest.case_count = 5`,
  `manifest.h112_model = contact-v4`,
  `counts_by_standard = H1-17 Bare System Drop Test: 1, H1-12 Weight Drop Test: 4`,
  `first H1-12 solver_model = rigid_impactor_block_surface_area_rotation_contact_v4`.
- Full manifest coverage is tested without running all 120 proxy simulations:
  `case_count = 120`,
  `H1-17 Bare System Drop Test = 84`,
  `H1-17 TCO Corner Drop = 32`,
  `H1-12 Weight Drop Test = 4`,
  `run_fem_drop_study = 116`,
  `run_weight_drop_contact = 4`.

Remaining gap:

- Manifest-v1 proves planned case coverage and report/manifest consistency, but
  it is still tied to the current proxy solver. It is not a validation matrix
  against real Lenovo acceptance data, mesh convergence, calibrated material
  allowables, or experimental correlation.

### Codex Development Update: Delivery Readiness Audit-v1, 2026-07-08

Scope:

- Added `build_delivery_readiness_audit` and embedded
  `delivery_readiness` in every Agent report.
- Added `--delivery-audit-output` for standalone JSON export:
  `lenovo_drop_delivery_readiness_v1`.
- The audit separates two claims:
  - `proxy_workflow_ready`: whether manifest, executed results, standard
    coverage, named regions, and numerical diagnostics form a coherent proxy
    workflow.
  - `final_delivery_ready`: whether the work is sufficient for final Lenovo
    acceptance delivery.
- The audit intentionally returns `not_ready_for_final_delivery` while current
  blocking gaps remain:
  - real Lenovo CAD/mesh,
  - calibrated Lenovo/HWPA acceptance criteria,
  - material allowables, nonlinear response, and failure evidence,
  - validated full H1-12 3D ball/block/UUT contact physics,
  - experimental correlation.
- Added tests requiring both positive evidence and conservative negative
  evidence: standard coverage and result/manifest alignment must pass, while
  final-delivery blockers must remain explicit.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `36 passed in 27.92s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `70 passed in 30.18s`
- Audit export smoke:
  `python scripts\drop_agent_loop.py --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report.json --case-manifest-output out\drop_study\case_manifest.json --delivery-audit-output out\drop_study\delivery_readiness_audit.json`
  -> `schema_version = lenovo_drop_delivery_readiness_v1`,
  `verdict = not_ready_for_final_delivery`,
  `proxy_workflow_ready = true`,
  `final_delivery_ready = false`,
  `blocking_gap_count = 5`,
  `blocking_gaps = real_lenovo_geometry, calibrated_acceptance_criteria, material_allowables_and_failure, h112_full_body_contact_physics, experimental_correlation`.

Remaining gap:

- Audit-v1 is a review and governance artifact. It makes the current readiness
  state explicit, but it does not close the physics, geometry, calibration, or
  validation gaps by itself.

### Codex Development Update: Geometry Provenance Contract-v1, 2026-07-08

Scope:

- Added external mesh geometry provenance metadata for JSON and NPZ inputs.
- JSON accepts top-level `provenance` or `geometry_provenance`:
  - `geometry_source`,
  - `certified_lenovo_geometry`,
  - `certification_id`,
  - `product_id`,
  - `mesh_source`,
  - `component_region_source`,
  - `revision`.
- NPZ accepts scalar metadata fields:
  - `geometry_source`,
  - `geometry_certified_lenovo`,
  - `geometry_certification_id`,
  - `geometry_product_id`,
  - `geometry_mesh_source`,
  - `geometry_component_region_source`,
  - `geometry_revision`.
- Certified geometry requires `certification_id`; NPZ certification flags must
  be `0` or `1`.
- Added `geometry_scope` to Agent reports.
- Updated delivery readiness audit so `real_lenovo_geometry` only passes when
  the mesh input explicitly provides certified Lenovo geometry provenance. A
  generic external mesh remains insufficient for final delivery.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `36 passed in 27.92s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `70 passed in 30.18s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `110 passed in 48.20s`
- Default proxy audit:
  `out\drop_study\delivery_readiness_audit.json`
  -> `verdict = not_ready_for_final_delivery`,
  `real_geometry_status = missing`,
  `blocking_gap_count = 5`.
- Certified-geometry smoke audit:
  `python scripts\drop_agent_loop.py --mesh-json out\drop_study\proxy_certified_geometry_mesh.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report_certified_geometry.json --delivery-audit-output out\drop_study\delivery_readiness_audit_certified_geometry.json`
  -> `geometry_scope.certified_lenovo_geometry = true`,
  `real_lenovo_geometry.status = pass`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 4`.

Remaining gap:

- The contract provides a way to carry geometry certification evidence, but the
  smoke mesh is still a proxy example. Real delivery requires actual Lenovo CAD
  provenance, mesh quality evidence, component mapping, and release ownership.

### Codex Development Update: Acceptance Criteria Provenance-v1, 2026-07-08

Scope:

- Added an acceptance-criteria provenance contract to `--region-rules-json`.
- Region rules remain backward compatible:
  - existing direct region-rule JSON still works,
  - `{ "regions": { ... } }` works,
  - metadata keys are ignored by the region-threshold merge path.
- `acceptance_provenance` or `criteria_provenance` can declare:
  - `criteria_source`,
  - `certified_lenovo_acceptance`,
  - `certification_id`,
  - `standard_reference`,
  - `owner`,
  - `revision`,
  - `approval_date`,
  - `calibration_dataset_id`.
- Certified Lenovo acceptance criteria require a non-empty `certification_id`.
- Added `acceptance_scope` to Agent reports.
- Updated warnings:
  - no rules: `uncalibrated_proxy_region_rules`,
  - custom but uncertified rules: `uncalibrated_custom_region_rules`,
  - certified rules: no uncalibrated region-rule warning.
- Updated delivery readiness audit so `calibrated_acceptance_criteria` is:
  - `missing` for default proxy thresholds,
  - `partial` for custom but uncertified region rules,
  - `pass` only for certified Lenovo acceptance provenance.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `38 passed in 29.79s`
- `python -m pytest -q tests/test_drop_agent_loop.py tests/test_drop_study.py`
  -> `72 passed in 32.37s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `112 passed in 52.88s`
- Default proxy audit:
  `out\drop_study\delivery_readiness_audit.json`
  -> `calibrated_acceptance_criteria.status = missing`,
  `blocking_gap_count = 5`.
- Certified-geometry-only smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = missing`,
  `blocking_gap_count = 4`.
- Certified-geometry plus certified-acceptance smoke audit:
  `python scripts\drop_agent_loop.py --mesh-json out\drop_study\proxy_certified_geometry_mesh.json --region-rules-json out\drop_study\certified_region_rules.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report_certified_geometry_acceptance.json --delivery-audit-output out\drop_study\delivery_readiness_audit_certified_geometry_acceptance.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 3`.

Remaining gap:

- This contract closes the reporting/provenance gap for calibrated acceptance
  criteria, but it does not invent real Lenovo/HWPA thresholds. Final delivery
  still requires actual approved acceptance matrices, material failure evidence,
  a full H1-12 contact model, and experimental correlation.
- Gemini review for this node was completed in the broader provenance review:
  `dev\review\35_lenovo_dropstudy_material_failure_provenance_gemini.md`.
  Verdict: no blockers or major findings.

### Codex Development Update: Material Failure Provenance-v1, 2026-07-08

Scope:

- Added material-failure provenance metadata for external mesh JSON and NPZ
  inputs.
- JSON accepts top-level `material_failure_provenance`,
  `failure_provenance`, or `material_provenance`.
- NPZ accepts scalar metadata fields:
  - `material_failure_certified_lenovo`,
  - `material_failure_certification_id`,
  - `material_failure_source`,
  - `material_failure_model`,
  - `material_failure_calibration_dataset_id`,
  - `material_failure_standard_reference`,
  - `material_failure_owner`,
  - `material_failure_revision`,
  - `material_failure_approval_date`.
- Certified material failure evidence requires:
  - `certification_id`,
  - `failure_model`,
  - `calibration_dataset_id`.
- Added `material_scope.failure_scope` to Agent reports.
- Added `uncalibrated_material_failure_rules` warning when material allowables
  are provided without certified material-failure provenance.
- Updated delivery readiness audit so `material_allowables_and_failure` is:
  - `missing` when no material allowables/failure rules are available,
  - `partial` when material rules are present but uncertified,
  - `pass` only when material rules and certified material-failure provenance
    are both present.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `40 passed in 32.93s`
- `python -m pytest -q tests/test_drop_agent_loop.py tests/test_drop_study.py`
  -> `74 passed in 35.30s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `114 passed in 55.16s`
- Material allowable risk smoke:
  `out\drop_study\agent_report_material_allowable_npz.json`
  -> `risk_count = 1`,
  `warning = uncalibrated_material_failure_rules`,
  `material_allowables_and_failure.status = partial`.
- Certified geometry plus certified acceptance audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = missing`,
  `blocking_gap_count = 3`.
- Certified geometry, certified acceptance, and certified material smoke audit:
  `python scripts\drop_agent_loop.py --mesh-json out\drop_study\proxy_certified_geometry_material_mesh.json --region-rules-json out\drop_study\certified_region_rules.json --limit-h117 1 --run-h112 --duration 0.001 --record-interval 7 --output out\drop_study\agent_report_certified_geometry_acceptance_material.json --delivery-audit-output out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = pass`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 2`,
  `remaining blocking gaps = h112_full_body_contact_physics, experimental_correlation`.

Remaining gap:

- This closes the material/failure evidence contract at the Agent/report/audit
  level. It does not implement nonlinear damage evolution or bonded-interface
  failure in `FemSolid`; the current pass condition assumes the supplied
  material allowables/failure model have been externally certified for the
  target Lenovo delivery workflow.
- Gemini review:
  `dev\review\35_lenovo_dropstudy_material_failure_provenance_gemini.md`
  -> no blockers or major findings. Minor suggestion only: optionally accept
  string boolean certification flags in future manual JSON workflows. Codex
  kept strict bool or `0`/`1` parsing for certification evidence.

### Codex Development Update: H1-12 Spherical Impactor Contact-v5, 2026-07-08

Scope:

- Added `impactor_radius_m` to `WeightDropContactCase` and to the machine
  readable H1-12 standard spec.
- Added `spherical_impactor=True` mode to `run_weight_drop_contact`.
- Contact-v5 records explicit sphere/block contact geometry:
  - `impactor_contact_model = spherical_impactor_point_contact_v5`,
  - `sphere_block_contact_enabled`,
  - `impactor_radius_m`,
  - `sphere_block_force`,
  - `sphere_block_penetration`,
  - `sphere_center_position`,
  - `sphere_block_contact_point`,
  - `block_top_contact_point`.
- Contact-v5 keeps the existing surface-tributary hard-block/UUT footprint
  contact, but marks it as a reduced contact model:
  - `block_patch_contact_model = sphere_block_surface_area_rotation_v5`,
  - `block_patch_contact_weighting = surface_tributary_area_v5` or
    `uniform_node_area_fallback_v5`.
- Made `contact-v5` the default `--h112-model`.
- Delivery readiness now grades `h112_full_body_contact_physics` as `partial`
  for contact-v5, but keeps it as a delivery blocker because the block/UUT side
  is still a reduced model and not experimentally validated full body-body
  contact.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py`
  -> `35 passed in 3.02s`
- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `40 passed in 32.97s`
- `python -m pytest -q tests/test_drop_agent_loop.py tests/test_drop_study.py`
  -> `75 passed in 34.04s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `115 passed in 51.45s`
- Default Agent smoke:
  `out\drop_study\agent_report.json`
  -> `case_manifest.h112_model = contact-v5`,
  `H1-12 solver = rigid_sphere_block_surface_area_rotation_contact_v5`,
  `impactor_contact_model = spherical_impactor_point_contact_v5`,
  `block_patch_contact_model = sphere_block_surface_area_rotation_v5`,
  `h112_full_body_contact_physics.status = partial`.
- Certified geometry, certified acceptance, and certified material smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = pass`,
  `h112_full_body_contact_physics.status = partial`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 2`,
  `remaining blocking gaps = h112_full_body_contact_physics, experimental_correlation`.

Remaining gap:

- Contact-v5 introduces explicit spherical impactor geometry and separates
  sphere/block from block/UUT histories, but it is still not validated full
  3D steel ball/block/UUT contact. Remaining physics work includes yaw/slip,
  large block rotation, deformable or finite-size hard-block surface geometry,
  robust body-body contact integration, contact pressure/area verification, and
  experimental correlation.

### Codex Development Update: Experimental Correlation Evidence-v1, 2026-07-08

Implemented an external experimental-correlation evidence contract for the
Lenovo DropStudy Agent.

What changed:

- Added `--correlation-json` to `scripts/drop_agent_loop.py`.
- Added `correlation_scope_from_json` with schema
  `lenovo_drop_correlation_v1`.
- Certified correlation evidence requires:
  - `provenance.certified_lenovo_correlation = true`,
  - non-empty `certification_id`,
  - non-empty `dataset_id`,
  - non-empty `correlation_source`.
- Correlation coverage may be provided through `standards` or
  `standard_coverage`. Each entry is normalized to the executed standard names,
  including H1-17 and H1-12 aliases.
- Delivery readiness now grades `experimental_correlation` as:
  - `missing` when no JSON is supplied,
  - `partial` when evidence is supplied but uncertified or missing executed
    standard coverage,
  - `pass` only when evidence is certified and covers every standard in the
    current case manifest.
- Agent reports now include `correlation_scope`.
- Reports emit `uncertified_experimental_correlation` only when a supplied
  correlation JSON is insufficient.
- Added `out\drop_study\certified_correlation.json` as a contract smoke
  fixture. It is intentionally labeled as non-real Lenovo test data.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `45 passed in 39.30s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `80 passed in 40.10s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `120 passed in 60.36s`
- Default Agent smoke:
  `out\drop_study\delivery_readiness_audit.json`
  -> `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 5`,
  `remaining blocking gaps = real_lenovo_geometry, calibrated_acceptance_criteria, material_allowables_and_failure, h112_full_body_contact_physics, experimental_correlation`.
- Certified geometry, certified acceptance, certified material, and certified
  correlation contract smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = pass`,
  `experimental_correlation.status = pass`,
  `h112_full_body_contact_physics.status = partial`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 1`,
  `remaining blocking gaps = h112_full_body_contact_physics`.

Interpretation:

- This closes the audit wiring for experimental correlation evidence, but it
  does not create real Lenovo/HWPA test data.
- The workflow still cannot be claimed as final delivery because H1-12 remains
  a reduced contact model and a delivery blocker.

### Codex Development Update: H1-12 Six-DOF Hard-Block Contact-v6, 2026-07-08

Implemented the next H1-12 contact-physics increment.

What changed:

- Added `block_six_dof=True` mode to `run_weight_drop_contact`.
- Added a v6 hard-block contact path with:
  - 3D hard-block translation,
  - 3D small-angle rotation vector,
  - three principal rigid-block inertias,
  - finite bottom-face normal penalty contact over selected contact nodes,
  - tangential penalty forces over active contact nodes,
  - contact force vector and torque vector histories,
  - block center of mass, bottom-center, top-contact, and sphere-contact
    point histories.
- Added default Agent `--h112-model contact-v6`.
- Preserved `contact-v5`, `contact-v4`, `contact-v3`, `contact-v2`,
  `contact-v1`, and `equivalent` as explicit fallbacks.
- Added v6 model metadata:
  - `model = rigid_sphere_block_six_dof_finite_face_contact_v6`,
  - `impactor_contact_model = spherical_impactor_top_face_contact_v6`,
  - `block_patch_contact_model = six_dof_sphere_block_surface_area_contact_v6`,
  - `block_patch_contact_weighting = surface_tributary_area_v6` or
    `uniform_node_area_fallback_v6`,
  - `block_six_dof_enabled = true`,
  - `block_tangential_penalty_enabled = true`,
  - `block_rotational_inertia_axis3_kgm2`.
- Delivery readiness now records v6 evidence fields:
  - `six_dof_block_contact_present`,
  - `finite_block_face_contact_present`,
  - `block_tangential_penalty_present`.
- Delivery readiness still grades `h112_full_body_contact_physics` as
  `partial` and keeps it as a delivery blocker because v6 is a selected-node
  penalty contact, not a validated general 3D body-body contact solver.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py`
  -> `37 passed in 3.19s`
- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `46 passed in 35.38s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `83 passed in 44.82s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `123 passed in 64.20s`
- Default Agent smoke:
  `out\drop_study\agent_report.json`
  -> `case_manifest.h112_model = contact-v6`,
  `H1-12 solver = rigid_sphere_block_six_dof_finite_face_contact_v6`,
  `impactor_contact_model = spherical_impactor_top_face_contact_v6`,
  `block_patch_contact_model = six_dof_sphere_block_surface_area_contact_v6`,
  `block_six_dof_enabled = true`,
  `block_tangential_penalty_enabled = true`,
  `h112_full_body_contact_physics.status = partial`.
- Certified geometry, certified acceptance, certified material, and certified
  correlation contract smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = pass`,
  `experimental_correlation.status = pass`,
  `h112_full_body_contact_physics.status = partial`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 1`,
  `remaining blocking gaps = h112_full_body_contact_physics`.

Remaining gap:

- Contact-v6 is a meaningful physics increment, but it is not final delivery.
  Remaining work includes robust body-body contact search, frictional slip law
  calibration, pressure/area V&V, deformable or validated rigid hard-block
  geometry, edge/corner contact handling, and correlation against real H1-12
  physical drop-test data.

### Codex Development Update: H1-12 v6 Assumption Diagnostics-v1, 2026-07-08

Added explicit assumption diagnostics for the contact-v6 six-DOF hard-block
path.

What changed:

- Contact-v6 histories now include:
  - `block_patch_normal_spring_energy`,
  - `block_patch_tangential_spring_energy`.
- Agent reports now include `h112_contact_assumption_diagnostics` for v6 H1-12
  results:
  - `small_angle_limit_rad`,
  - `max_block_rotation_norm_rad`,
  - `small_angle_assumption_ok`,
  - `max_tangential_to_normal_force_ratio`,
  - `penalty_energy_components_available`,
  - `max_tangential_spring_energy_fraction`.
- The risk classifier now flags `h112_small_angle_assumption_exceeded` when
  the v6 hard-block rotation norm exceeds the small-angle limit.
- Delivery readiness now exposes v6 assumption-monitor evidence:
  - `small_angle_monitor_present`,
  - `small_angle_assumption_ok`,
  - `max_block_rotation_norm_rad`,
  - `max_tangential_spring_energy_fraction`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py`
  -> `37 passed in 3.28s`
- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `48 passed in 37.76s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `85 passed in 45.26s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `125 passed in 65.32s`
- Default Agent smoke:
  `out\drop_study\agent_report.json`
  -> first H1-12 case `h112_contact_assumption_diagnostics.available = true`,
  `small_angle_assumption_ok = true`,
  `max_block_rotation_norm_rad = 0.001842807783101475`,
  `max_tangential_spring_energy_fraction = 0.00017124882935636433`.
- Certified geometry, certified acceptance, certified material, and certified
  correlation contract smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  -> `small_angle_monitor_present = true`,
  `small_angle_assumption_ok = true`,
  `max_block_rotation_norm_rad = 0.0016363261150667311`,
  `max_tangential_spring_energy_fraction = 0.00012094937126270904`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 1`,
  `remaining blocking gaps = h112_full_body_contact_physics`.

Interpretation:

- This adds guardrails for the current v6 approximation; it does not validate
  the final H1-12 contact model.
- The workflow still cannot be claimed as final delivery because v6 remains a
  selected-node penalty contact without pressure/area V&V, finite-rotation
  kinematics, calibrated frictional slip, or real H1-12 correlation.

### Codex Development Update: H1-12 v6 Contact Pressure/Area Diagnostics-v1, 2026-07-08

Added contact pressure/area diagnostics for the H1-12 contact-v6 path.

What changed:

- Contact-v6 histories now include:
  - `block_patch_pressure_available`,
  - `block_patch_active_contact_area_m2`,
  - `block_patch_mean_pressure_Pa`,
  - `block_patch_max_pressure_Pa`.
- Pressure is computed only when surface-tributary contact areas are available.
  If the model falls back to uniform node weights, pressure is reported as
  unavailable rather than fabricated.
- Agent reports now include `h112_contact_pressure_diagnostics`:
  - `pressure_area_available`,
  - `pressure_area_model`,
  - `contact_area_total_m2`,
  - `max_active_contact_area_m2`,
  - `min_positive_active_contact_area_m2`,
  - `max_mean_contact_pressure_Pa`,
  - `max_nodal_contact_pressure_Pa`.
- The risk classifier now flags `h112_contact_pressure_area_unavailable` when
  contact-v6 cannot provide area-backed pressure histories.
- Delivery readiness now exposes pressure/area evidence:
  - `pressure_area_monitor_present`,
  - `pressure_area_available_all_cases`,
  - `max_nodal_contact_pressure_Pa`,
  - `max_active_contact_area_m2`.

Local evidence:

- `python -m pytest -q tests/test_drop_study.py`
  -> `37 passed in 3.41s`
- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `50 passed in 37.03s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py`
  -> `88 passed in 39.04s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `128 passed in 58.45s`
- Default Agent smoke:
  `out\drop_study\agent_report.json`
  -> first H1-12 case
  `h112_contact_pressure_diagnostics.pressure_area_available = true`,
  `contact_area_total_m2 = 0.0024999999999999996`,
  `max_mean_contact_pressure_Pa = 1640299.9872955284`,
  `max_nodal_contact_pressure_Pa = 2175057.427716859`.
- Certified geometry, certified acceptance, certified material, and certified
  correlation contract smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  -> `pressure_area_monitor_present = true`,
  `pressure_area_available_all_cases = true`,
  `max_nodal_contact_pressure_Pa = 2146493.2563224295`,
  `max_active_contact_area_m2 = 0.0025`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 1`,
  `remaining blocking gaps = h112_full_body_contact_physics`.

Interpretation:

- This makes contact pressure/area auditable in the current v6 approximation.
- It still does not validate pressure against Lenovo/HWPA experiments or a
  high-fidelity explicit baseline, so `h112_full_body_contact_physics` remains
  a final-delivery blocker.

### Codex Development Update: H1-12 Contact Validation Evidence-v1, 2026-07-08

Added an explicit external-evidence contract for closing the H1-12 contact
physics blocker without pretending that the built-in proxy smoke cases are real
Lenovo/HWPA validation.

What changed:

- Added CLI input `--h112-contact-validation-json`.
- Added `h112_contact_validation_scope_from_json` with schema
  `lenovo_h112_contact_validation_v1`.
- Certified H1-12 contact validation now requires strict provenance:
  - `certified_h112_contact_validation = true`,
  - `certification_id`,
  - `dataset_id`,
  - `validation_source`.
- Certified evidence must reference the current model:
  - `model_reference.h112_model = contact-v6`,
  - `model_reference.solver_model =
    rigid_sphere_block_six_dof_finite_face_contact_v6`.
- Certified evidence must cover every executed H1-12 contact location:
  - `front_edge`,
  - `rear_edge`,
  - `upside_down_front_edge`,
  - `upside_down_rear_edge`.
- Certified evidence must cover the required contact-validation metrics:
  - `sphere_block_force_time_history`,
  - `block_uut_force_time_history`,
  - `active_contact_area`,
  - `mean_contact_pressure`,
  - `max_nodal_contact_pressure`,
  - `block_rotation`,
  - `energy_balance`.
- Agent reports now include `h112_contact_validation_scope`.
- If incomplete evidence is supplied, the report emits
  `uncertified_h112_contact_validation`.
- Delivery readiness now allows `h112_full_body_contact_physics` to pass only
  when:
  - certified H1-12 validation covers the current solver model,
  - every executed H1-12 location and required metric is covered,
  - current contact-v6 small-angle diagnostics pass,
  - current contact-v6 pressure-area diagnostics pass.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `54 passed in 38.78s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `132 passed in 59.25s`
- Default Agent smoke:
  `out\drop_study\delivery_readiness_audit.json`
  -> `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 5`,
  `h112_contact_validation_scope.mode = missing_h112_contact_validation`,
  `h112_full_body_contact_physics.status = partial`.
- Certified geometry, certified acceptance, certified material, and certified
  correlation contract smoke audit:
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  -> `real_lenovo_geometry.status = pass`,
  `calibrated_acceptance_criteria.status = pass`,
  `material_allowables_and_failure.status = pass`,
  `experimental_correlation.status = pass`,
  `h112_contact_validation_scope.mode = missing_h112_contact_validation`,
  `h112_full_body_contact_physics.status = partial`,
  `verdict = not_ready_for_final_delivery`,
  `blocking_gap_count = 1`,
  `remaining blocking gaps = h112_full_body_contact_physics`.

Interpretation:

- This closes the Agent-side evidence contract for H1-12 contact validation.
- It does not by itself make SimTalks final-delivery ready: no real certified
  Lenovo/HWPA contact-validation dataset or high-fidelity explicit baseline has
  been supplied.
- Tests include a synthetic certified validation fixture to prove pass/fail
  behavior, but representative `out/drop_study` reports remain conservative and
  do not claim final delivery.

### Codex Development Update: H1-12 Contact Response Comparison-v1, 2026-07-08

Tightened H1-12 validation from metadata coverage to response-history
comparison against external reference data.

What changed:

- Agent reports now include `h112_contact_validation_response` for each
  contact-v6 H1-12 result. The response contains the recorded time axis and
  metric histories used for validation:
  - `sphere_block_force_time_history`,
  - `block_uut_force_time_history`,
  - `active_contact_area`,
  - `mean_contact_pressure`,
  - `max_nodal_contact_pressure`,
  - `block_rotation`,
  - `energy_balance`.
- H1-12 validation JSON case entries may now provide `reference_histories` or
  `reference_response`, with `time_s` plus the required metric arrays.
- H1-12 validation JSON case entries may provide `tolerances` with
  `max_relative_error` and/or `max_absolute_error` per metric or under
  `default`.
- Added `h112_contact_validation_scope_with_response_comparison`. It compares
  each reference history to the current simulation history by interpolating the
  simulation onto the reference time samples, then checking absolute or relative
  error limits.
- Delivery readiness now treats H1-12 validation as ready only when:
  - validation metadata is certified and covers the current contact-v6 solver,
  - every executed H1-12 location is covered,
  - every required metric is covered,
  - every required metric has a reference history and tolerance,
  - every response-history comparison passes,
  - current contact-v6 runtime diagnostics also pass.
- Metadata-only certified validation no longer closes
  `h112_full_body_contact_physics`; it remains `partial` until response
  comparison passes.

Local evidence:

- `python -m pytest -q tests/test_drop_agent_loop.py -k "h112_contact_validation or h112_response"`
  -> `5 passed, 51 deselected in 7.30s`
- `python -m pytest -q tests/test_drop_agent_loop.py`
  -> `56 passed in 43.09s`
- `python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `134 passed in 63.28s`
- Certified metadata-only H1-12 validation test now proves:
  `h112_contact_validation_scope.metadata_ready = true`,
  `response_comparison.adequate_response_comparison = false`,
  `delivery_ready = false`, and
  `h112_full_body_contact_physics.status = partial`.
- Synthetic response-comparison positive test proves the contract can close
  H1-12 only when all reference histories match the deterministic current
  response within tolerance.
- Synthetic mismatch negative test proves an out-of-tolerance reference history
  keeps `delivery_ready = false`.
- Refreshed conservative representative audits:
  `out\drop_study\delivery_readiness_audit.json` and
  `out\drop_study\delivery_readiness_audit_certified_geometry_acceptance_material_correlation.json`
  still report `verdict = not_ready_for_final_delivery`.
- Gemini review:
  `dev\review\42_lenovo_dropstudy_h112_response_comparison_gemini.md`
  -> `Accepted with minor notes`, no blockers. Minor notes were host-side
  reduction scalability and non-strict energy conservation interpretation.

Interpretation:

- This is a stronger Agent/V&V layer than the previous metadata-only contract.
- It still does not make the project final-delivery ready, because the
  representative outputs do not include a real Lenovo/HWPA or high-fidelity
  external H1-12 reference dataset.
- The next real blocker is acquiring or generating certified external H1-12
  reference histories with accepted tolerances for the target product model.

### External Reference Search: Public LS-DYNA Candidates, 2026-07-08

Searched public LS-DYNA drop-test references and added
`docs/drop_study/LS_DYNA_REFERENCE_CANDIDATES.md`.

Result:

- Public LS-DYNA examples exist for generic drop testing and several consumer
  electronics workflows.
- The strongest public adapter smoke target is ANSYS LS-DYNA Examples
  "Drop Test", because it exposes a simple deformable-body/rigid-wall setup and
  database keywords such as `*DATABASE_GLSTAT`, `*DATABASE_MATSUM`,
  `*DATABASE_NODOUT`, `*DATABASE_RWFORC`, and `*DATABASE_BINARY_D3PLOT`.
- Public electronics references include:
  - Ansys LS-DYNA router and cell-phone drop workflow demo,
  - BETA CAE cell-phone LS-DYNA impact analysis,
  - PCB product-level free-drop study using ANSYS/LS-DYNA and experiments,
  - Predictive Engineering electronic device drop case with MIL-STD-810e
    positions and production acceptance narrative,
  - CADFEM/LS-DYNA conference workflow for automated sequential drop positions,
  - Ozen consumer electronics LS-DYNA submodeling workflow.
- No public source found so far provides the exact Lenovo H1-12
  steel-ball/hard-block/UUT setup with complete input deck, raw histories, and
  certified validation status.

Decision:

- Use public LS-DYNA examples for adapter and workflow smoke validation.
- Use public electronic-product papers and demos as modeling-depth references.
- Do not mark final delivery ready from these sources alone.
- Build or obtain a dedicated LS-DYNA H1-12 baseline with the exact required
  response histories before trying to close `h112_full_body_contact_physics`.

### Codex Development Update: LS-DYNA H1-12 Reference Adapter-v1, 2026-07-08

Added a concrete adapter path for external LS-DYNA reference histories.

What changed:

- Added `scripts/lsdyna_h112_validation_adapter.py`.
- The adapter reads a `lsdyna_h112_reference_manifest_v1` manifest plus
  LS-DYNA/binout/LS-PrePost exported CSV or TSV files.
- The adapter writes `lenovo_h112_contact_validation_v1`, ready for:
  `python scripts\drop_agent_loop.py --h112-contact-validation-json <baseline.json>`.
- The adapter supports column aliases for:
  - time,
  - sphere/block force,
  - block/UUT or rigid-wall reaction force,
  - active contact area,
  - mean contact pressure,
  - max nodal contact pressure,
  - block rotation,
  - total energy.
- The adapter intentionally does not parse binary `d3plot` or `binout`;
  external LS-DYNA histories must be exported to CSV or TSV first.
- Added `tests/test_lsdyna_h112_validation_adapter.py`.

Local evidence:

- `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py`
  -> `2 passed in 0.64s`
- `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py tests/test_drop_agent_loop.py`
  -> `58 passed in 45.66s`
- `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `136 passed in 65.99s`

Interpretation:

- This converts the public LS-DYNA reference-search result into an executable
  SimTalks integration path.
- It still does not close final delivery because no real Lenovo/HWPA or
  dedicated LS-DYNA H1-12 baseline histories have been supplied yet.

### Codex Development Update: Public Analog Validation Pack-v1, 2026-07-08

Converted the public-case research pass into an executable validation layer.

What changed:

- Added `PUBLIC_VALIDATION_CASES.md` and
  `public_validation_case_registry.json`.
- Kept the Lenovo PPT as the authority for H1-12/H1-17 and recorded H1-12 as
  an internal Lenovo/HWPA test item number rather than a public standard.
- Ranked public analog cases by usefulness for H1-12/H1-17 validation:
  notebook whole-machine ball-drop/LCD damage, thin display-glass ball drop,
  mounted tempered-glass ball impact, portable-device Hopkinson impact, 3C
  product LS-DYNA drop, notebook SSD drop, TFT-LCD monitor drop, PCB
  product-level free drop, and the ANSYS LS-DYNA public drop example.
- Added `scripts/public_validation_pack.py` to generate public validation pack
  templates and validate digitized CSV/TSV histories.
- Added explicit guardrails so public analog packs cannot claim certified
  Lenovo/HWPA H1-12 provenance or final H1-12 delivery readiness.

Local evidence:

- `python -m pytest -q tests/test_public_validation_pack.py tests/test_public_validation_registry.py`
  -> `10 passed in 0.17s`

Interpretation:

- This creates a runnable validation track for public literature data.
- It still does not close final delivery because public analog cases are not
  the PPT-defined Lenovo H1-12 hard-block/UUT baseline.

### Gemini 3.1 Pro Review 43: Public Analog Validation Pack, 2026-07-08

Scope:

- Public-case registry and documentation.
- `scripts/public_validation_pack.py`.
- Public validation pack tests.

Verdict: `pass-with-minor-issues`; no major blockers.

Findings acted on:

- CSV/TSV parser now strips whitespace from headers, column names, and cell
  values.
- Duplicate headers after stripping are rejected.
- Metric reports now include `warnings`.
- A comparison column without acceptance bounds now emits
  `comparison_has_no_error_limit` as a warning instead of hiding the issue in
  generic reasons.

Local evidence after fixes:

- `python -m pytest -q tests/test_public_validation_pack.py tests/test_public_validation_registry.py`
  -> `10 passed in 0.17s`

Remaining delivery gap:

- Public analog cases are now testable, but final H1-12 delivery still needs a
  proprietary Lenovo/HWPA physical baseline or a dedicated LS-DYNA H1-12
  reference matching the PPT-defined hard-block/UUT setup.

### Codex Development Update: Public Validation Agent Integration-v1, 2026-07-08

Public analog validation is now part of the Agent report chain.

What changed:

- Added `public_validation_scope_from_reports` in `scripts/drop_agent_loop.py`.
- Added CLI option `--public-validation-report-json`; it can be repeated.
- Agent reports now include `public_validation_scope`.
- Delivery readiness audits now include
  `public_analog_validation_evidence`.
- The public analog check is non-blocking and cannot make
  `final_delivery_ready` true.
- Public reports that claim `final_h112_delivery_ready` or certified H1-12
  contact validation are rejected.

Local evidence:

- `python -m pytest -q tests/test_public_validation_pack.py tests/test_public_validation_registry.py tests/test_drop_agent_loop.py`
  -> `69 passed in 47.06s`
- Broader regression:
  `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py tests/test_public_validation_pack.py tests/test_public_validation_registry.py tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `149 passed in 66.65s`

Interpretation:

- Public literature data can now enter the Agent as auditable regression
  evidence.
- It remains separate from certified Lenovo/HWPA H1-12 evidence.

### Codex Development Update: LS-DYNA H1-12 Baseline Template-v1, 2026-07-08

Added a concrete file template for acquiring a dedicated H1-12 LS-DYNA
baseline.

What changed:

- `scripts/lsdyna_h112_validation_adapter.py` now supports
  `--write-template <dir>`.
- The template writes `lsdyna_h112_reference_manifest.json` plus four CSV
  headers:
  - `front_edge.csv`
  - `rear_edge.csv`
  - `upside_down_front_edge.csv`
  - `upside_down_rear_edge.csv`
- CSV columns cover:
  `time_s`, sphere/block force, block/UUT force, active contact area, mean and
  max contact pressure, block rotation, and total tracked energy.
- Empty optional provenance fields are allowed for non-certified templates, but
  certified H1-12 conversion still requires non-empty certification, dataset,
  and validation-source IDs.

Local evidence:

- `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py`
  -> `3 passed in 0.65s`
- `python scripts/lsdyna_h112_validation_adapter.py --write-template out/drop_study/lsdyna_h112_reference_template --overwrite`
  -> generated four H1-12 CSV templates and one manifest.
- Broader regression:
  `python -m pytest -q tests/test_lsdyna_h112_validation_adapter.py tests/test_public_validation_pack.py tests/test_public_validation_registry.py tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py`
  -> `150 passed in 65.59s`

Interpretation:

- This does not provide the missing baseline data.
- It removes ambiguity about the file contract required from LS-DYNA, a lab, or
  a partner simulation team.

### Gemini 3.1 Pro Review 44 Attempt, 2026-07-08

Scope requested:

- Public validation report ingestion by the Agent.
- Non-blocking `public_analog_validation_evidence` delivery audit check.
- LS-DYNA H1-12 baseline template generation.

Result:

- Gemini command exited with code `0`, but returned no stdout.
- The latest Gemini brain directory was empty.
- No verdict is available, so this attempt is not counted as an accepted
  checkpoint review.

Current review status:

- Review 43 remains the last usable Gemini checkpoint.

## 7. Current Demo Commands

Run the proxy Agent loop:

```powershell
python scripts\drop_agent_loop.py --limit-h117 2 --run-h112 --output out\drop_study\agent_report.json --case-manifest-output out\drop_study\case_manifest.json --delivery-audit-output out\drop_study\delivery_readiness_audit.json
```

```text
case_count = 6
risk_count depends on the selected H1-17 cases and proxy region thresholds
H1-12 model = rigid_sphere_block_six_dof_finite_face_contact_v6
H1-12 impactor_contact_model = spherical_impactor_top_face_contact_v6
H1-12 block_patch_contact_model = six_dof_sphere_block_surface_area_contact_v6
H1-12 block_patch_contact_weighting = surface_tributary_area_v6
case_manifest.schema_version = lenovo_drop_case_manifest_v1
delivery_readiness.verdict = not_ready_for_final_delivery
delivery_readiness.proxy_workflow_ready = true
```

Run the full proxy standard expansion:

```powershell
python scripts\drop_agent_loop.py --limit-h117 0 --include-convertible --run-h112 --output out\drop_study\agent_report_full.json
```

Current representative output:

```text
case_count = 120
risk_count = 112
H1-17 Bare System Drop Test = 84
H1-17 TCO Corner Drop = 32
H1-12 Weight Drop Test = 4
product modes = notebook/stand/tent/tablet, 29 cases each
H1-17 and H1-12 region_response.temporal_mode = peak_over_steps
H1-12 risk_count = 0
case_manifest.case_count = 120
```

This report is intentionally generated under `out/` because it is a run
artifact. The authoritative code path is covered by
`tests/test_drop_agent_loop.py`.

Run the binary NPZ mesh input smoke path:

```powershell
python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_input.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_mesh_npz.json
```

Current representative output:

```text
case_count = 5
risk_count = 0
model_scope = external Tet4 mesh NPZ: out\drop_study\proxy_mesh_input.npz
H1-17 and H1-12 region_response.lcd_panel.temporal_mode = peak_over_steps
H1-12 model = rigid_sphere_block_six_dof_finite_face_contact_v6
H1-12 impactor_contact_model = spherical_impactor_top_face_contact_v6
H1-12 block_patch_contact_weighting = surface_tributary_area_v6
```

Run the multi-material metadata smoke path:

```powershell
python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial.npz --limit-h117 1 --run-h112 --duration 0.001 --output out\drop_study\agent_report_multimaterial_npz.json
```

Current representative output:

```text
case_count = 5
risk_count = 0
material_scope.mode = elementwise_isotropic_v1
material_scope.material_names = plastic_cover,metal_frame
material_scope.material_volume_fractions = 0.5,0.5
H1-12 model = rigid_sphere_block_six_dof_finite_face_contact_v6
H1-12 impactor_contact_model = spherical_impactor_top_face_contact_v6
H1-12 block_patch_contact_model = six_dof_sphere_block_surface_area_contact_v6
H1-12 block_patch_contact_weighting = surface_tributary_area_v6
material_response groups = plastic_cover,metal_frame
material_response.plastic_cover.temporal_mode = peak_over_steps
warnings = uncalibrated_proxy_region_rules,softened_target_contact_stiffness,h112_contact_v6_unvalidated_six_dof_contact
```

Run the material allowable risk smoke path:

```powershell
python scripts\drop_agent_loop.py --mesh-npz out\drop_study\proxy_mesh_multimaterial_allowables.npz --limit-h117 1 --duration 0.002 --stress-limit 1e20 --acceleration-limit 1e20 --output out\drop_study\agent_report_material_allowable_npz.json
```

Current representative output:

```text
case_count = 1
risk_count = 1
reason = material_allowable_proxy_exceeds_limit
first material risk = plastic_cover / max_von_mises_Pa
```

Current local gate:

```powershell
python -m pytest -q tests/test_drop_study.py tests/test_drop_agent_loop.py tests/test_fem_explicit.py tests/test_fem_review_fixes.py tests/test_solver_abi.py tests/test_coupling_fem_dynamic.py
```

```text
134 passed in 63.28s
```

Latest full local gate:

```text
134 passed in 63.28s
```
