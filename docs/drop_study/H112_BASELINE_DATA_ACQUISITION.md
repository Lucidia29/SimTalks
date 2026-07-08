# H1-12 Baseline Data Acquisition

Date: 2026-07-08

Purpose: define how to obtain credible baseline data for the Lenovo H1-12
weight-drop simulation workflow and prevent public reference cases from being
misused as final delivery evidence.

Related public-case registry:

- `PUBLIC_VALIDATION_CASES.md`
- `public_validation_case_registry.json`

## Decision

No public source found so far is a true Lenovo H1-12 baseline. A final baseline
must come from one of these routes:

1. Lenovo or HWPA physical H1-12 test data with enough instrumentation and
   provenance.
2. A dedicated LS-DYNA H1-12 reference run built from the Lenovo procedure,
   product geometry, material data, contacts, and acceptance rules.
3. A partner or lab LS-DYNA study run under a documented reference protocol.

Public LS-DYNA and academic cases are still useful, but only as lower-tier
evidence:

- adapter and workflow smoke tests,
- modeling-depth references,
- trend and response-shape checks,
- academic validation examples after curve digitization or author data request.

They must not be labelled as certified H1-12 evidence unless the source provides
the H1-12 procedure, geometry/model, material definitions, raw histories,
filtering conventions, and validation approval.

## Evidence Tiers

### Tier S: Final Delivery Baseline

Minimum acceptable sources:

- Lenovo/HWPA physical H1-12 drop-test result package.
- Dedicated LS-DYNA reference model and run package created for the same H1-12
  test definition.
- Third-party lab or consultant baseline with solver version, model, raw
  histories, and sign-off.

Use:

- final delivery readiness,
- threshold calibration,
- acceptance or rejection of solver predictions.

### Tier A: Solver Correlation Baseline

Source:

- self-produced or partner-produced LS-DYNA model of the H1-12 setup.

Use:

- solver-to-solver comparison,
- contact-force and energy-history correlation,
- Agent report gating before real hardware correlation is available.

Limit:

- this validates against LS-DYNA modeling assumptions, not directly against
  physical product behavior.

### Tier B: Public LS-DYNA Workflow Baseline

Source examples:

- Ansys LS-DYNA Examples "Drop Test":
  https://lsdyna.ansys.com/drop-test/

Use:

- download/open keyword deck,
- run a known drop model,
- verify result extraction and adapter mapping for `GLSTAT`, `MATSUM`,
  `NODOUT`, `RWFORC`, and `D3PLOT`.

Limit:

- generic deformable-body / rigid-wall case,
- not an electronic product,
- not the Lenovo H1-12 impactor/block/UUT setup.

### Tier C: Public Electronic-Product Academic Cases

Candidate sources:

- "Simulation and Verification of the Drop Test of 3C Products"
  https://www.dynalook.com/conferences/international-conf-2004/14-2.pdf
- "Impact Analysis of a Cellular Phone"
  https://www.beta-cae.com/events/c4pdf/2A_1_wei_liu.pdf
- "Dynamic responses of PCB under product-level free drop impact"
  https://ws.binghamton.edu/park/publications/2010-1_Da_Yu_Free_Drop_Test.pdf
- Binghamton poster with DIC/PCB response context
  https://ws.binghamton.edu/park/posters/Da_Yu.pdf

Use:

- define expected electronic-product modeling fidelity,
- digitize acceleration, displacement, strain, and stress curves when raw data
  is unavailable,
- request raw histories and DIC data from authors,
- create non-certified academic validation packs.

Limit:

- model decks and raw histories are usually absent,
- geometry and product construction differ from Lenovo laptops,
- data digitized from figures should carry loose tolerances and
  `academic_digitized_non_certified` provenance.

### Tier D: Standards-Style Board-Level Drop Cases

Candidate sources:

- JEDEC JESD22-B111 board-level drop studies, including public papers with
  1500 g / 0.5 ms pulse conditions.

Use:

- PCB/solder/package submodel validation,
- input-G or support-excitation workflow checks,
- future electronic reliability module.

Limit:

- board-level component qualification is not whole-product H1-12 weight-drop
  validation.

### Tier E: Other Solver Or Physical Public Data

Possible sources:

- Abaqus/Explicit electronic drop studies,
- Radioss/OpenRadioss impact examples,
- physical drop-weight tests with published time histories,
- high-speed DIC datasets.

Use:

- generic explicit contact and impact validation,
- trend checks when LS-DYNA data is unavailable.

Limit:

- not an LS-DYNA baseline unless rerun in LS-DYNA or mapped through a documented
  solver-correlation protocol.

## Minimum H1-12 Baseline Package

The baseline package should include:

- test standard revision and case list,
- impactor mass, impactor geometry, height, gravity, and initial velocity,
- hard-block geometry, mass/inertia, stiffness/material model, and friction,
- UUT geometry or simplified certified proxy,
- component and named-region map,
- materials and material-card assumptions,
- contacts, tied constraints, adhesives, fasteners, and gaps,
- mesh, element types, element quality summary, and mass scaling controls,
- solver version, precision, time-step controls, hourglass controls, and
  filtering rules,
- acceptance thresholds and engineering sign-off identity.

Required histories for the current SimTalks H1-12 contract:

- `sphere_block_force_time_history`,
- `block_uut_force_time_history`,
- `active_contact_area`,
- `mean_contact_pressure`,
- `max_nodal_contact_pressure`,
- `block_rotation`,
- `energy_balance`.

Required H1-12 locations:

- `front_edge`,
- `rear_edge`,
- `upside_down_front_edge`,
- `upside_down_rear_edge`.

Recommended additional product histories:

- UUT acceleration at sensor/named-region locations,
- LCD/display stack stress and strain,
- battery pack acceleration and displacement,
- hinge, cover, frame, and IO-clearance relative displacement,
- adhesive or pad compression,
- high-speed video or DIC displacement when available.

## Practical Acquisition Plan

### Step 1: Request The Real Evidence Bundle

Ask Lenovo/HWPA/test lab for:

- H1-12 procedure revision,
- anonymized or simplified certified UUT geometry,
- sensor positions and coordinate systems,
- raw acceleration/force/displacement histories,
- pass/fail observations and post-test inspection notes,
- test repeat count and scatter,
- filtering and sampling conventions.

This is the only route that can support final product-delivery claims.

### Step 2: Build A Dedicated LS-DYNA Reference

If real physical data is not available:

1. Build the H1-12 impactor/block/UUT model in LS-DYNA.
2. Run the four required orientations and locations.
3. Export CSV or TSV histories through LS-PrePost/binout processing.
4. Convert the exports with `scripts/lsdyna_h112_validation_adapter.py`.
5. Mark the resulting dataset as `ls_dyna_h112_baseline`, not as physical
   validation.

Template command:

```powershell
python scripts\lsdyna_h112_validation_adapter.py `
  --write-template out\drop_study\lsdyna_h112_reference_template `
  --overwrite
```

The generated template contains the four PPT-required H1-12 locations and CSV
headers for force, pressure, contact area, block rotation, and energy histories.

### Step 3: Use Public Sources As Lower-Tier Gates

Use public LS-DYNA examples for adapter smoke tests, then build academic
digitized validation packs from phone/PCB papers. Each public pack must carry
explicit provenance:

- `public_lsdyna_workflow_non_h112`,
- `academic_digitized_non_certified`,
- `board_level_jedec_non_h112`.

### Step 4: Keep The Delivery Audit Conservative

The Agent must remain `not_ready_for_final_delivery` until a Tier S or approved
Tier A H1-12 package is available and all required histories pass tolerance
checks.
