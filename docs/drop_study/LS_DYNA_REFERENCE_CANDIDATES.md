# LS-DYNA Reference Candidates for Lenovo DropStudy

Date: 2026-07-08

Purpose: identify public LS-DYNA cases that can guide SimTalks electronic-product
drop validation. These sources are reference candidates, not automatically final
delivery standards.

## Decision

No public source found so far provides the exact Lenovo H1-12 steel
ball/hard-block/UUT setup with complete LS-DYNA input deck, raw output database,
and certified response histories. Therefore:

- use public LS-DYNA examples to validate workflow and adapter mechanics,
- use public electronic-product LS-DYNA studies to define modeling expectations,
- require a dedicated LS-DYNA or physical-test baseline for final H1-12
  delivery evidence.

## Candidate Ranking

### A. Directly Useful for Adapter and Workflow Smoke Tests

1. **ANSYS LS-DYNA Examples: Drop Test**

   URL: <https://lsdyna.ansys.com/drop-test/>

   Fit:

   - public LS-DYNA drop-test example,
   - deformable body dropped on a rigid wall,
   - includes database keywords relevant to SimTalks validation mapping:
     `*DATABASE_GLSTAT`, `*DATABASE_MATSUM`, `*DATABASE_NODOUT`,
     `*DATABASE_RWFORC`, and `*DATABASE_BINARY_D3PLOT`,
   - includes initial velocity and rigid-wall setup.

   Use in SimTalks:

   - first LS-DYNA adapter smoke case for rigid-wall drop,
   - mapping sanity check for energy, reaction force, nodal acceleration, and
     displacement histories,
   - not a Lenovo or H1-12 final standard because it is not an electronic
     assembly and not the steel ball/hard-block/UUT contact setup.

### B. Strong Electronic-Product Modeling References

2. **Ansys: Drop Test Simulation Demo**

   URL: <https://www.ansys.com/resource-center/demo/drop-test-demo>

   Fit:

   - LS-DYNA drop-test workflow for consumer electronics,
   - discusses router and cell-phone examples,
   - covers CAD/material import, bonded connections, mesh setup, orientation
     generation, drop height or initial velocity, rigid wall friction/gap, and
     post-processing of stress, plastic strain, displacement, velocity, and
     acceleration.

   Use in SimTalks:

   - workflow reference for Agent orchestration,
   - orientation generator reference for face/edge/corner drop automation,
   - not a final numerical reference because no public raw result histories are
     exposed.

3. **BETA CAE: Impact Analysis of a Cellular Phone**

   URL: <https://www.beta-cae.com/events/c4pdf/2A_1_wei_liu.pdf>

   Fit:

   - LS-DYNA cell-phone drop simulation,
   - full assembly scale: around 550,000 elements and more than 130 components,
   - focuses on cover glass, LCD layers, camera module impact loading, and split
     steel band integrity,
   - explicitly notes physical tests are the reliable final validation source,
   - reports camera lens acceleration history and a peak around 30,000 g after
     filtering.

   Use in SimTalks:

   - modeling-depth target for phone/laptop assembly fidelity,
   - output target reference for acceleration histories and component-level
     risks,
   - not a direct reference standard without access to the full model and raw
     histories.

4. **Dynamic Responses of PCB Under Product-Level Free Drop Impact**

   URL: <https://ws.binghamton.edu/park/publications/2010-1_Da_Yu_Free_Drop_Test.pdf>

   Fit:

   - ANSYS/LS-DYNA product-level free-drop simulations with experiments,
   - focused on cellular-phone PCB dynamic response,
   - useful for board deformation and solder/package reliability logic.

   Use in SimTalks:

   - reference for future PCB/package submodel validation,
   - not enough for the current H1-12 ball/block/UUT contact validation unless
     raw reference histories are obtained or carefully digitized as
     non-certified research data.

5. **Predictive Engineering: Composite Shelled Electronic Device Drop Test**

   URL:
   <https://www.predictiveengineering.com/sites/default/files/ls-dyna_fea_simulation_of_drop_test_of_a_composite_electronic_device_satellite_receiver_with_antenna.pdf>

   Fit:

   - LS-DYNA electronic device drop case,
   - MIL-STD-810e sequence of 26 positions,
   - model used to document experimental failures and support production
     acceptance,
   - includes composite shell, magnesium housing, mass idealization, and failure
     correlation narrative.

   Use in SimTalks:

   - governance reference for production acceptance and physical-test
     correlation,
   - orientation coverage reference,
   - no public deck or raw histories, so not a direct numerical validation
     standard.

### C. Automation and Advanced Workflow References

6. **2024 LS-DYNA Conference: Sequential Drop Test Simulations Through Automated Process**

   URL:
   <https://www.dynalook.com/conferences/17th-international-ls-dyna-conference-2024/drop-impact-dynamics/stelzmann_cadfem.pdf>

   Fit:

   - discusses automated drop positions with LS-DYNA `*CASE`,
   - uses rigid plates or rigid walls and initial velocity from drop height,
   - covers face, edge, and corner drops and sequential restart logic.

   Use in SimTalks:

   - reference for multi-case Agent orchestration,
   - reference for not rotating the model and instead defining drop direction
     and impact planes,
   - not an H1-12 contact validation standard.

7. **Ozen Engineering: Explicit Drop Test and Submodeling with ANSYS LS-DYNA**

   URL:
   <https://www.ozeninc.com/wp-content/uploads/2021/04/Cowan_OzenEng_AnsysConf2011_DropTestSubmodel.pdf>

   Fit:

   - consumer electronics drop-test case,
   - global/local LS-DYNA submodeling for a mobile electronic device with BGA
     package,
   - useful for high-accuracy local component assessment.

   Use in SimTalks:

   - future roadmap reference for PCB/BGA local submodeling,
   - not a direct H1-12 contact-history baseline.

## Recommended Adoption for SimTalks

### Phase 1: LS-DYNA Adapter Smoke

Use ANSYS LS-DYNA Examples "Drop Test" as the first public deck-style smoke
target. Required adapter outputs:

- rigid-wall reaction force,
- nodal displacement/velocity/acceleration,
- global energy,
- material/part energy summary,
- d3plot state sampling.

This validates the LS-DYNA-to-SimTalks result ingestion mechanics but does not
claim Lenovo final delivery.

### Phase 2: Electronic Product Modeling Template

Use the Ansys demo, BETA CAE cell-phone paper, Predictive Engineering
electronic-device case, and PCB free-drop paper to define the expected modeling
standard:

- full assembly with many components,
- bonded/contact connections,
- real CAD-derived mesh,
- component-level regions,
- acceleration and stress histories,
- material damping/viscoelasticity when relevant,
- physical-test correlation as final validation.

### Phase 3: H1-12 Final Reference Baseline

Create a dedicated LS-DYNA baseline for the Lenovo H1-12 setup because no exact
public case was found. The baseline should export histories matching the current
SimTalks contract:

- `front_edge`,
- `rear_edge`,
- `upside_down_front_edge`,
- `upside_down_rear_edge`,
- `sphere_block_force_time_history`,
- `block_uut_force_time_history`,
- `active_contact_area`,
- `mean_contact_pressure`,
- `max_nodal_contact_pressure`,
- `block_rotation`,
- `energy_balance`.

Minimum LS-DYNA database needs:

- `*DATABASE_GLSTAT`,
- `*DATABASE_MATSUM`,
- `*DATABASE_NODOUT`,
- `*DATABASE_RWFORC`,
- `*DATABASE_BINARY_D3PLOT`,
- selected history nodes/sets on the block, impactor, and UUT contact region.

The resulting LS-DYNA histories can then be converted to
`lenovo_h112_contact_validation_v1` and passed to:

```powershell
python scripts\lsdyna_h112_validation_adapter.py --write-template out\drop_study\lsdyna_h112_reference_template --overwrite
python scripts\lsdyna_h112_validation_adapter.py --manifest <lsdyna_manifest.json> --output <baseline.json>
python scripts\drop_agent_loop.py --h112-contact-validation-json <baseline.json> ...
```

## LS-DYNA Adapter Contract

`scripts/lsdyna_h112_validation_adapter.py` converts LS-DYNA/binout/LS-PrePost
CSV or TSV exports into the SimTalks H1-12 validation contract.

Input manifest schema:

```json
{
  "schema_version": "lsdyna_h112_reference_manifest_v1",
  "provenance": {
    "certified_h112_contact_validation": true,
    "certification_id": "LS-DYNA-H112-...",
    "dataset_id": "LS-DYNA-H112-DB-...",
    "validation_source": "ls_dyna_h112_baseline"
  },
  "model_reference": {
    "h112_model": "contact-v6",
    "solver_model": "rigid_sphere_block_six_dof_finite_face_contact_v6"
  },
  "tolerances": {
    "default": {
      "max_relative_error": 0.15
    }
  },
  "cases": [
    {
      "location": "front_edge",
      "source_file": "front_edge.csv"
    }
  ]
}
```

Supported CSV/TSV column aliases include:

- `time_s`, `time`, or `t`,
- `sphere_block_force`, `impactor_block_force`, or
  `ball_block_force_N`,
- `block_patch_force`, `block_uut_force_N`, `rwforc`, or
  `reaction_force_N`,
- `block_patch_active_contact_area_m2` or `contact_area_m2`,
- `block_patch_mean_pressure_Pa`,
- `block_patch_max_pressure_Pa`,
- `block_rotation_norm_rad`,
- `total_tracked_energy` or `glstat_total_energy`.

This adapter is intentionally file-format conservative. It does not parse
binary `d3plot` or `binout` directly; LS-DYNA results should be exported to
CSV/TSV first.

Only then should `h112_full_body_contact_physics` be considered for final
delivery closure.
