# Public Validation Cases for Lenovo DropStudy

Date: 2026-07-08

## Position

The Lenovo PPT is the authority for `H1-12` and `H1-17`. The screenshot confirms
the interpretation that `H1-12` is an internal Lenovo/HWPA test item number, not
a public standard identifier.

Therefore public sources should be used as similar validation cases, not as
direct H1-12 certification evidence.

Machine-readable registry:

- `docs/drop_study/public_validation_case_registry.json`

Executable adapter:

- `scripts/public_validation_pack.py`

## PPT-Based Target

`H1-12` target:

- UUT rests on a hard flat surface.
- A `100 x 50 x 20 mm` hard block is placed on the UUT.
- A `2.5 kg` weight, such as a steel ball, is dropped from `25 cm`.
- Nominal impact energy is `6.13125 J`.
- Nominal impact velocity is `2.2147 m/s`.
- Acceptance observations include cover cracks, deformation, LCD defects, and
  battery marks.
- Required locations are front edge, rear edge, upside-down front edge, and
  upside-down rear edge.

`H1-17` target:

- Bare system free-drop testing.
- Multiple product modes, heights, impact surfaces, impact orientations, and
  defined drop order.

## Ranked Public Candidates

### 1. Notebook whole-machine ball-drop / LCD damage

Source:

- "Research on the relationship between the rigidity of cover glass and the
  damage of LCD in the drop test of whole machine"
- DOI: `10.1109/IPFA49335.2020.9260978`
- URL: https://ieeexplore.ieee.org/document/9260978/

Fit:

- Closest public lead found for the PPT H1-12 scenario.
- It explicitly mentions notebook computer whole-machine mechanical testing,
  ball drop testing, cover-glass rigidity, and LCD damage.

Data status:

- Public metadata/abstract found.
- Full raw histories were not found publicly.

Use:

- First priority for author/publisher data request.
- If the full paper and curves are obtained, use it as the first non-Lenovo
  product-level H1-12-like validation pack.

Not enough for final H1-12:

- No Lenovo hard-block setup, no PPT case list, no raw histories, and no
  Lenovo/HWPA provenance.

### 2. Thin display glass under steel-ball drop

Source:

- "Dynamic Analysis of Thin Glass Under Ball Drop Impact With New Metrics"
- DOI: `10.1115/IPACK2013-73291`
- URL:
  https://asmedigitalcollection.asme.org/InterPACK/proceedings/InterPACK2013/55751/V001T03A006/264983

Fit:

- Very relevant to the LCD/glass part of H1-12.
- Covers steel-ball drop, display glass, DIC measurements, and ANSYS/LS-DYNA
  verification.

Data status:

- Public article and figures are available.
- Raw time histories were not confirmed publicly.

Use:

- Digitize deflection/strain/contact-time curves.
- Build an `academic_digitized_non_certified` glass-impact validation pack.
- Use it to validate future display glass response and fracture-risk proxies.

Not enough for final H1-12:

- It is a glass panel test, not a whole laptop with hard block and UUT support.

### 3. Mounted tempered glass steel-ball impact

Source:

- "Numerical prediction of dynamic fracture strength of edge-mounted
  non-symmetric tempered glass panels under steel ball drop impact"
- DOI: `10.1016/j.jmrt.2021.12.134`
- URL: https://www.sciencedirect.com/science/article/pii/S2238785421015775

Fit:

- Relevant for glass fracture and mounted-boundary effects.
- Open-access article reports finite element prediction verified against
  ball-drop impact tests.

Data status:

- Open-access text is available.
- Raw histories were not confirmed publicly.

Use:

- Use as a glass material/fracture criterion reference.
- Digitize deformation and stress comparison if needed.

Not enough for final H1-12:

- Glass panel only; no whole electronic product or hard-block impact transfer.

### 4. Portable electronic device with measured impact force pulse

Source:

- "Drop impact of a typical portable electronic device"
- DOI: `10.2495/SU060481`
- URL: https://www.witpress.com/Secure/elibrary/papers/SU06/SU06048FU1.pdf

Fit:

- Strong for impact-pulse transfer and internal PCB response.
- The public PDF describes a portable device specimen with an outer case, PCB,
  and BGA package.
- Impact force pulses were measured with a Hopkinson bar, and PCB/case strains
  were recorded.

Data status:

- Public PDF includes geometry, setup, response plots, and peak trends.
- Curves must be digitized unless author data is obtained.

Use:

- Validate force-pulse handling, PCB strain response, and impact velocity
  sensitivity.
- Useful for both H1-12-like local impulse transfer and H1-17-like free-drop
  response.

Not enough for final H1-12:

- The specimen impacts a bar in a controlled rig; it is not a weight dropped
  through a hard block onto a resting UUT.

### 5. 3C product LS-DYNA drop with acceleration/stress comparison

Source:

- "Simulation and Verification of the Drop Test of 3C Products"
- URL: https://www.dynalook.com/conferences/international-conf-2004/14-2.pdf

Fit:

- Best public LS-DYNA plus experiment case found for an electronic product
  workflow.
- Public PDF includes a Motorola CD938 top-housing model, material table, drop
  height, impact angles, filtered acceleration comparison, and stress histories.

Data status:

- Public PDF has enough plotted data and summary values for a digitized
  regression pack.

Use:

- Make this the first public academic validation fixture because it is available
  and LS-DYNA-based.
- Validate acceleration history processing, filtering assumptions, stress peak
  extraction, and angle sensitivity.

Not enough for final H1-12:

- It is closer to H1-17 free drop than H1-12 localized weight drop.

### 6. Notebook SSD drop test and finite element analysis

Source:

- "Prediction of Vulnerable Location and Fatigue Life of an SSD Mounted on a
  Notebook Computer Utilizing Drop Test and Finite Element Analysis"
- DOI: `10.5050/KSNVE.2021.31.6.692`
- URL:
  https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART002786033

Fit:

- Notebook-specific.
- Uses a jig with the same weight and structure as an actual computer and fixes
  the SSD in a notebook-like location.

Data status:

- Public metadata/abstract found.
- Full data not confirmed publicly.

Use:

- Request full text/data.
- Use later for SSD/PCB component-level reliability, not for LCD/top-cover
  H1-12 validation.

Not enough for final H1-12:

- Focus is SSD solder fatigue, not localized top-cover/LCD weight impact.

### 7. TFT-LCD monitor drop simulation and validation

Source:

- "Drop simulation/experimental verification and shock resistance improvement
  of TFT-LCD monitors"
- DOI: `10.1016/j.microrel.2006.11.013`
- URL: https://www.sciencedirect.com/science/article/abs/pii/S0026271406004161

Fit:

- Relevant to display product shock response and LS-DYNA/test correlation.

Data status:

- Abstract and public previews found.
- Raw curves not confirmed publicly.

Use:

- Use if full curves are available.
- Helps LCD/display-stack validation more than whole-laptop H1-12 validation.

### 8. PCB product-level free-drop impact

Source:

- "Dynamic responses of PCB under product-level free drop impact"
- DOI: `10.1016/j.microrel.2010.02.002`
- URL: https://ws.binghamton.edu/park/publications/2010-1_Da_Yu_Free_Drop_Test.pdf

Fit:

- Strong for PCB response under product-level free drop.
- Useful for H1-17 and future PCB/package submodel validation.

Data status:

- Public PDF found.
- Raw histories not confirmed publicly.

Use:

- Digitize PCB displacement, strain, and acceleration curves when needed.

Not enough for final H1-12:

- It is free-drop/PCB-focused, not localized weight-through-block impact.

### 9. ANSYS LS-DYNA public drop example

Source:

- "ANSYS LS-DYNA Examples: Drop Test"
- URL: https://lsdyna.ansys.com/drop-test/

Fit:

- Good for solver adapter smoke testing.
- Weak as electronic-product physics validation.

Use:

- Verify LS-DYNA result ingestion, energy, reaction force, nodal histories, and
  file conversion.

Not enough for final H1-12:

- Generic drop example, not a laptop or H1-12 local impact test.

## Test Adoption Plan

### V0: Adapter smoke

Use:

- ANSYS LS-DYNA public drop example.

Purpose:

- Prove LS-DYNA result ingestion and CSV/TSV conversion path.
- Do not evaluate Lenovo pass/fail.

### V1: First public academic regression pack

Use:

- "Simulation and Verification of the Drop Test of 3C Products".

Purpose:

- Digitize acceleration and stress histories.
- Validate filtering, peak extraction, stress history shape, and orientation
  sensitivity.

Why first:

- It is public, LS-DYNA-based, and already includes experimental/simulation
  comparison.

Template command:

```powershell
python scripts\public_validation_pack.py `
  --write-template out\drop_study\public_validation\3c_products_lsdyna_drop_public_pdf `
  --case-id 3c_products_lsdyna_drop_public_pdf
```

After digitizing or obtaining the curves, validate the pack:

```powershell
python scripts\public_validation_pack.py `
  --manifest out\drop_study\public_validation\3c_products_lsdyna_drop_public_pdf\public_validation_pack.json `
  --output out\drop_study\public_validation\3c_products_lsdyna_drop_public_pdf\public_validation_report.json
```

The report schema is `lenovo_drop_public_validation_report_v1`. It always keeps
`final_h112_delivery_ready = false` because these are public analog cases, not
certified Lenovo/HWPA H1-12 evidence.

The Agent can ingest one or more validated public reports:

```powershell
python scripts\drop_agent_loop.py `
  --limit-h117 1 `
  --run-h112 `
  --public-validation-report-json out\drop_study\public_validation\3c_products_lsdyna_drop_public_pdf\public_validation_report.json `
  --output out\drop_study\agent_report_with_public_validation.json
```

In the Agent report, public literature evidence appears under
`public_validation_scope` and the readiness audit check
`public_analog_validation_evidence`. This check is intentionally non-blocking
and cannot make `final_delivery_ready` true.

### V2: H1-12 display/glass submodel validation

Use:

- Thin-glass ball drop paper.
- Mounted tempered-glass steel-ball impact paper.

Purpose:

- Validate display-glass deflection, strain, fracture-risk metric, and contact
  duration logic.

### V3: H1-12 local impulse / PCB transfer validation

Use:

- Portable electronic device Hopkinson-bar impact paper.
- PCB product-level free-drop paper.

Purpose:

- Validate force-pulse transfer, PCB strain, and component response trends.

### V4: Notebook/product-level request track

Use:

- Notebook whole-machine ball-drop/LCD damage paper.
- Notebook SSD drop-test paper.

Purpose:

- Request full paper, figures, raw curves, or author data.
- If obtained, promote to the strongest public non-Lenovo validation package.

## Delivery Rule

None of these public cases should close final H1-12 delivery readiness by
itself. They can increase confidence in submodels and workflows, but final
delivery still requires:

- Lenovo/HWPA H1-12 physical test data, or
- a dedicated LS-DYNA H1-12 reference model and histories, or
- a third-party lab baseline matching the PPT-defined H1-12 procedure.
