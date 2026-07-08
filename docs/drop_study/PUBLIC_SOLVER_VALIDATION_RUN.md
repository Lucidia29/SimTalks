# Public Solver Validation Run

Date: 2026-07-08

## Purpose

Validate the current SimTalks DropStudy solver against public cases with
published numerical results.  This is a public analog validation, not Lenovo
H1-12/H1-17 certification evidence.

## Selection Rule

A public case is accepted as an executable validation case only if it exposes:

- geometry or enough dimensions to build an equivalent model,
- mass/material/drop-height/contact-surface information,
- published numerical response values, not only screenshots,
- response metrics compatible with the current DropStudy v0 solver.

## Executed Case Set

Primary source:

- Tempelman, Dwaikat and Spitas, "Experimental and Analytical Study of
  Free-Fall Drop Impact Testing of Portable Products", Experimental Mechanics
  52, 1385-1395, 2012, DOI `10.1007/s11340-011-9584-y`.

Executed cases:

- `spitas_geometry1_angle_15`
- `spitas_geometry1_angle_20`
- `spitas_geometry1_angle_25`
- `spitas_geometry1_angle_30`
- `spitas_geometry1_angle_35`

Why selected:

- Open-access article.
- Publishes ABS box dimensions `289 x 101 x 21 mm`, mass `165 g`, material
  data, drop height `0.894 m`, Shore-40 rubber mat, contact time, rebound ratio,
  and peak acceleration table.
- The five contact angles provide angle-dependent validation, which is more
  relevant than SDOF for edge/corner-like portable-product drops.

## Results

Output directory:

- `out/drop_study/public_solver_validation`

Artifacts:

- `public_drop_solver_validation.json`
- `public_drop_solver_validation.md`
- `public_drop_solver_validation.pdf`
- `figures/spitas_geometry1_peak_acceleration_comparison.png`
- `figures/spitas_geometry1_acceleration_histories.png`

Summary:

- X MAPE: `32.7%`
- Y MAPE: `31.4%`
- XY resultant MAPE: `32.0%`
- Contact-duration MAPE: `8.2%`
- Worst XY resultant error: `39.4%`

Engineering interpretation:

- Contact-duration agreement is acceptable for a first public validation loop.
- Peak acceleration under-prediction shows that the current equivalent solid
  model and linear penalty rubber-mat contact are not enough for high-accuracy
  product drop prediction.
- The next solver loop should add hollow shell/solid assembly modeling,
  calibrated rubber contact/material behavior, and accelerometer-point output.

## Screened But Not Used as Quantitative Error Baselines

### CD938 LS-DYNA 3C product drop

Source:

- "Simulation and Verification of the Drop Test of 3C Products", 8th
  International LS-DYNA Users Conference, public PDF on Dynalook.

Reason not used as primary error baseline:

- It reports useful values such as experimental `199.8 g`, LS-DYNA `232.8 g`,
  and BOSS stress around `32.7 MPa`.
- The phone top-housing CAD/mesh geometry and connection details are not
  public enough for faithful reproduction in SimTalks v0.

Use:

- Keep as a reference-only product-level LS-DYNA sanity check.
- Upgrade to executable validation only if a surrogate geometry with equivalent
  topology is defined and the claim is explicitly marked semi-quantitative.

### iPad Air protection concept

Source:

- Hughes et al., "Transferring momentum: Novel drop protection concept for
  mobile devices", International Journal of Impact Engineering, 2018.

Reason not used as primary error baseline:

- It exposes strong peak-acceleration comparison data, but not enough full
  geometry/material details for reproduction.

Use:

- Reference-only target for future protected-device validation.

### Cellular phone impact analysis

Source:

- Liu and Li, "Impact Analysis of a Cellular Phone", ANSA and META conference
  public PDF.

Reason not used as primary error baseline:

- It reports product-level LS-DYNA workflow and component acceleration values,
  but the detailed phone assembly is not public.

Use:

- Reference-only evidence that product-grade phone drop validation requires
  detailed assemblies, contact pairs, viscoelastic pads, and component outputs.
