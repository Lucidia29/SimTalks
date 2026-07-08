# Lenovo AI CAE Drop-Study Requirements

Source: `assets/2025 联想AI需求文档.pptx`, inspected 2026-07-08.

## 1. What The PPT Actually Asks For

The CAE-related item is not a generic solver request. It is an automation
request around important standard tests:

> Important test items should be simulated automatically according to the test
> method and requirements, then the system should return the test result and
> optimization suggestions.

The two provided reference tests are:

- `H1-12 Weight Drop Test`
- `H1-17 Bare System Drop Test`

The later pages are design-rule references for IO placement, LCD light leakage,
and OLED panel stack-up. These are not solver physics by themselves, but they
define geometry checks and likely optimization suggestions after a failed drop
or weight-drop result.

## 2. H1-12 Weight Drop Test

Scope:

- Covers all LCD, battery, and structural vendor locations.
- Test points must be confirmed with Lenovo HWPA.

Procedure extracted from the PPT image:

1. Place the UUT on a flat hard surface such as steel or stone.
2. Put a hard block of `100 x 50 x 20 mm` on top of the UUT, aligned to the
   front edge. Tape is recommended to prevent block motion.
3. Drop a `2.5 kg` weight, for example a steel ball, onto the center of the
   block from `25 cm`.
4. Check cracks outside the cover.
5. Open the LCD, power on, and check LCD glass cracking and normal display.
6. Move the hard block to the rear edge.
7. Repeat steps 3 to 5.
8. Turn the UUT upside down.
9. Repeat steps 2 to 7.

Acceptance criteria:

- No glass crack.
- No cover crack.
- No malfunction, for example LCD line defect.
- Slight deformation of the metal cover is accepted.
- No mark on battery structure.

Simulation implication:

- This is a localized impact transfer problem, not only a free-fall problem.
- The minimum physical abstraction needs a rigid or deformable hard block, a
  dropped mass/impactor, contact force time history, and response probes at
  LCD/battery/structural vendor regions.

## 3. H1-17 Bare System Drop Test

Scope:

- Covers all main commodities.
- Convertible products must cover user scenarios such as stand, tent, and
  tablet modes.
- Test modes should be confirmed with Lenovo HWPA.

Modes:

- Mode 1: Power on and run burn-in program with LCD open to 90 degrees.
  `75 mm` free drop on wood surface, one drop on bottom side.
- Mode 2: Power off with LCD closed. `15 cm` free fall on concrete floor with
  vinyl carpet. Repeat 10 cycles at 4 sides in X/Y directions.
- Mode 3: Power off with LCD closed. `30 cm` free drop on wood surface, one
  drop for each of 6 faces.
- Mode 4: Power off with LCD closed. `45 cm` free drop on wood surface, one
  drop for each of 6 faces and 4 corners. The PPT labels this as for reference.

Drop sequence:

- Bottom, top, right, left, front, rear, right-rear, left-rear, right-front,
  left-front corners.

Drop floor material:

- At least `30 mm` thick lauan wood surface or equivalent material.
- The wood plate must be placed on a flat floor without movement during drop
  test.

TCO requirement:

- Power off with LCD closed.
- `45 cm` free drop on steel plate.
- One drop for each corner, 8 corners total.
- Convertible products should cover stand, tent, and tablet mode.

Acceptance criteria:

- During test, no shutdown or abnormal phenomenon.
- No major damage preventing standard usage, such as opening/closing notebook
  display, critical buttons, or non-functional display.
- No case or display cracking or sharp points from failures that could injure
  a user.
- No electrical component failures or access that could create user safety
  issues.

Simulation implication:

- The automation layer must generate multiple orientations and surfaces from a
  test standard, not just run one hand-built model.
- The engineering result cannot be a raw stress plot only. It needs pass/fail
  indicators tied to probes: cover crack risk, glass crack risk, battery mark
  risk, display/hinge functional risk, and sharp-edge/safety risk.

## 4. Design-Rule Inputs From The PPT

IO placement:

- Keep more than `1 mm` gap for each plug, including Kensington lock.
- Avoid interference between plug and desk surface.
- DC-IN and other IO plug to C/D cover gap should be `0.3-0.5 mm`.

LCD light leakage:

- If adhesive fixes panel with A cover, adhesive should be on the panel metal
  frame.
- Adhesive width: normal panel `8-10 mm`; OLED `>= 3 mm`.
- If hooks fix LCD, hook gap should be `0.10-0.20 mm`.
- Support-rib gap should be `>= 0.30 mm`.
- Hook pitch should be `<= 50 mm`; top-side mating overlap `>= 0.8 mm`.

OLED panel guide:

- NB mode: easy-release tape fixes left/right with A cover.
- Tablet mode: tape around touch glass.
- A cover: `0.8 mm` Al or `0.8 mm` Mg Al (AZ91D).
- B glass: `0.4 mm` OGM (Corning GG3).
- D dimension: adhesive to OLED edge distance `>= 3 mm` on left/top/right,
  and `>= 6 mm` on bottom.
- OLED back side should have `0.3 mm` sponge protection.
- Add `0.3 mm` sponge on OLED edge area if weight drop test fails.

## 5. Product Boundary

The minimum viable Lenovo deliverable must include:

1. A standard-test parser/generator for H1-12 and H1-17 cases.
2. A drop/impact solver path with rigid plane and localized weight-drop contact.
3. A result postprocessor that reports time histories and pass/fail risk
   proxies instead of only field data.
4. An Agent loop that can generate cases, run them, inspect energy/contact
   history, and suggest geometry/material/design-rule changes.

The first implementation step in this repository is intentionally narrower:

- `DropStudy` v0: rigid-plane impact over `FemSolid`, with drop-height to
  impact-velocity conversion, contact force history, penetration history,
  stress history, and acceleration history.

This is a stepping stone, not the final Lenovo delivery. The final objective
requires H1-12 localized weight impact, H1-17 orientation/cycle generation,
and a review gate against the PPT requirements.
