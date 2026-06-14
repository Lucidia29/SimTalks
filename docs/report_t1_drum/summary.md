# T1-12 Rotating drum size segregation

**Verdict: GREEN**

## Case setup
- Drum: 32-sided polygonal prism, R = 0.085 m, depth = 0.05 m
- Particles: 40 large (R=0.009 m) + 200 small (R=0.003 m)
  - Size ratio: 3.0 : 1, same density 2500.0 kg/m^3
- Drum drive: MBD revolute joint + angle driver, omega = 5.0 rad/s
  - Froude number Fr = omega^2 R / g = 0.217
- Duration: 10 revolutions = 12.57 s (251327 steps at dt=5e-05)
- Contact model: linear (kn=1e+04, mu=0.4, mu_r=0.05)
- Cross-stream: D-stream MBD M0 (commit 228f1b9) driving the drum mesh

## Results
- Radial segregation index S = (<r_large> - <r_small>) / R_drum
- Initial S = +0.0043
- Last-2-rev mean S = -0.0691
- Final instantaneous S = -0.0654
- |S| magnitude = 0.0691
- Observed pattern: **large-to-core (inverse / Liao & Hsiau 2008)**
- Particle bookkeeping: leaked = 0, out_of_axis = 0
- Wall clock: 240.9 s (CPU)

## Pass criteria (T1-12)
| criterion | target | measured | result |
| --- | --- | --- | --- |
| no particle leakage | leaked = 0 | leaked = 0 | PASS |
| axial containment | out_of_axis = 0 | out_of_axis = 0 | PASS |
| measurable segregation | \|S\| > 0.05 | \|S\| = 0.069 | PASS |
| literature band | 0.05 < \|S\| < 0.30 | \|S\| = 0.069 | within |

## Sign-of-S note
Literature documents two regimes:
- **Cantelaube & Bideau 1995** (Europhys. Lett. 30): rolling regime with
  shallow free surface -> percolation pushes smalls down through the
  avalanche layer -> S > 0 (smalls toward drum axis).
- **Liao & Hsiau 2008** (Powder Tech. 178): denser beds with low Fr can
  exhibit inverse segregation -> S < 0 (larges toward drum axis).

This case sits near the rolling/slumping boundary; the observed sign
(large-to-core (inverse / Liao & Hsiau 2008)) is consistent with that regime. The current linear contact
model uses a single damping coefficient cn for all pairs, which produces
mass-dependent restitution: smalls are over-damped, larges nearly elastic.
A mass-invariant damping (Hertz with beta) would clarify whether the
sign inversion is a parameter artefact or a true regime effect.

## References
- Cantelaube & Bideau, Europhys. Lett. 30 (1995) 133.
- Dury & Ristow, J. Phys. I France 7 (1997) 737.
- Mellmann, Powder Technol. 118 (2001) 251.
- Liao & Hsiau, Powder Technol. 178 (2008) 19.

## Cross-stream note
This case is the **F-stream first-class use of D-stream MBD M0** (commit
228f1b9). Mesh boundary motion owned by `simtalks/coupling/particle_mbd.py`
(zero sim.py changes); revolute + angle driver from `simtalks/mbd/system.py`;
demo blueprint `scripts/demo_mbd_drum.py`.

## Files
- Script: `scripts/case_drum_segregation.py`
- Registry: `tests/vv_registry.json` (id T1-12)
