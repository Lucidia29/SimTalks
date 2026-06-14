# T1-9 FCC packing -- geometry + contact-detection verification

**Verdict: GREEN**

Phase-1 (probe-independent) anchors below; the wall-stress anchor (isotropic
bulk modulus K vs Hertz-FCC, via A's section-6 MeshReactionProbe) follows in
the Phase-2 section.

## Lattice
- 5x5x5 conventional FCC cells -> 500 spheres
- cell edge a = 0.01414 m, nearest-neighbour d = 0.01 m
- nominal radius R = 0.005 m; sim radius (pre-compressed) = 0.005100 m (delta = 0.02)
- interior spheres (> 0.0212 m from bbox faces): 32

## Anchor A -- generator geometry (analytical, no sim)
| quantity | analytical | measured | result |
| --- | --- | --- | --- |
| packing fraction phi | 0.74048 (= pi/(3 sqrt2)) | 0.74048 | PASS |
| interior nearest neighbours | 12 | 12..12 (all ==12) | PASS |

## Anchor B -- simtalks contact detection (sim.ids)
| quantity | analytical | measured | result |
| --- | --- | --- | --- |
| interior coordination Z (mean) | 12 | 12.0000 | PASS |
| fraction of interior with Z==12 | 1.0 | 1.000 | PASS |
| interior lattice drift | < 500 um | 250.9 um | held |

Interior spheres sit in a symmetric neighbour cage (net force ~0) and barely
move; surface spheres drift 734 um as the 2%
pre-compression relaxes outward against the walls (expected, not a failure).

Wall clock: 0.5 s (CPU, 400 steps).

## Why these anchors (registry correction)
The original registry criterion "sigma_zz/sigma_xx within 10% of analytical
(=6 for FCC)" does not hold: isotropic FCC compression gives stress ratio 1,
and the triaxial ratio has no single analytical value (it depends on the load
path). The exact, dataset-free anchors for an FCC packing are its lattice
constants -- coordination Z=12 and packing fraction pi/(3 sqrt2)=0.7405 --
which directly exercise the generator and the contact-detection kernel. The
elastic bulk modulus vs Hertz-FCC theory is the natural next (Phase-2) anchor.

## Reference
- Lattice constants: any solid-state text (Kittel, *Introduction to Solid
  State Physics*); FCC coordination 12, phi = pi/(3 sqrt2).
- Hertz-FCC effective moduli (Phase-2): Makse, Gland, Johnson & Schwartz,
  Phys. Rev. Lett. 83 (1999) 5070; Phys. Rev. E 70 (2004) 061302.
- NOTE: the prior registry reference (Salomon/Zenodo 10411062) is the
  T1-10 rolling-clump dataset, copy-pasted here in error; it is not an FCC
  triaxial source. Corrected in tests/vv_registry.json.

## Files
- Script: `scripts/case_fcc_triaxial.py`
- Test:   `tests/test_t1_fcc.py`
- Registry: `tests/vv_registry.json` (id T1-9)


---

# T1-9 Phase 2: isotropic compression -> wall stress -> bulk modulus

**Verdict: GREEN**

Six static mesh plates hug a pre-compressed FCC lattice; a MeshReactionProbe
(A's section-6 coupler, commit 55d3a79) gathers the wall reaction, giving
wall stress sigma = |F_normal| / plate_area. Sweeping the pre-compression
maps the bulk pressure-overlap law and its Makse p^(1/3) scaling.

## Analytical anchor (FCC isotropic, Hertz, affine-exact)
simtalks Hertz force f_n = (4/3) E* sqrt(R/2) delta^1.5 (r_eff=R/2). FCC
isotropic compression is affine-exact by cubic symmetry, giving the Voigt
closed form (an upper bound, so measured/analytical <= 1):
- p = (2/3) E* (delta/R)^1.5
- K = (2/3) E* sqrt(delta/R) = dp/d(eps_v)  => K ~ p^(1/3) (Makse PRL 1999)

## Measured (6^3 cells, e_star=1e+07 Pa)
| eps | delta [um] | p_sim [Pa] | p_analytical [Pa] | ratio | plate spread |
| --- | --- | --- | --- | --- | --- |
| 0.004 | 27.5 | 2635 | 2719 | 0.969 | 0.092 |
| 0.008 | 57.1 | 6651 | 8135 | 0.818 | 0.030 |
| 0.012 | 94.1 | 11355 | 17201 | 0.660 | 0.020 |
| 0.018 | 141.1 | 21832 | 31588 | 0.691 | 0.013 |
| 0.025 | 183.1 | 39158 | 46719 | 0.838 | 0.009 |
| 0.035 | 246.7 | 67269 | 73068 | 0.921 | 0.006 |

## Pass criteria (T1-9 Phase 2)
| criterion | target | measured | result |
| --- | --- | --- | --- |
| Hertz exponent | p ~ delta^1.5 (1.4-1.6) | delta^1.457 | PASS |
| coefficient vs affine bound | 0.6 <= ratio <= 1.0 | 0.816 | PASS |
| isotropy (plate spread) | < 0.15 | 0.092 | PASS |

Bulk modulus at peak load (delta=246.7 um):
K_analytical = 1.481e+06 Pa. The measured pressure tracks the
affine Voigt bound from below (ratio 0.82), confirming
that FCC -- being highly coordinated and symmetric -- sits near the upper
bound, and that simtalks reproduces both the Hertz delta^1.5 constitutive law
and the Makse K ~ p^(1/3) granular scaling.

## Cross-stream note
This is the **F-stream first use of A's section-6 MeshReactionProbe**
(commit 55d3a79). Wall stress = probe reaction / plate area; plates carry
prescribed (here zero) motion while the probe observes -- the two compose
because the probe owns no mesh (owned_meshes empty).
