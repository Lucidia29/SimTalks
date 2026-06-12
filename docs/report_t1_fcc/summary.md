# T1-9 FCC packing -- geometry + contact-detection verification

**Verdict: GREEN**

Phase-1 (probe-independent) anchors. Wall-stress anchors (isotropic bulk
modulus K vs Hertz-FCC, triaxial peak/dilatancy) are Phase-2, pending the
§6 MeshReactionProbe coupler reaching git (see ISSUES I-6).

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

## Anchor B -- demcore contact detection (sim.ids)
| quantity | analytical | measured | result |
| --- | --- | --- | --- |
| interior coordination Z (mean) | 12 | 12.0000 | PASS |
| fraction of interior with Z==12 | 1.0 | 1.000 | PASS |
| interior lattice drift | < 500 um | 250.9 um | held |

Interior spheres sit in a symmetric neighbour cage (net force ~0) and barely
move; surface spheres drift 734 um as the 2%
pre-compression relaxes outward against the walls (expected, not a failure).

Wall clock: 0.4 s (CPU, 400 steps).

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
