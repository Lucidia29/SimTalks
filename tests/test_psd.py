"""Particle size distribution (PSD) + polydisperse generation tests.

  1. statistical recovery: empirical CDF of every sampler matches the
     analytic truncated CDF (Kolmogorov-Smirnov distance, n = 50k);
  2. bounds respected, sampling reproducible (same seed -> bitwise equal);
  3. loud failures: negligible truncation mass, jammed polydisperse packing;
  4. schema wiring: explicit radii / packed_bed size / injector size, and
     validation errors for ill-posed specs;
  5. runner integration: polydisperse injector and packed bed scenes build
     and run; per-particle masses are consistent with 4/3 pi rho r^3.

KS threshold: the 1% critical value for n = 50k is ~0.0073; rejection
sampling draws from the exact truncated law, so empirical distances land
well below 0.01. The 0.012 gate keeps seed-robust margin while still
failing on sampling-mechanism errors (clipping instead of rejecting, wrong
window). The KS oracle shares truncation_bounds and the parameter
transforms with the sampler, so a CONSISTENT misread of e.g. sigma_g would
pass it — the std pins below are derived independently (truncated-normal
moment formula, hand-written here) to close that hole.
"""

import math

import numpy as np
import pytest

from simtalks.particle.psd import sample_radii, truncation_bounds, cdf
from simtalks.particle.generate import pack_poly, packing_fraction, _mean_overlap_ratio
from simtalks.schema import Scene
from simtalks.forward import build, run

UNIFORM = {"type": "uniform", "r_min": 0.003, "r_max": 0.005}
NORMAL = {"type": "normal", "mean": 0.004, "std": 0.0004}
LOGNORMAL = {"type": "lognormal", "median": 0.004, "sigma_g": 1.2}


def _ks_distance(dist, n=50_000, seed=7):
    r = np.sort(sample_radii(dist, n, seed=seed))
    c = cdf(dist, r)
    hi = np.arange(1, n + 1) / n
    lo = np.arange(0, n) / n
    return float(np.max(np.maximum(np.abs(c - hi), np.abs(c - lo))))


# -- 1/2: statistical recovery, bounds, reproducibility ---------------------

@pytest.mark.parametrize("dist", [UNIFORM, NORMAL, LOGNORMAL],
                         ids=["uniform", "normal", "lognormal"])
def test_sampler_matches_analytic_cdf(dist):
    d = _ks_distance(dist)
    assert d < 0.012, f"KS distance {d:.4f} vs analytic truncated CDF"


@pytest.mark.parametrize("dist", [UNIFORM, NORMAL, LOGNORMAL],
                         ids=["uniform", "normal", "lognormal"])
def test_sampler_respects_bounds(dist):
    r = sample_radii(dist, 50_000, seed=11)
    lo, hi = truncation_bounds(dist)
    assert r.min() >= lo and r.max() <= hi
    assert (r > 0).all()


def test_sampler_moments_recovered():
    r = sample_radii(UNIFORM, 50_000, seed=3)
    assert abs(r.mean() - 0.004) < 4 * (0.002 / math.sqrt(12 * 50_000))
    r = sample_radii(NORMAL, 50_000, seed=3)        # symmetric truncation
    assert abs(r.mean() - 0.004) < 4 * 0.0004 / math.sqrt(50_000)
    r = sample_radii(LOGNORMAL, 50_000, seed=3)     # median is truncation-safe
    assert abs(np.median(r) - 0.004) / 0.004 < 0.01


def _truncated_normal_std_factor(z=3.0):
    """Std shrink factor of a normal truncated symmetrically at +-z sigma:
    Var = sigma^2 * (1 - 2 z pdf(z) / (Phi(z) - Phi(-z))). Independent
    derivation — deliberately NOT using psd.cdf/truncation_bounds, so a
    consistent parameter-transform misread in psd.py cannot also be here."""
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    mass = math.erf(z / math.sqrt(2.0))
    return math.sqrt(1.0 - 2.0 * z * pdf / mass)


def test_sampler_std_pins_transform_independent():
    f = _truncated_normal_std_factor()          # 0.98658 at z=3
    r = sample_radii(NORMAL, 50_000, seed=13)
    expect = 0.0004 * f
    assert abs(r.std() - expect) / expect < 0.015
    # lognormal: std of ln(r) pins sigma_g's SCALE (the ln-vs-log10 class of
    # mix-ups shifts this by 2.3x; the KS-vs-own-oracle test cannot see it)
    r = sample_radii(LOGNORMAL, 50_000, seed=13)
    expect = math.log(1.2) * f
    s_ln = float(np.log(r).std())
    assert abs(s_ln - expect) / expect < 0.015


def test_sampler_reproducible():
    a = sample_radii(LOGNORMAL, 1000, seed=42)
    b = sample_radii(LOGNORMAL, 1000, seed=42)
    c = sample_radii(LOGNORMAL, 1000, seed=43)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_fixed_distribution_degenerates():
    r = sample_radii({"type": "fixed", "radius": 0.002}, 100, seed=0)
    assert (r == 0.002).all()


# -- 3: loud failures --------------------------------------------------------

def test_sampler_rejects_empty_truncation_window():
    bad = {"type": "normal", "mean": 0.005, "std": 0.0001,
           "r_min": 0.006, "r_max": 0.007}
    with pytest.raises(ValueError, match="probability mass"):
        sample_radii(bad, 10, seed=0)


def test_pack_poly_jams_loudly():
    # demand phi = 0.72 — above random close packing, below the FCC bound,
    # so it passes the upfront check and must jam during growth
    rng = np.random.default_rng(5)
    radii = rng.uniform(0.003, 0.005, 150)
    vol = (4.0 / 3.0 * math.pi * radii ** 3).sum()
    edge = (vol / 0.72) ** (1.0 / 3.0)
    with pytest.raises(RuntimeError, match="jammed"):
        pack_poly(radii, (0, 0, 0), (edge, edge, edge), seed=1)


def test_pack_poly_rejects_impossible_phi():
    radii = np.full(100, 0.01)
    with pytest.raises(ValueError, match="0.74"):
        pack_poly(radii, (0, 0, 0), (0.05, 0.05, 0.05), seed=0)


def test_pack_poly_rejects_oversize_sphere():
    # diameter 0.01 > region edge 0.008: must refuse, not clip through walls
    with pytest.raises(ValueError, match="does not fit"):
        pack_poly([0.005], (0, 0, 0), (0.1, 0.1, 0.008), seed=0)


# -- pack_poly honors prescribed radii ---------------------------------------

def test_pack_poly_honors_radii():
    rng = np.random.default_rng(9)
    radii = rng.uniform(0.003, 0.005, 400)
    vol = (4.0 / 3.0 * math.pi * radii ** 3).sum()
    edge = (vol / 0.45) ** (1.0 / 3.0)          # demand phi = 0.45
    lo, hi = (0, 0, 0), (edge, edge, edge)
    x = pack_poly(radii, lo, hi, seed=2)
    assert x.shape == (400, 3)
    assert np.isfinite(x).all()
    assert (x >= np.asarray(lo) + radii[:, None] * 0.999).all()
    assert (x <= np.asarray(hi) - radii[:, None] * 0.999).all()
    ov = _mean_overlap_ratio(x.astype(np.float64), radii, np.asarray(lo, float),
                             np.asarray(hi, float))
    assert ov <= 0.02, f"mean overlap ratio {ov:.4f} above packer tolerance"
    phi = packing_fraction(x, radii, lo, hi)
    assert 0.33 <= phi <= 0.57, f"interior phi {phi:.3f} far from demanded 0.45"


# -- 4: schema wiring + validation errors ------------------------------------

def _scene(particles, **solver_over):
    solver = {"duration": 0.02, "dt": "auto", "device": "cpu"}
    solver.update(solver_over)
    return {
        "description": "psd test scene",
        "materials": [{"name": "glass", "density": 2500.0, "kn": 1e4,
                       "cn": 0.4, "friction": 0.3}],
        "domain": {"lo": [0, 0, 0], "hi": [0.3, 0.6, 0.3],
                   "wall_material": "glass",
                   "open_faces": [False] * 6},   # closed box: settle tests
        "particles": particles,
        "solver": solver,
        "output": {"directory": "out/psd_test", "frame_interval": 0.0},
    }


def test_schema_validation_errors():
    cases = [
        ({"kind": "explicit", "material": "glass", "radius": 0.004,
          "radii": [0.004], "positions": [[0.1, 0.1, 0.1]]}, "exactly one"),
        ({"kind": "explicit", "material": "glass",
          "positions": [[0.1, 0.1, 0.1]]}, "exactly one"),
        ({"kind": "explicit", "material": "glass", "radii": [0.004, 0.005],
          "positions": [[0.1, 0.1, 0.1]]}, "radii length"),
        ({"kind": "injector", "material": "glass", "count": 10,
          "center": [0.15, 0.5, 0.15], "disk_radius": 0.05, "rate": 100.0},
         "exactly one"),
        ({"kind": "injector", "material": "glass", "radius": 0.004,
          "size": {"type": "fixed", "radius": 0.004}, "count": 10,
          "center": [0.15, 0.5, 0.15], "disk_radius": 0.05, "rate": 100.0},
         "exactly one"),
        ({"kind": "injector", "material": "glass",
          "size": {"type": "lognormal", "median": 0.01, "sigma_g": 1.3},
          "count": 10, "center": [0.15, 0.5, 0.15], "disk_radius": 0.04,
          "rate": 100.0}, "2.5"),     # r_max = 0.022 -> needs disk >= 0.055
        ({"kind": "packed_bed", "material": "glass", "count": 10,
          "region_lo": [0, 0, 0], "region_hi": [0.1, 0.1, 0.1],
          "target_phi": 0.5,
          "size": {"type": "fixed", "radius": 0.004}}, "target_phi"),
    ]
    for particles, msg in cases:
        with pytest.raises(Exception, match=msg):
            Scene.model_validate(_scene([particles]))


def test_schema_size_distribution_errors():
    bad_sizes = [
        ({"type": "uniform", "r_min": 0.005, "r_max": 0.003}, "r_max"),
        ({"type": "normal", "mean": 0.001, "std": 0.001}, "r_min"),
        ({"type": "lognormal", "median": 0.004, "sigma_g": 1.0}, "sigma_g"),
    ]
    for size, msg in bad_sizes:
        src = {"kind": "injector", "material": "glass", "size": size,
               "count": 10, "center": [0.15, 0.5, 0.15],
               "disk_radius": 0.06, "rate": 100.0}
        with pytest.raises(Exception, match=msg):
            Scene.model_validate(_scene([src]))


def test_scene_round_trip_idempotent():
    """validate(dump(x)) must stay valid — agents archive scenes via
    model_dump and resubmit them through validate_scene/run_scene."""
    bed = {"kind": "packed_bed", "material": "glass", "count": 20,
           "region_lo": [0.05, 0.05, 0.05], "region_hi": [0.15, 0.15, 0.15],
           "size": {"type": "uniform", "r_min": 0.003, "r_max": 0.005},
           "seed": 1}
    inj = {"kind": "injector", "material": "glass",
           "size": {"type": "lognormal", "median": 0.004, "sigma_g": 1.15},
           "count": 10, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "rate": 100.0}
    sc = Scene.model_validate(_scene([bed, inj]))
    Scene.model_validate(sc.model_dump())
    Scene.model_validate_json(sc.model_dump_json())


def test_json_schema_encodes_exclusivity():
    from simtalks.schema import json_schema
    defs = json_schema()["$defs"]
    assert "oneOf" in defs["ExplicitParticles"]
    # injector has TWO exactly-one-of constraints (radius/size, rate/mass_rate)
    inj_constraints = defs["PourInjector"]["allOf"]
    assert sum("oneOf" in c for c in inj_constraints) == 2
    assert "not" in defs["PackedBed"]


def test_k_slots_sized_from_psd_spread():
    mono = {"kind": "explicit", "material": "glass", "radius": 0.004,
            "positions": [[0.1, 0.1, 0.1]]}
    sim, _ = build(Scene.model_validate(_scene([mono])))
    assert sim.k_slots == 16                    # monodisperse path unchanged
    poly = {"kind": "explicit", "material": "glass",
            "radii": [0.003, 0.006],            # ratio 2 -> ~32+4 slots
            "positions": [[0.05, 0.1, 0.05], [0.2, 0.1, 0.2]]}
    sim, _ = build(Scene.model_validate(_scene([poly])))
    assert 16 < sim.k_slots <= 64
    assert sim._build_warnings == []
    wide = {"kind": "explicit", "material": "glass",
            "radii": [0.002, 0.01],             # ratio 5 -> capped at 64
            "positions": [[0.05, 0.1, 0.05], [0.2, 0.1, 0.2]]}
    sim, _ = build(Scene.model_validate(_scene([wide])))
    assert sim.k_slots == 64
    assert any("capped" in w for w in sim._build_warnings)


def test_injector_radii_use_independent_stream():
    """Radii must not be drawn from the same raw default_rng(seed) stream
    that DiskInjector consumes for spawn-site permutation/jitter."""
    size = {"type": "uniform", "r_min": 0.003, "r_max": 0.005}
    src = {"kind": "injector", "material": "glass", "size": size,
           "count": 50, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "rate": 100.0, "seed": 0}
    sim, _ = build(Scene.model_validate(_scene([src])))
    r_built = sim.radius.numpy()[:50].astype(np.float64)
    raw_stream = sample_radii(size, 50, rng=np.random.default_rng(0))
    assert not np.allclose(r_built, raw_stream, rtol=1e-5), (
        "injector radii reuse the placement RNG stream")
    sim2, _ = build(Scene.model_validate(_scene([src])))
    np.testing.assert_array_equal(r_built, sim2.radius.numpy()[:50])


def test_explicit_radii_wiring():
    radii = [0.004, 0.006, 0.008]
    src = {"kind": "explicit", "material": "glass", "radii": radii,
           "positions": [[0.05, 0.05, 0.05], [0.15, 0.05, 0.15],
                         [0.25, 0.05, 0.25]]}
    sim, _ = build(Scene.model_validate(_scene([src])))
    r = sim.radius.numpy()
    m = sim.mass.numpy()
    np.testing.assert_allclose(r, radii, rtol=1e-6)
    expect_m = 4.0 / 3.0 * math.pi * np.asarray(radii) ** 3 * 2500.0
    np.testing.assert_allclose(m, expect_m, rtol=1e-5)


# -- 5: runner integration ----------------------------------------------------

def test_runner_polydisperse_injector_end_to_end():
    src = {"kind": "injector", "material": "glass",
           "size": {"type": "lognormal", "median": 0.004, "sigma_g": 1.15},
           "count": 120, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "speed": 1.0, "rate": 800.0, "seed": 7}
    scene = Scene.model_validate(_scene([src], duration=0.4))
    rep, sim = run(scene, return_sim=True)
    assert rep["final"]["finite"]
    assert rep["n_active"] >= 60
    from simtalks.particle.engine import INACTIVE
    mask = (sim.flags.numpy() & INACTIVE) == 0
    r_act = sim.radius.numpy()[mask]
    lo, hi = truncation_bounds(src["size"])
    assert r_act.std() > 0.05 * r_act.mean(), "stream is not polydisperse"
    assert r_act.min() >= lo * 0.999 and r_act.max() <= hi * 1.001
    expect_m = 4.0 / 3.0 * math.pi * sim.radius.numpy() ** 3 * 2500.0
    np.testing.assert_allclose(sim.mass.numpy(), expect_m, rtol=1e-5)


def test_runner_packed_bed_with_size():
    rng_check = {"type": "uniform", "r_min": 0.003, "r_max": 0.005}
    # 250 spheres at phi ~ 0.4 in a cube sized from the distribution mean
    vol = 250 * 4.0 / 3.0 * math.pi * 0.004 ** 3
    edge = (vol / 0.4) ** (1.0 / 3.0)
    src = {"kind": "packed_bed", "material": "glass", "count": 250,
           "region_lo": [0, 0, 0], "region_hi": [edge, edge, edge],
           "size": rng_check, "seed": 4}
    scene = _scene([src])
    scene["domain"]["hi"] = [edge, edge, edge]
    sim, _ = build(Scene.model_validate(scene))
    r = sim.radius.numpy()
    assert len(r) == 250
    assert r.std() > 0.02 * r.mean()
    assert r.min() >= 0.003 * 0.999 and r.max() <= 0.005 * 1.001
    x = sim.x.numpy().astype(np.float64)
    ov = _mean_overlap_ratio(x, r.astype(np.float64),
                             np.zeros(3), np.full(3, edge))
    assert ov <= 0.02


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
