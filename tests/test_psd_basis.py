"""Mass/volume-basis PSD sampling (BACKLOG review_d6 / feature_inventory 2.3).

`basis="mass"` (= "volume" for a single density) means the spec describes the
r^3-weighted distribution: radii are sampled from g(r)/r^3 so the MASS-weighted
histogram of the output follows the spec g. V&V: the mass-weighted empirical
CDF matches the analytic spec CDF; the number basis is byte-for-byte unchanged.
"""
import numpy as np
import pytest

from simtalks.particle.psd import sample_radii, cdf


def _mass_weighted_cdf(r):
    """Empirical r^3-weighted CDF at the sorted sample points."""
    order = np.argsort(r)
    rs = r[order]
    w = rs ** 3
    return rs, np.cumsum(w) / w.sum()


def test_mass_basis_recovers_spec_cdf():
    """The r^3-weighted output distribution matches the spec (KS-style)."""
    spec = {"type": "lognormal", "median": 1e-3, "sigma_g": 1.4,
            "basis": "mass"}
    r = sample_radii(spec, 150_000, seed=0)
    rs, emp = _mass_weighted_cdf(r)
    ref = cdf(spec, rs)
    assert np.max(np.abs(emp - ref)) < 0.02


def test_mass_basis_recovers_spec_cdf_uniform():
    spec = {"type": "uniform", "r_min": 5e-4, "r_max": 2e-3, "basis": "volume"}
    r = sample_radii(spec, 150_000, seed=1)
    rs, emp = _mass_weighted_cdf(r)
    ref = cdf(spec, rs)
    assert np.max(np.abs(emp - ref)) < 0.02


def test_number_basis_byte_identical():
    """Default basis and explicit 'number' give the exact same samples, and
    match the historical (no-basis) spec — number path is untouched."""
    base = {"type": "lognormal", "median": 1e-3, "sigma_g": 1.5}
    a = sample_radii(base, 5000, seed=7)
    b = sample_radii({**base, "basis": "number"}, 5000, seed=7)
    assert np.array_equal(a, b)


def test_mass_basis_skews_number_smaller():
    """Mass basis puts the spec on the mass, so the NUMBER distribution holds
    more fines -> smaller mean radius than the same spec read number-basis."""
    base = {"type": "lognormal", "median": 1e-3, "sigma_g": 1.5}
    rn = sample_radii(base, 80_000, seed=3)
    rm = sample_radii({**base, "basis": "mass"}, 80_000, seed=3)
    assert rm.mean() < rn.mean()


def test_volume_equals_mass_basis():
    """Single density -> volume basis and mass basis are identical."""
    spec = {"type": "normal", "mean": 1e-3, "std": 2e-4,
            "r_min": 5e-4, "r_max": 1.5e-3}
    rm = sample_radii({**spec, "basis": "mass"}, 20_000, seed=5)
    rv = sample_radii({**spec, "basis": "volume"}, 20_000, seed=5)
    assert np.array_equal(rm, rv)


def test_mass_basis_too_wide_fails_loud():
    """An over-wide spec makes the r^3 reweight starve — fail loudly, not
    loop forever."""
    spec = {"type": "uniform", "r_min": 1e-5, "r_max": 1e-2, "basis": "mass"}
    with pytest.raises(ValueError, match="reweight|acceptance|wide"):
        sample_radii(spec, 1000, seed=0)


def test_bad_basis_rejected():
    with pytest.raises(ValueError, match="basis"):
        sample_radii({"type": "uniform", "r_min": 1e-3, "r_max": 2e-3,
                      "basis": "weird"}, 100, seed=0)
