"""Particle size distributions (PSD): seeded, reproducible radius sampling.

Number-based distributions (each sample is one particle's radius):
  fixed     -- every particle gets the same radius;
  uniform   -- uniform on [r_min, r_max];
  normal    -- N(mean, std) truncated to [r_min, r_max], default mean +- 3*std;
  lognormal -- ln r ~ N(ln median, ln sigma_g) truncated to [r_min, r_max],
               default median / sigma_g^3 .. median * sigma_g^3
               (sigma_g = geometric standard deviation).

Truncation is by rejection (resampling), never clipping: clipping piles
probability mass into spikes at the bounds and biases the moments. The
probability mass inside [r_min, r_max] is computed analytically first (erf)
and sampling refuses to run when that mass is negligible, so a mis-specified
spec fails loudly instead of looping forever.

Basis (`basis` field, default "number"): "number" samples the spec directly;
"mass"/"volume" treat the spec as the r^3-weighted distribution — radii are
sampled from g(r)/r^3 so the output's mass (= volume, single density)
distribution follows the spec. Distribution theory is standard statistics;
lognormal PSD for granular media and the r^3 number<->mass basis conversion are
textbook practice (e.g. Allen, "Particle Size Measurement"; Hatch-Choate).
provenance: see docs/provenance_register.md #16.
"""

import math

import numpy as np

# refuse rejection sampling when the truncation window keeps less than this
# probability mass (would mean >1000 draws per accepted sample)
MIN_ACCEPT_MASS = 1e-3


def _get(dist, key, default=None):
    """Field access for either a dict spec or a pydantic model."""
    if isinstance(dist, dict):
        return dist.get(key, default)
    val = getattr(dist, key, default)
    return default if val is None else val


def _dist_type(dist):
    t = _get(dist, "type")
    if t is None:
        raise ValueError("size distribution needs a 'type' field")
    return t


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def truncation_bounds(dist):
    """Effective [r_min, r_max] of a distribution spec, defaults applied.
    Used by schema validation (injector disk capacity) and by samplers."""
    t = _dist_type(dist)
    if t == "fixed":
        r = float(_get(dist, "radius"))
        return r, r
    if t == "uniform":
        return float(_get(dist, "r_min")), float(_get(dist, "r_max"))
    if t == "normal":
        mean, std = float(_get(dist, "mean")), float(_get(dist, "std"))
        lo = float(_get(dist, "r_min", mean - 3.0 * std))
        hi = float(_get(dist, "r_max", mean + 3.0 * std))
        return lo, hi
    if t == "lognormal":
        med = float(_get(dist, "median"))
        sg = float(_get(dist, "sigma_g"))
        lo = float(_get(dist, "r_min", med / sg ** 3))
        hi = float(_get(dist, "r_max", med * sg ** 3))
        return lo, hi
    raise ValueError(f"unknown size distribution type '{t}'")


def _rejection_sample(draw, in_window_mass, count, rng):
    """Accumulate accepted draws until `count`; mass-aware batch sizing.
    Batches are capped so a low-acceptance window with a large count cannot
    demand one multi-GB allocation (the loop just runs more rounds)."""
    out = np.empty(0, dtype=np.float64)
    while len(out) < count:
        need = count - len(out)
        batch = min(int(need / in_window_mass * 1.2) + 16, 1 << 24)
        out = np.concatenate([out, draw(rng, batch)])
    return out[:count]


def _mass_basis_window_mass(t, dist, lo, hi):
    """Number-basis probability mass inside [lo, hi] for type `t` (no basis)."""
    if t == "uniform":
        return 1.0
    if t == "normal":
        mean, std = float(_get(dist, "mean")), float(_get(dist, "std"))
        return _normal_cdf((hi - mean) / std) - _normal_cdf((lo - mean) / std)
    if t == "lognormal":
        med, sg = float(_get(dist, "median")), float(_get(dist, "sigma_g"))
        mu, s = math.log(med), math.log(sg)
        if s <= 0:
            raise ValueError("lognormal sigma_g must exceed 1")
        return (_normal_cdf((math.log(hi) - mu) / s)
                - _normal_cdf((math.log(lo) - mu) / s))
    raise ValueError(f"unknown size distribution type '{t}'")   # pragma: no cover


def _mass_basis_draw(t, dist, lo, hi):
    """A number-basis, in-window draw(rng, m) -> radii, for type `t`."""
    if t == "uniform":
        return lambda g, m: g.uniform(lo, hi, m)
    if t == "normal":
        mean, std = float(_get(dist, "mean")), float(_get(dist, "std"))

        def draw(g, m):
            d = g.normal(mean, std, m)
            return d[(d >= lo) & (d <= hi)]
        return draw
    med, sg = float(_get(dist, "median")), float(_get(dist, "sigma_g"))
    mu, s = math.log(med), math.log(sg)
    llo, lhi = math.log(lo), math.log(hi)

    def draw(g, m):
        d = g.normal(mu, s, m)
        return np.exp(d[(d >= llo) & (d <= lhi)])
    return draw


def _sample_mass_basis(dist, t, lo, hi, count, rng):
    """Sample radii whose r^3-weighted (mass/volume) distribution follows the
    spec g. Draw number-basis g in [lo, hi], then accept each r with
    probability (lo/r)^3: the accepted number density is g(r)/r^3, so the mass
    density is g(r). Loud failure if the r^3 reweight makes acceptance tiny."""
    window = _mass_basis_window_mass(t, dist, lo, hi)
    if window < MIN_ACCEPT_MASS:
        raise ValueError(f"{t} keeps only {window:.2e} probability mass inside "
                         f"[{lo:.4g}, {hi:.4g}] — widen the bounds")
    base = _mass_basis_draw(t, dist, lo, hi)
    # pilot (deterministic in the rng stream) estimates the r^3 acceptance so
    # batch sizing is right and an over-wide spec fails loudly, not slowly
    pilot = base(rng, 1 << 14)
    if len(pilot) == 0:
        raise ValueError(f"{t}: empty in-window draw, check the bounds")
    a3 = float(np.mean(np.minimum((lo / pilot) ** 3, 1.0)))
    eff = window * a3
    if eff < MIN_ACCEPT_MASS:
        raise ValueError(
            f"mass-basis {t} keeps only {eff:.2e} acceptance after the r^3 "
            f"reweight (r_max/r_min = {hi / lo:.1f} too wide) — narrow the "
            "bounds or use number basis")

    def draw(g, m):
        r = base(g, m)
        return r[g.random(len(r)) < (lo / r) ** 3]
    return _rejection_sample(draw, eff, count, rng)


def sample_radii(dist, count, seed=None, rng=None):
    """Sample `count` radii (float64, metres) from a distribution spec.

    `dist` is a dict or pydantic model with a 'type' discriminator (see
    module docstring). Reproducible: same (dist, count, seed) -> identical
    samples. Pass either `seed` or an existing numpy Generator as `rng`.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if rng is None:
        rng = np.random.default_rng(seed)
    t = _dist_type(dist)
    lo, hi = truncation_bounds(dist)
    if lo <= 0:
        raise ValueError(f"size distribution lower bound {lo:.4g} must be "
                         "positive (give an explicit r_min > 0)")
    if t == "fixed":
        return np.full(count, lo, dtype=np.float64)   # basis is irrelevant
    if hi <= lo:
        raise ValueError("size distribution r_max must exceed r_min")
    basis = _get(dist, "basis", "number")
    if basis not in ("number", "mass", "volume"):
        raise ValueError(f"size distribution basis '{basis}' must be "
                         "'number', 'mass' or 'volume'")
    if basis != "number":
        return _sample_mass_basis(dist, t, lo, hi, count, rng)
    if t == "uniform":
        return rng.uniform(lo, hi, count)
    if t == "normal":
        mean, std = float(_get(dist, "mean")), float(_get(dist, "std"))
        mass = (_normal_cdf((hi - mean) / std)
                - _normal_cdf((lo - mean) / std))
        if mass < MIN_ACCEPT_MASS:
            raise ValueError(
                f"normal({mean:.4g}, {std:.4g}) keeps only {mass:.2e} "
                f"probability mass inside [{lo:.4g}, {hi:.4g}] — "
                "widen the bounds or fix the parameters")
        def draw(g, m):
            d = g.normal(mean, std, m)
            return d[(d >= lo) & (d <= hi)]
        return _rejection_sample(draw, mass, count, rng)
    if t == "lognormal":
        med, sg = float(_get(dist, "median")), float(_get(dist, "sigma_g"))
        mu, s = math.log(med), math.log(sg)
        if s <= 0:
            raise ValueError("lognormal sigma_g must exceed 1")
        llo, lhi = math.log(lo), math.log(hi)
        mass = _normal_cdf((lhi - mu) / s) - _normal_cdf((llo - mu) / s)
        if mass < MIN_ACCEPT_MASS:
            raise ValueError(
                f"lognormal(median={med:.4g}, sigma_g={sg:.4g}) keeps only "
                f"{mass:.2e} probability mass inside [{lo:.4g}, {hi:.4g}] — "
                "widen the bounds or fix the parameters")
        def draw(g, m):
            d = g.normal(mu, s, m)
            return np.exp(d[(d >= llo) & (d <= lhi)])
        return _rejection_sample(draw, mass, count, rng)
    raise ValueError(f"unknown size distribution type '{t}'")   # pragma: no cover


def cdf(dist, r):
    """Analytic CDF of the truncated distribution at radii `r` (vectorized).
    Reference curve for V&V: empirical CDFs of sample_radii output must
    match this (Kolmogorov-Smirnov style check in tests)."""
    t = _dist_type(dist)
    lo, hi = truncation_bounds(dist)
    r = np.asarray(r, dtype=np.float64)
    if t == "fixed":
        return (r >= lo).astype(np.float64)
    if t == "uniform":
        return np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    if t == "normal":
        mean, std = float(_get(dist, "mean")), float(_get(dist, "std"))
        z = np.vectorize(_normal_cdf)
        c_lo, c_hi = _normal_cdf((lo - mean) / std), _normal_cdf((hi - mean) / std)
        return np.clip((z((r - mean) / std) - c_lo) / (c_hi - c_lo), 0.0, 1.0)
    if t == "lognormal":
        med, sg = float(_get(dist, "median")), float(_get(dist, "sigma_g"))
        mu, s = math.log(med), math.log(sg)
        z = np.vectorize(_normal_cdf)
        c_lo = _normal_cdf((math.log(lo) - mu) / s)
        c_hi = _normal_cdf((math.log(hi) - mu) / s)
        with np.errstate(divide="ignore"):
            lr = np.where(r > 0, np.log(np.maximum(r, 1e-300)), -np.inf)
        return np.clip((z((lr - mu) / s) - c_lo) / (c_hi - c_lo), 0.0, 1.0)
    raise ValueError(f"unknown size distribution type '{t}'")   # pragma: no cover
