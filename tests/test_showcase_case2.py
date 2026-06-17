"""Showcase case 2 (fluidised bed) -- pipeline V&V.

Validates the case2_fluidbed.py logic that the publication run depends on:
analytic references, the sweep -> measure -> Ergun/Umf/plateau recovery, the
sub/super-Umf regime split, output export, the WALLS_ALL redline, and
double-run determinism (the atomic-free P2G gather).  Physics accuracy of the
closure itself is pinned separately by T0-17 (0.8% plateau closure at the same
scale); here the anchors are checked at loose, logic-level tolerances.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "scripts", "showcase"))
import case2_fluidbed as c2                                      # noqa: E402
from simtalks.particle.engine import REMOVED                                 # noqa: E402


# ---- fast unit tests (no simulation) ------------------------------------

def test_ergun_and_umf_analytics():
    d, eps = 1e-3, 0.45
    # Ergun pressure gradient rises monotonically with u_s
    us = np.linspace(1e-4, 0.05, 20)
    dp = [c2.ergun_dp_dl(u, eps, d) for u in us]
    assert all(b > a for a, b in zip(dp, dp[1:]))
    # at Umf the Ergun drop equals the buoyant weight of the bed
    h_bed = 0.01
    umf = c2.umf_ergun(eps, d, h_bed)
    lhs = c2.ergun_dp_dl(umf, eps, d) * h_bed
    rhs = (1.0 - eps) * (c2.RHO_P - c2.RHO_F) * c2.G * h_bed
    assert abs(lhs - rhs) < 1e-6 * rhs
    assert 1e-4 < umf < 1.0


def test_detect_umf_on_synthetic_curve():
    # rising line that saturates at the plateau; the knee is the first
    # velocity at which the drop reaches the bed weight (here u=1.5e-2,
    # where dp first equals w_over_a), recovered by interpolating the last
    # rising segment to the plateau level
    meta = dict(w_over_a=100.0)
    us = np.array([0.5, 1.0, 1.5, 2.0, 2.5]) * 1e-2
    dp = np.array([40.0, 80.0, 100.0, 100.0, 100.0])
    recs = [dict(u_s=u, dp=d) for u, d in zip(us, dp)]
    umf = c2.detect_umf(recs, meta)
    assert abs(umf - 1.5e-2) < 1e-3, umf


def test_export_and_csv_outputs(tmp_path):
    rng = np.random.default_rng(0)
    n = 50
    pts = rng.random((n, 3)) * 0.01
    spd = rng.random(n)
    vtp = tmp_path / "s.vtp"
    c2._write_vtp(str(vtp), pts, spd)
    txt = vtp.read_text()
    assert f'NumberOfPoints="{n}"' in txt and "speed" in txt

    recs = [dict(u_s=0.01 * i, ratio=0.5 * i, dp=10.0 * i, dp_std=0.1,
                 v_mean=0.0, bed_top=0.01) for i in range(1, 5)]
    meta = dict(eps_bed=0.45, d=1e-3, h_bed=0.01, w_over_a=50.0, umf=0.02)
    csv_p = tmp_path / "c.csv"
    c2.write_curve_csv(recs, meta, str(csv_p))
    assert csv_p.read_text().count("\n") == 5     # header + 4 rows
    png = tmp_path / "c.png"
    c2.plot_curve(recs, meta, str(png))
    assert png.exists() and png.stat().st_size > 0


def test_make_bed_metadata_resolution():
    # the resolution rule row = 2n gives ~8 spheres per fluid cell and the
    # bed >= 4 cells deep (needed for the pressure to integrate to the weight)
    sim, fluid, coup, meta = c2.make_bed("tiny")
    p = c2.SCALES["tiny"]
    assert p["row"] == 2 * p["n"]
    cells_deep = meta["h_bed"] / meta["h"]
    assert cells_deep >= 1.9                       # tiny is the shallow floor
    assert meta["umf"] > 0 and meta["w_over_a"] > 0


# ---- WALLS_ALL redline (behavioural) ------------------------------------

def test_walls_all_redline_no_leak():
    """A particle bed MUST be enclosed: open outflow faces would silently
    drain it.  Under gravity with no flow the enclosed bed retains every
    particle (none flagged REMOVED, none below the floor)."""
    sim, fluid, coup, meta = c2.make_bed("tiny")
    for _ in range(800):
        sim.step(c2.SCALES["tiny"]["dt"])
    flags = sim.flags.numpy()
    assert int((flags & REMOVED).sum()) == 0
    assert float(sim.x.numpy()[:, 1].min()) > 0.0


# ---- determinism: atomic-free P2G -> bit-level double run ----------------

def test_double_run_bitwise_determinism():
    """The coupling adds no floating-point atomics (P2G is a gather), so a
    same-config double run is bit-identical on CPU (T0-16 discipline carried
    into the two-way loop)."""
    ok = c2.double_run_bitwise("tiny", u_s=0.03, steps=2500, device="cpu")
    assert ok


# ---- integration: the three regimes on a resolved bed (slow) ------------

@pytest.fixture(scope="module")
def swept():
    # medium = the T0-17-validated scale (2048 spheres, bed 4 cells deep);
    # warm-started 3-point ramp keeps it to a few minutes
    recs, meta = c2.sweep("medium", us_over_umf=(0.5, 1.2, 2.0), warm=True)
    return recs, meta


def test_fluidbed_regimes(swept):
    recs, meta = swept
    wa = meta["w_over_a"]
    sub, mid, sup = recs

    # sub-Umf: fixed bed, on the Ergun line; near-static -- whatever slow
    # settling remains is tiny next to the sustained fluidisation velocity
    ergun_sub = c2.ergun_dp_dl(sub["u_s"], meta["eps_bed"],
                               meta["d"]) * meta["h_bed"]
    assert sub["dp"] < 0.9 * wa                         # below the plateau
    assert abs(sub["dp"] - ergun_sub) < 0.6 * ergun_sub
    assert abs(sub["v_mean"]) < 0.25 * abs(sup["v_mean"])
    assert abs(sub["v_mean"]) < 6e-3

    # super-Umf: drop saturates at the bed buoyant weight (the defining
    # fluidisation balance), the bed expands, and grains move upward
    assert abs(sup["dp"] - wa) < 0.20 * wa
    assert sup["dp"] > sub["dp"]                        # rose then saturated
    assert sup["bed_top"] > sub["bed_top"]              # expanded vs packed
    assert sup["v_mean"] > 5e-3                         # fluidised, rising

    # porosity clamps are LOUD (I-3) and bounded: warm-started regime jumps
    # make transient dense spots, but well under 2% of cell-evaluations
    p = c2.SCALES["medium"]
    n_p2g = (3 * p["transient"] + 3 * p["average"]) // p["n_sub"]
    frac = sum(r["clamps"] for r in recs) / (n_p2g * p["n"] ** 3)
    assert frac < 0.02, frac

    # Umf knee recovered within a factor of the Ergun prediction
    umf_knee = c2.detect_umf(recs, meta)
    assert 0.4 * meta["umf"] < umf_knee < 2.5 * meta["umf"], umf_knee


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
