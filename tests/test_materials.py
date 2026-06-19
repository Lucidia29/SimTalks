"""Multi-material pair-table API: per-particle material indices select
the right contact parameters; combination rules behave; single-material
path matches the legacy scalar path bit-for-bit.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, _pair_tables, MODEL_HERTZ, MODEL_LINEAR

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO


def test_pair_tables_combination_rules():
    mats = [
        {"E": 1e9, "nu": 0.3, "beta": 0.1, "mu": 0.5, "mu_r": 0.2},
        {"E": 2e9, "nu": 0.25, "beta": 0.2, "mu": 0.3, "mu_r": 0.05},
    ]
    t = _pair_tables(MODEL_HERTZ, mats)
    # friction = min of the pair
    assert t["mus"][0, 1] == pytest.approx(0.3)
    assert t["mur"][0, 1] == pytest.approx(0.05)
    # E* combination, symmetric
    e01 = 1.0 / ((1 - 0.3**2) / 1e9 + (1 - 0.25**2) / 2e9)
    assert t["es"][0, 1] == pytest.approx(e01, rel=1e-5)
    assert t["es"][0, 1] == pytest.approx(t["es"][1, 0], rel=1e-6)
    # diagonal self-pair equals single-material E*
    e00 = 1.0 / (2 * (1 - 0.3**2) / 1e9)
    assert t["es"][0, 0] == pytest.approx(e00, rel=1e-5)


def test_pair_overrides():
    mats = [{"kn": 1e5}, {"kn": 4e5}]
    t = _pair_tables(MODEL_LINEAR, mats,
                     pair_overrides={(0, 1): {"kn": 9e9, "mus": 0.7}})
    assert t["kn"][0, 1] == pytest.approx(9e9)
    assert t["kn"][1, 0] == pytest.approx(9e9)   # symmetric
    assert t["mus"][0, 1] == pytest.approx(0.7)


def test_single_material_matches_scalar_path():
    """materials=None scalar path and an equivalent 1-material list agree."""
    kn, cn, mu = 1e5, 5.0, 0.4
    common = dict(n=2, radius=R, mass=MASS,
                  box_lo=(0, 0, 0), box_hi=(1, 1, 1), model="linear",
                  gravity=(0.0, -9.81, 0.0))
    x = [[0.5, R, 0.5], [0.5 + 1.8 * R, R, 0.5]]
    v = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    a = DEMSolver(open_faces=(False,) * 6, kn=kn, cn=cn, ct=cn, mu=mu, mu_r=0.1, **common)
    a.set_state(x=x, v=v)

    b = DEMSolver(open_faces=(False,) * 6, materials=[{"kn": kn, "cn": cn, "kt": 2.0 / 7.0 * kn,
                           "ct": cn, "mu": mu, "mu_r": 0.1}],
               mat=[0, 0], **common)
    b.set_state(x=x, v=v)

    dt = 1e-5
    for _ in range(500):
        a.step(dt)
        b.step(dt)
    xa, va = a.get_state()
    xb, vb = b.get_state()
    assert np.allclose(xa, xb, atol=1e-7)
    assert np.allclose(va, vb, atol=1e-7)


def test_two_materials_differ_in_restitution():
    """A soft (lossy) and a stiff (elastic) species bounce differently off
    the same floor — verifies per-particle material selection actually routes
    distinct parameters through the kernel."""
    kn = 1e5
    g = 9.81
    # species 0: heavily damped; species 1: lightly damped
    cn_hi = 2.0 * 0.4 * math.sqrt(kn * MASS)
    cn_lo = 2.0 * 0.02 * math.sqrt(kn * MASS)
    mats = [{"kn": kn, "cn": cn_hi, "mu": 0.0},
            {"kn": kn, "cn": cn_lo, "mu": 0.0}]
    sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", materials=mats, mat=[0, 1],
                 wall_material=0, gravity=(0.0, -g, 0.0))
    h0 = 0.05
    sim.set_state(x=[[0.3, h0, 0.5], [0.6, h0, 0.5]], v=[[0, 0, 0], [0, 0, 0]])

    dt = 2e-6
    peak0 = peak1 = 0.0
    bounced = False
    for s in range(300000):
        sim.step(dt)
        x, _ = sim.get_state()
        if s > 100000:   # after first impact
            peak0 = max(peak0, x[0][1])
            peak1 = max(peak1, x[1][1])
            if x[0][1] > R * 2 or x[1][1] > R * 2:
                bounced = True
    assert bounced, "neither sphere rebounded"
    # lightly damped (species 1) must rebound higher than heavily damped (0)
    assert peak1 > peak0 * 1.5, f"peak0={peak0:.4f} peak1={peak1:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
