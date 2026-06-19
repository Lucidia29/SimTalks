"""T0-15: basic periodic boundary (position wrap).

v1 scope: positions wrap on periodic axes and box walls are disabled there;
momentum/energy are untouched by the wrap. Cross-boundary contact pairs
(ghosting) are explicitly out of scope — see provenance register 已知限制.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

R = 0.01
MASS = 0.01


def test_t0_15_wrap_preserves_velocity_and_energy():
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(1.0, 1.0, 1.0),
                 model="linear", kn=1e5, periodic=(True, False, True),
                 gravity=(0.0, 0.0, 0.0))
    v0 = np.array([0.7, 0.0, -0.4])
    sim.set_state(x=[[0.9, 0.5, 0.05]], v=[v0.tolist()])
    e0 = sim.energy()["total"]
    crossings = 0
    prev = np.array([0.9, 0.5, 0.05])
    dt = 1e-4
    for _ in range(20000):   # 2 s -> several wraps in x and z
        sim.step(dt)
        x = sim.get_state()[0][0]
        if abs(x[0] - prev[0]) > 0.5 or abs(x[2] - prev[2]) > 0.5:
            crossings += 1
        prev = x.copy()
    x, v = sim.get_state()
    assert crossings >= 2, f"expected boundary crossings, got {crossings}"
    assert 0.0 <= x[0][0] < 1.0 and 0.0 <= x[0][2] < 1.0, "not wrapped"
    np.testing.assert_allclose(v[0], v0, rtol=0, atol=1e-7)
    e1 = sim.energy()["total"]
    assert abs(e1 - e0) / e0 < 1e-6, "wrap changed energy"


def test_t0_15_no_wall_on_periodic_axis():
    """On a periodic axis the box wall must not exist: a particle placed
    overlapping where the x-wall would be feels no force; the y floor (non
    periodic) still works."""
    cn = 2.0 * 0.5 * math.sqrt(1e5 * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                 model="linear", kn=1e5, cn=cn,
                 periodic=(True, False, True), gravity=(0.0, -9.81, 0.0))
    # center closer than R to the x=0 plane: would be a wall contact if x
    # weren't periodic
    sim.set_state(x=[[0.005, 0.1, 0.1]], v=[[0, 0, 0]])
    sim.step(1e-4)
    f0 = sim.f.numpy()[0]
    assert abs(f0[0]) < 1e-12, f"phantom wall force on periodic axis: {f0}"
    # floor still active
    for _ in range(40000):
        sim.step(2e-5)
    x = sim.get_state()[0][0]
    assert abs(x[1] - R) < 1e-3, f"floor lost: y={x[1]:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
