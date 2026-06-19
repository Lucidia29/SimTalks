"""Multi-sphere clumps (rigid sphere clusters).

  1. free tumbling dumbbell: rigidity (member distance constant), linear
     momentum exact, angular momentum and kinetic energy conserved through
     torque-free precession (gyroscopic term exercised);
  2. dumbbell drops onto the floor and rests horizontally (contact path on
     members + rigid response);
  3. clump-sphere collision: momentum conserved, finite.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO


def _dumbbell_sim(gravity=(0.0, 0.0, 0.0), n_extra=0, kn=1e5, cn=0.0,
                  mu=0.0):
    n = 2 + n_extra
    sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=kn, cn=cn, ct=cn, mu=mu, gravity=gravity)
    return sim


def test_clump_free_tumble_conservation():
    sim = _dumbbell_sim()
    sim.set_state(x=[[0.5 - 0.015, 0.5, 0.5], [0.5 + 0.015, 0.5, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]])
    assert sim.bind_clumps([0, 0]) == 1
    sim.set_clump_velocity(0, velocity=(0.2, 0.1, -0.05),
                           omega=(10.0, 15.0, 5.0))

    p0, l0 = sim.momentum()
    e0 = sim.energy()["ke"]
    d0 = 0.03
    dt = 1e-5
    max_d_err = 0.0
    for s in range(50000):                      # 0.5 s, ~1.5 tumbles
        sim.step(dt)
        if s % 2000 == 0:
            xs = sim.get_state()[0]
            max_d_err = max(max_d_err,
                            abs(np.linalg.norm(xs[1] - xs[0]) - d0))
    p1, l1 = sim.momentum()
    e1 = sim.energy()["ke"]

    assert max_d_err < 1e-5, f"rigidity violated: {max_d_err:.2e}"
    assert np.linalg.norm(p1 - p0) < 1e-9 + 1e-6 * np.linalg.norm(p0)
    assert np.linalg.norm(l1 - l0) < 0.02 * np.linalg.norm(l0), (
        f"L drift {np.linalg.norm(l1-l0)/np.linalg.norm(l0):.3%}")
    assert abs(e1 - e0) < 0.02 * e0, f"KE drift {(e1-e0)/e0:.3%}"


def test_clump_settles_on_floor():
    sim = _dumbbell_sim(gravity=(0.0, -9.81, 0.0), kn=1e5,
                        cn=2.0 * 0.5 * math.sqrt(1e5 * MASS), mu=0.3)
    sim.set_state(x=[[0.485, 0.2, 0.5], [0.515, 0.2, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]])
    sim.bind_clumps([0, 0])
    for _ in range(40000):
        sim.step(2e-5)
    xs, vs = sim.get_state()
    assert abs(xs[0][1] - R) < 1e-3 and abs(xs[1][1] - R) < 1e-3, (
        f"not resting: y = {xs[0][1]:.4f}, {xs[1][1]:.4f}")
    assert np.abs(vs).max() < 1e-2
    assert abs(np.linalg.norm(xs[1] - xs[0]) - 0.03) < 1e-5


def test_clump_sphere_collision_momentum():
    sim = _dumbbell_sim(n_extra=1, kn=1e5)
    sim.set_state(
        x=[[0.45 - 0.015, 0.5, 0.5], [0.45 + 0.015, 0.5, 0.5],
           [0.50, 0.503, 0.5]],
        v=[[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    sim.bind_clumps([0, 0, -1])
    sim.set_clump_velocity(0, velocity=(0.5, 0.0, 0.0))
    p0, l0 = sim.momentum()
    dt = 2e-6
    for _ in range(40000):                      # contact at ~0.03 s
        sim.step(dt)
    xs, vs = sim.get_state()
    p1, l1 = sim.momentum()
    assert np.isfinite(xs).all() and np.isfinite(vs).all()
    assert np.linalg.norm(p1 - p0) < 1e-5 * np.linalg.norm(p0) + 1e-9
    # free sphere actually got hit
    assert vs[2][0] > 0.05, f"sphere not hit: vx={vs[2][0]:.4f}"
    # rigidity preserved through impact
    assert abs(np.linalg.norm(xs[1] - xs[0]) - 0.03) < 1e-5


def test_clump_checkpoint_roundtrip(tmp_path):
    import os
    sim = _dumbbell_sim()
    sim.set_state(x=[[0.5 - 0.015, 0.5, 0.5], [0.5 + 0.015, 0.5, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]])
    sim.bind_clumps([0, 0])
    sim.set_clump_velocity(0, velocity=(0.1, 0, 0), omega=(8.0, 3.0, 0.0))
    for _ in range(500):
        sim.step(1e-5)
    ck = os.path.join(tmp_path, "cl.npz")
    sim.save(ck)
    b = DEMSolver.load(ck)
    assert b.n_clumps == 1
    for _ in range(1000):
        sim.step(1e-5)
        b.step(1e-5)
    assert np.array_equal(sim.get_state()[0], b.get_state()[0])
    assert np.array_equal(sim.c_q.numpy(), b.c_q.numpy())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
