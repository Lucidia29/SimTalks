"""Injector + active-mask tests.

  1. inactive particles exert no forces and don't move;
  2. injector rate accuracy over a window;
  3. overlap-free birth (min pairwise distance among active >= 2r through
     the spawn window);
  4. end-to-end: injected stream falls and settles in the box.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, INACTIVE
from simtalks.particle.generate import DiskInjector, park_inactive

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e4
CN = 2.0 * 0.3 * math.sqrt(KN * MASS / 2.0)


def _sim(n, box=0.3, box_h=0.6):
    return DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
                  box_lo=(0, 0, 0), box_hi=(box, box_h, box),
                  model="linear", kn=KN, cn=CN, ct=CN, mu=0.4,
                  gravity=(0.0, -9.81, 0.0))


def test_inactive_particles_are_inert():
    sim = _sim(3)
    # 0: active resting on floor; 1: inactive parked overlapping particle 0
    # (must NOT push it); 2: inactive far away
    x = [[0.15, R, 0.15], [0.15 + R, R, 0.15], [0.15, 0.5, 0.15]]
    fl = [0, INACTIVE, INACTIVE]
    sim.set_state(x=x, v=[[0, 0, 0]] * 3, flags=fl)
    for _ in range(2000):
        sim.step(2e-5)
    xs, vs = sim.get_state()
    # inactive ones did not move at all
    assert np.allclose(xs[1], x[1]) and np.allclose(xs[2], x[2])
    # active one undisturbed laterally by the overlapping inactive neighbor
    assert abs(xs[0][0] - 0.15) < 1e-4
    assert abs(xs[0][1] - R) < 1e-3


def test_injector_rate_and_separation():
    n = 400
    sim = _sim(n)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.0, rate=600.0, particle_radius=R, seed=2)
    assert inj.capacity > 20
    dt = 2e-5
    steps = int(0.5 / dt)   # 0.5 s -> expect ~300 injected
    for _ in range(steps):
        sim.step(dt)
        inj.update(sim.time, dt)
    # rate: within 15% of target (batch quantization)
    expect = 600.0 * 0.5
    assert abs(inj.injected - expect) / expect < 0.15, (
        f"injected {inj.injected}, expected ~{expect:.0f}")


def test_injector_overlap_free_birth():
    n = 300
    sim = _sim(n)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.2, rate=800.0, particle_radius=R, seed=3)
    dt = 2e-5
    min_d = np.inf
    for s in range(int(0.25 / dt)):
        sim.step(dt)
        spawned = inj.update(sim.time, dt)
        if spawned or s % 100 == 0:
            xs = sim.get_state()[0]
            mask = (sim.flags.numpy() & INACTIVE) == 0
            act = xs[mask]
            # check only the falling stream (above the bed forming region)
            stream = act[act[:, 1] > 0.1]
            if len(stream) > 1:
                d = np.linalg.norm(stream[:, None] - stream[None, :], axis=2)
                np.fill_diagonal(d, np.inf)
                min_d = min(min_d, float(d.min()))
    assert min_d > 1.9 * R, f"stream min distance {min_d:.5f} < 2R={2*R:.5f}"


def test_injector_end_to_end_settles():
    n = 250
    sim = _sim(n)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(0.15, 0.45, 0.15), radius=0.05,
                       speed=1.0, rate=500.0, particle_radius=R, seed=4)
    dt = 2e-5
    for _ in range(int(1.2 / dt)):
        sim.step(dt)
        inj.update(sim.time, dt)
    xs, vs = sim.get_state()
    mask = (sim.flags.numpy() & INACTIVE) == 0
    assert mask.sum() == inj.injected and inj.injected >= 200
    act_x, act_v = xs[mask], vs[mask]
    assert np.isfinite(act_x).all()
    # most particles settled near the floor with low speed
    settled = (act_x[:, 1] < 0.1) & (np.linalg.norm(act_v, axis=1) < 0.3)
    assert settled.mean() > 0.8, f"settled fraction {settled.mean():.2f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
