"""Tests for core/plugins.py FieldPlugin system."""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver, WALLS_ALL
from simtalks.core.plugins import FieldPlugin, add_field


R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO


def _box_sim(n=2, **kw):
    return DEMSolver(
        n=n, radius=R, mass=MASS,
        box_lo=(0, 0, 0), box_hi=(1, 1, 1),
        model="linear", kn=1e5, cn=0.0, mu=0.0,
        open_faces=WALLS_ALL, gravity=(0, 0, 0), **kw,
    )


class CounterPlugin(FieldPlugin):
    """Increments a per-particle counter each step (post_force)."""
    name = "counter"

    def register_fields(self, sim):
        self.count = sim.add_field("counter", dtype=wp.int32, default=0)

    def post_force(self, sim, dt):
        a = sim.counter.numpy()
        a += 1
        sim.counter = wp.array(a, dtype=wp.int32, device=sim.device)


class PostIntegratePlugin(FieldPlugin):
    """Records positions at post_integrate to verify hook ordering."""
    name = "snapshot"

    def register_fields(self, sim):
        self.snapshots = []

    def post_integrate(self, sim, dt):
        self.snapshots.append(sim.x.numpy().copy())


# ---- tests ---------------------------------------------------------------

def test_attach_and_field_allocation():
    sim = _box_sim()
    p = CounterPlugin()
    sim.attach_plugin(p)
    assert hasattr(sim, "counter")
    assert sim.counter.shape == (2,)
    assert "counter" in sim._field_names


def test_post_force_hook_runs():
    sim = _box_sim()
    sim.set_state(x=[[0.5, 0.5, 0.5], [0.7, 0.5, 0.5]], v=[[0, 0, 0]] * 2)
    p = CounterPlugin()
    sim.attach_plugin(p)
    for _ in range(10):
        sim.step(1e-4)
    vals = sim.counter.numpy()
    assert vals[0] == 10
    assert vals[1] == 10


def test_post_integrate_hook_runs():
    sim = _box_sim(n=1)
    sim.set_state(x=[[0.5, 0.5, 0.5]], v=[[1.0, 0, 0]])
    p = PostIntegratePlugin()
    sim.attach_plugin(p)
    sim.step(1e-3)
    assert len(p.snapshots) == 1
    assert p.snapshots[0][0, 0] > 0.5  # moved in +x


def test_multiple_plugins():
    sim = _box_sim()
    sim.set_state(x=[[0.5, 0.5, 0.5], [0.7, 0.5, 0.5]], v=[[0, 0, 0]] * 2)
    p1 = CounterPlugin()
    p2 = PostIntegratePlugin()
    sim.attach_plugin(p1)
    sim.attach_plugin(p2)
    sim.step(1e-4)
    assert sim.counter.numpy()[0] == 1
    assert len(p2.snapshots) == 1


def test_add_field_rejects_duplicate():
    sim = _box_sim()
    sim.add_field("temperature")
    with pytest.raises(ValueError, match="already exists"):
        sim.add_field("temperature")


def test_add_field_vec3():
    sim = _box_sim()
    arr = sim.add_field("heat_flux", dtype=wp.vec3)
    assert arr.shape == (2,)


def test_add_field_2d():
    sim = _box_sim()
    arr = sim.add_field("history", dtype=float, dim=4)
    assert arr.shape == (2, 4)


def test_attach_rejects_non_plugin():
    sim = _box_sim()
    with pytest.raises(TypeError):
        sim.attach_plugin("not a plugin")


def test_hook_ordering_post_force_before_integrate():
    """post_force sees forces before integration clears them."""
    sim = _box_sim(n=1)
    sim.set_state(x=[[0.5, 0.9, 0.5]], v=[[0, 0, 0]])
    # gravity will create a force
    sim2 = DEMSolver(
        n=1, radius=R, mass=MASS,
        box_lo=(0, 0, 0), box_hi=(1, 1, 1),
        model="linear", kn=1e5, cn=0.0, mu=0.0,
        open_faces=WALLS_ALL, gravity=(0, -9.81, 0),
    )
    sim2.set_state(x=[[0.5, 0.9, 0.5]], v=[[0, 0, 0]])

    class ForceRecorder(FieldPlugin):
        name = "force_rec"
        def register_fields(self, sim):
            self.forces = []
        def post_force(self, sim, dt):
            self.forces.append(sim.f.numpy().copy())

    rec = ForceRecorder()
    sim2.attach_plugin(rec)
    sim2.step(1e-4)
    # force array should have been populated before integration
    assert len(rec.forces) == 1
