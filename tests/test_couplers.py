"""V&V for the Coupler extension point + mesh reaction-wrench staging.

Covers the sim.py write window of docs/coupling_mesh_feedback.md §6:
compute_forces staging (mw_force/mw_point), prune_slots clearing,
register_coupler lifecycle, driven-mask, and the MeshReactionProbe
reference consumer (core/couplers.py).

Physics anchor: a sphere resting on a mesh plate transmits exactly its
weight — total reaction on the mesh = (0, -m g, 0), torque about the
pivot = (cp - pivot) x F. Both follow from statics, independent of the
contact law, so they pin the staging + gather path end to end.
"""
import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver
from simtalks.core.couplers import Coupler, MeshReactionProbe

RHO = 2500.0
R = 1e-3
G = 9.81


def _mass(r):
    return RHO * 4.0 / 3.0 * np.pi * r ** 3


def _plate(y=0.0, half=0.05):
    verts = [[-half, y, -half], [half, y, -half],
             [half, y, half], [-half, y, half]]
    faces = [0, 1, 2, 0, 2, 3]
    return {"vertices": verts, "faces": faces}


def _make_sim(x0=0.0, meshes=None, **kw):
    """One sphere on a mesh plate at y=0, gravity -y, dissipative contact.

    Starts pressed in slightly past the static Hertz equilibrium overlap
    (~1.8e-6 m for these parameters) so the sphere relaxes into continuous
    contact instead of bouncing (beta gives contact damping; global damping
    kills the residual ring)."""
    sim = DEMSolver(n=1, radius=R, mass=_mass(R),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=0.9, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, -G, 0.0),
                 global_damping=50.0,
                 meshes=meshes if meshes is not None else [_plate()],
                 **kw)
    sim.x = wp.array(np.array([[x0, R - 2e-6, 0.0]], dtype=np.float32),
                     dtype=wp.vec3, device=sim.device)
    return sim


def _settle(sim, steps=4000, dt=2e-6):
    for _ in range(steps):
        sim.step(dt)
    return sim


class _Driver(Coupler):
    """Minimal mesh-driving coupler (no actual motion; ownership only)."""
    name = "test_driver"

    def __init__(self, meshes=(0,)):
        self.owned_meshes = tuple(meshes)


# -- reaction physics ------------------------------------------------------

@pytest.fixture(scope="module")
def settled():
    """Off-center sphere settled on the plate, probe attached."""
    sim = _make_sim(x0=0.03)
    probe = MeshReactionProbe()
    sim.register_coupler(probe)
    _settle(sim)
    return sim, probe


def test_reaction_equals_weight(settled):
    """Static reaction on the plate = sphere weight, straight down."""
    _, probe = settled
    fx, fy, fz = probe.force(0)
    mg = _mass(R) * G
    assert fy == pytest.approx(-mg, rel=1e-3)
    assert abs(fx) < 1e-3 * mg and abs(fz) < 1e-3 * mg


def test_torque_about_pivot(settled):
    """tau = (cp - pivot) x F with the contact at x ~ 0.03, pivot at origin."""
    _, probe = settled
    tx, ty, tz = probe.torque(0)
    mg = _mass(R) * G
    assert tz == pytest.approx(-0.03 * mg, rel=1e-3)
    assert abs(tx) < 1e-3 * 0.03 * mg


def test_separation_clears_reaction(settled):
    """Lifting the sphere off the plate zeroes the gathered wrench exactly
    (prune_slots clears live-slot staging; freed slots gather as zero)."""
    sim, probe = settled
    sim.x = wp.array(np.array([[0.0, 0.5, 0.0]], dtype=np.float32),
                     dtype=wp.vec3, device=sim.device)
    for _ in range(3):
        sim.step(2e-6)
    assert np.allclose(probe.out_f.numpy(), 0.0)
    assert np.allclose(probe.out_t.numpy(), 0.0)


def test_determinism_bitwise():
    """Two identical runs give bitwise-identical gathered wrenches
    (atomic-free staging + fixed-order gather, T0-16 contract)."""
    outs = []
    for _ in range(2):
        sim = _make_sim(x0=0.01)
        probe = MeshReactionProbe()
        sim.register_coupler(probe)
        _settle(sim, steps=1500)
        outs.append((probe.out_f.numpy().copy(), probe.out_t.numpy().copy()))
    assert np.array_equal(outs[0][0], outs[1][0])
    assert np.array_equal(outs[0][1], outs[1][1])


# -- lifecycle / guards ----------------------------------------------------

def test_zero_coupling_unchanged():
    """No coupler: staging arrays stay unallocated, stepping works."""
    sim = _make_sim()
    _settle(sim, steps=50)
    assert sim.mw_force is None and sim.mw_point is None


def test_lazy_allocation_shapes():
    sim = _make_sim()
    sim.register_coupler(MeshReactionProbe())
    assert sim.mw_force.shape == (sim.n, sim.k_slots)
    assert sim.mw_point.shape == (sim.n, sim.k_slots)


def test_register_rejects_non_coupler():
    sim = _make_sim()
    with pytest.raises(TypeError):
        sim.register_coupler(object())


def test_prescribed_motion_conflict_raises():
    """A coupler cannot own a mesh that already has prescribed motion."""
    plate = _plate()
    plate["velocity"] = (0.1, 0.0, 0.0)
    sim = _make_sim(meshes=[plate])
    with pytest.raises(ValueError, match="prescribed motion"):
        sim.register_coupler(_Driver(meshes=(0,)))


def test_double_drive_raises():
    """Two couplers cannot own the same mesh."""
    sim = _make_sim()
    sim.register_coupler(_Driver(meshes=(0,)))
    assert sim._mesh_driven[0] is True
    with pytest.raises(ValueError, match="already driven"):
        sim.register_coupler(_Driver(meshes=(0,)))


def test_set_mesh_motion_on_driven_raises():
    """The double-write guard holds from both directions: registration
    rejects prescribed motion, and set_mesh_motion rejects driven meshes."""
    sim = _make_sim()
    sim.register_coupler(_Driver(meshes=(0,)))
    with pytest.raises(ValueError, match="coupler-driven"):
        sim.set_mesh_motion(velocity=(0.1, 0.0, 0.0), index=0)


def test_sync_preserves_driven_velocity_rows():
    """set_mesh_motion on another mesh must not clobber the device
    velocity-table rows a coupler maintains for its driven mesh."""
    sim = _make_sim(meshes=[_plate(), _plate(y=0.5)])
    sim.register_coupler(_Driver(meshes=(0,)))
    # simulate the coupler's device-side surface-motion write on mesh 0
    v = sim._mesh_vels.numpy()
    v[0] = (1.0, 2.0, 3.0)
    sim._mesh_vels = wp.array(v, dtype=wp.vec3, device=sim.device)
    sim.set_mesh_motion(velocity=(0.5, 0.0, 0.0), index=1)   # rebuilds tables
    out = sim._mesh_vels.numpy()
    assert np.allclose(out[0], (1.0, 2.0, 3.0))   # driven row carried through
    assert np.allclose(out[1], (0.5, 0.0, 0.0))   # prescribed row applied


def test_probe_validates_mesh_indices():
    sim = _make_sim()
    with pytest.raises(ValueError):
        sim.register_coupler(MeshReactionProbe(meshes=[7]))


def test_probe_requires_meshes():
    sim = DEMSolver(n=1, radius=R, mass=_mass(R),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e8, open_faces=(False,) * 6)
    with pytest.raises(ValueError, match="no mesh"):
        sim.register_coupler(MeshReactionProbe())
