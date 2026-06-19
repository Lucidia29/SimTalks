"""V&V for the multi-sphere clump TEMPLATE / stamping layer (simtalks.particle.generate).

The clump rigid-body dynamics (free tumble conservation, floor settling,
collisions, checkpoint) are already validated in test_clumps.py. This file
pins the new placement layer only:
  - ClumpTemplate is COM-centered (body origin = mass centroid);
  - a stamped dumbbell reproduces the analytic two-sphere inertia tensor;
  - stamping under an arbitrary orientation is a proper rotation — the inertia
    eigenvalues and the member geometry are rotation-invariant;
  - the clump COM lands at the requested world position;
  - assemble_clump_sources gives globally-unique clump ids;
  - the template path feeds bind_clumps so dynamics still conserve momentum.
"""
import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver
from simtalks.particle.generate import (ClumpTemplate, stamp_clumps,
                              assemble_clump_sources)

RHO = 2500.0


def _mass(r):
    return RHO * 4.0 / 3.0 * math.pi * np.asarray(r) ** 3


def _build(member_xyz, member_r, clump_id, **kw):
    """DEMSolver with the stamped members rigidified into clumps."""
    n = len(member_r)
    sim = DEMSolver(n=n, radius=member_r, mass=_mass(member_r),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1), model="linear",
                 kn=1e5, open_faces=(False,) * 6, gravity=(0, 0, 0), **kw)
    sim.set_state(x=member_xyz, v=np.zeros_like(member_xyz))
    sim.bind_clumps(clump_id)
    return sim


def _inertia_eigs(sim, c=0):
    """Principal moments of inertia of clump c (from the stored inverse)."""
    inv_ib = sim.c_inv_inertia_b.numpy()[c].astype(np.float64)
    return np.sort(1.0 / np.linalg.eigvalsh(inv_ib))


def test_template_is_com_centered():
    t = ClumpTemplate.dumbbell(0.01, separation=0.03)
    m = t.radii ** 3
    centroid = (m[:, None] * t.offsets).sum(0) / m.sum()
    assert np.allclose(centroid, 0.0, atol=1e-15)
    # asymmetric (unequal radii) template still centers on the mass centroid
    t2 = ClumpTemplate([[0, 0, 0], [0.02, 0, 0]], [0.01, 0.005])
    m2 = t2.radii ** 3
    assert np.allclose((m2[:, None] * t2.offsets).sum(0) / m2.sum(), 0.0,
                       atol=1e-15)


def test_dumbbell_analytic_inertia():
    r, s = 0.01, 0.03
    t = ClumpTemplate.dumbbell(r, separation=s)
    xyz, rr, cid = stamp_clumps(t, [[0.0, 0.0, 0.0]])
    sim = _build(xyz, rr, cid)
    m = float(_mass(r))
    I_axial = 2.0 * (0.4 * m * r ** 2)                  # about the bond axis
    I_trans = 2.0 * (0.4 * m * r ** 2 + m * (s / 2) ** 2)
    got = _inertia_eigs(sim)                             # ascending
    expect = np.sort([I_axial, I_trans, I_trans])
    assert np.allclose(got, expect, rtol=1e-5)


def test_inertia_eigs_rotation_invariant():
    """Stamping under any orientation must preserve the principal moments —
    i.e. stamp_clumps applies a genuine rotation (distance-preserving)."""
    t = ClumpTemplate.tetrahedron(0.008)
    base = _inertia_eigs(_build(*stamp_clumps(t, [[0, 0, 0]])))
    rng = np.random.default_rng(7)
    for _ in range(5):
        xyz, rr, cid = stamp_clumps(t, [[0.1, -0.2, 0.05]],
                                    orientations="random", rng=rng)
        rot = _inertia_eigs(_build(xyz, rr, cid))
        assert np.allclose(rot, base, rtol=1e-5)


def test_member_distances_rotation_invariant():
    """Pairwise member distances are unchanged by the stamping orientation."""
    t = ClumpTemplate.linear(0.01, 4, overlap=0.1)
    rng = np.random.default_rng(3)
    ref = None
    for orient in (None, "random", "random"):
        xyz, _, _ = stamp_clumps(t, [[0.0, 0.0, 0.0]], orientations=orient,
                                 rng=rng)
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        if ref is None:
            ref = d
        else:
            assert np.allclose(np.sort(d.ravel()), np.sort(ref.ravel()),
                               atol=1e-12)


def test_com_lands_at_requested_position():
    t = ClumpTemplate.triangle(0.01)
    targets = np.array([[0.1, 0.2, -0.3], [-0.4, 0.0, 0.25]])
    rng = np.random.default_rng(11)
    xyz, rr, cid = stamp_clumps(t, targets, orientations="random", rng=rng)
    sim = _build(xyz, rr, cid)
    com = sim.c_x.numpy().astype(np.float64)
    assert np.allclose(com, targets, atol=1e-6)


def test_assemble_global_clump_ids():
    t = ClumpTemplate.dumbbell(0.01)
    a = stamp_clumps(t, [[0, 0, 0], [0.1, 0, 0]])          # 2 clumps
    b = stamp_clumps(t, [[0, 0.1, 0]])                     # 1 clump
    xyz, rr, cid = assemble_clump_sources([a, b])
    assert len(cid) == 3 * t.n_spheres
    assert sorted(set(cid)) == [0, 1, 2]
    # the second source's members carry the offset id 2, geometry preserved
    assert (cid[4:] == 2).all()
    sim = _build(xyz, rr, cid)
    assert sim.n_clumps == 3


def test_shape_factory_edges():
    """Touching-sphere factories put every neighbour edge at 2 r."""
    r = 0.01
    for t, n in [(ClumpTemplate.triangle(r), 3),
                 (ClumpTemplate.tetrahedron(r), 4)]:
        assert t.n_spheres == n
        d = np.linalg.norm(t.offsets[:, None] - t.offsets[None], axis=-1)
        edges = d[np.triu_indices(n, 1)]
        assert np.allclose(edges, 2 * r, rtol=1e-6)


def test_template_path_conserves_momentum():
    """End-to-end: a stamped, spinning dumbbell stays rigid and conserves
    linear + angular momentum (template -> stamp -> bind_clumps path)."""
    t = ClumpTemplate.dumbbell(0.01, separation=0.03)
    xyz, rr, cid = stamp_clumps(t, [[0.0, 0.0, 0.0]],
                                orientations=[[0.3, 0.1, 0.2, 0.93]])
    sim = _build(xyz, rr, cid)
    sim.set_clump_velocity(0, velocity=(0.2, -0.1, 0.05),
                           omega=(12.0, 4.0, 7.0))
    d0 = np.linalg.norm(xyz[1] - xyz[0])
    p0, l0 = sim.momentum()
    for _ in range(20000):
        sim.step(1e-5)
    p1, l1 = sim.momentum()
    xs = sim.get_state()[0]
    assert abs(np.linalg.norm(xs[1] - xs[0]) - d0) < 1e-5      # rigid
    assert np.linalg.norm(p1 - p0) < 1e-9 + 1e-6 * np.linalg.norm(p0)
    assert np.linalg.norm(l1 - l0) < 0.02 * np.linalg.norm(l0)


def test_bad_inputs():
    with pytest.raises(ValueError):
        ClumpTemplate([[0, 0, 0]], [0.01, 0.02])          # length mismatch
    with pytest.raises(ValueError):
        ClumpTemplate.linear(0.01, 1)                     # n < 2
    with pytest.raises(ValueError):
        stamp_clumps(ClumpTemplate.dumbbell(0.01), [[0, 0, 0]],
                     orientations="random")                # rng missing
