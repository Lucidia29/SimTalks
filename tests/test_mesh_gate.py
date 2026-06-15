"""Golden-diff gate for the mesh broad-phase occupancy gate (simtalks/sim.py).

The occupancy voxel gate skips the mesh BVH closest-point query for particles
whose voxel holds no triangle. It is conservative by construction (a voxel is
marked if any triangle's AABB dilated by max_radius overlaps it), so it must NEVER
change the physics -- only avoid provably-empty queries.

This test runs an identical mesh scene TWICE: once GATED (real occupancy) and once
with the gate made inert (empty occ array -> mesh_voxel_skip always returns False
-> full BVH path, the pre-gate reference). The two trajectories must be bitwise
identical. The scene spreads particles so most are far from a small plate (the gate
skips them) while some contact it (queried) -- so the skip path is exercised.
"""
import numpy as np
import warp as wp

from simtalks.sim import DemSim


def _scene():
    # small mesh plate at y=0 over x,z in [0.08,0.12]; an 8x8 grid of particles
    # spread over [0,0.2]^2 at y just above -> most are NOT over the plate.
    v = np.array([[0.08, 0.0, 0.08], [0.12, 0.0, 0.08],
                  [0.12, 0.0, 0.12], [0.08, 0.0, 0.12]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    r = 4e-3
    xs = []
    for i in range(8):
        for j in range(8):
            xs.append([0.012 + i * 0.026, 0.02, 0.012 + j * 0.026])
    return np.array(xs, float), r, v, f


def _run(gated):
    xs, r, v, f = _scene()
    n = len(xs)
    mats = [{"E": 1e7, "nu": 0.3, "beta": 0.3, "mu": 0.3, "mu_r": 0.1}]
    meshes = [{"vertices": v, "faces": f, "material": 0,
               "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 0.0, 0.0),
               "pivot": (0.0, 0.0, 0.0)}]
    sim = DemSim(n=n, radius=r, mass=4 / 3 * np.pi * r ** 3 * 2500.0,
                 box_lo=(0, 0, 0), box_hi=(0.2, 0.3, 0.2), model="hertz",
                 materials=mats, mat=np.zeros(n, np.int32), wall_material=0,
                 open_faces=(False, False, False, True, False, False),
                 meshes=meshes, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=xs.copy(), v=np.zeros((n, 3)), w=np.zeros((n, 3)))
    if not gated:                              # make the gate inert (BVH-only)
        sim._mesh_occ = wp.zeros(0, dtype=wp.uint8, device=sim.device)
    for _ in range(300):
        sim.step(2e-5)
    x, vv = sim.get_state()
    return x, vv


def test_mesh_gate_is_physics_identical_to_bvh():
    xg, vg = _run(gated=True)
    xr, vr = _run(gated=False)
    assert np.array_equal(xg, xr), (
        f"gated vs BVH-only positions differ: max|dx|={np.abs(xg - xr).max():.3e}")
    assert np.array_equal(vg, vr), (
        f"gated vs BVH-only velocities differ: max|dv|={np.abs(vg - vr).max():.3e}")


def _grid_plate(c=0.1, half=0.06, ncell=6):
    """A plate of ncell^2 cells (2 tris each) centred at (c,0,c)."""
    xs = np.linspace(c - half, c + half, ncell + 1)
    zs = np.linspace(c - half, c + half, ncell + 1)
    verts, faces, idx = [], [], {}
    for i in range(ncell + 1):
        for j in range(ncell + 1):
            idx[(i, j)] = len(verts)
            verts.append((xs[i], 0.0, zs[j]))
    for i in range(ncell):
        for j in range(ncell):
            a, b, cc, d = idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]
            faces.append((a, b, cc)); faces.append((a, cc, d))
    return np.array(verts, float), np.array(faces, np.int32)


def _run_rotating(gated, every):
    """Balls on a plate ROTATING about its own centre (screw-like: ~constant
    AABB). Exercises the gate refresh on the moving-mesh path."""
    v, f = _grid_plate()
    r = 4e-3
    xs = np.array([[0.1 + dx, 0.02, 0.1 + dz]
                   for dx in (-0.03, 0.0, 0.03) for dz in (-0.03, 0.0, 0.03)], float)
    n = len(xs)
    mats = [{"E": 1e7, "nu": 0.3, "beta": 0.3, "mu": 0.3, "mu_r": 0.1}]
    meshes = [{"vertices": v, "faces": f, "material": 0,
               "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 6.0, 0.0),
               "pivot": (0.1, 0.0, 0.1)}]
    sim = DemSim(n=n, radius=r, mass=4 / 3 * np.pi * r ** 3 * 2500.0,
                 box_lo=(0, 0, 0), box_hi=(0.2, 0.3, 0.2), model="hertz",
                 materials=mats, mat=np.zeros(n, np.int32), wall_material=0,
                 open_faces=(False, False, False, True, False, False),
                 meshes=meshes, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=xs.copy(), v=np.zeros((n, 3)), w=np.zeros((n, 3)))
    sim.mesh_advance_every = every
    if not gated:
        sim._mesh_occ = wp.zeros(0, dtype=wp.uint8, device=sim.device)
        # keep it inert across _advance_meshes rebuilds too:
        sim._build_mesh_occupancy = lambda: None
    for _ in range(300):
        sim.step(2e-5)
    return sim.get_state()


def test_mesh_gate_moving_mesh_identical_to_bvh():
    for every in (1, 5):
        xg, vg = _run_rotating(gated=True, every=every)
        xr, vr = _run_rotating(gated=False, every=every)
        assert np.array_equal(xg, xr), (
            f"every={every}: moving-mesh gated vs BVH positions differ, "
            f"max|dx|={np.abs(xg - xr).max():.3e}")
        assert np.array_equal(vg, vr), (
            f"every={every}: moving-mesh gated vs BVH velocities differ, "
            f"max|dv|={np.abs(vg - vr).max():.3e}")
