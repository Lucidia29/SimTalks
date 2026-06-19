"""F3 core hook (sim.py): per-vertex deformable-mesh surface velocity.

Validates the contact-kernel velocity hook A added for the FEM F3 coupler,
independently of any coupler:
  1. a UNIFORM per-vertex velocity field is equivalent to the rigid mesh
     velocity table (same drag on a resting sphere) — weights sum to 1, buffer
     is read, applied correctly;
  2. a NON-UNIFORM field (only the far vertex moving, 3*V) drags a sphere sitting
     over the triangle CENTROID like a rigid V (the 1/3 barycentric weight),
     proving per-vertex interpolation actually reads the field with the right
     weights — not uniform, not zero;
  3. velocity matters: a deformable surface at rest does NOT drag (sanity).

Default (deformable flag 0) is exercised by the whole mesh-contact regression;
here we drive the flag on.
"""
import math

import numpy as np
import warp as wp

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e5
CN = 2.0 * 0.5 * math.sqrt(KN * MASS)


def _plate_quad():
    """Two-triangle flat plate in XZ at y=0, normal +Y."""
    s = 2.0
    v = np.array([[-s, 0, -s], [s, 0, -s], [s, 0, s], [-s, 0, s]], dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return v, f


def _triangle():
    """Single triangle in XZ at y=0, normal +Y; centroid at (0,0,-1/3)."""
    v = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    return v, f, np.array([0.0, 0.0, -1.0 / 3.0])


def _sim(V, F, x0):
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS,
                 box_lo=(-5, -1, -5), box_hi=(5, 5, 5),
                 model="linear", kn=KN, cn=CN, ct=CN, mu=0.5,
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[x0], v=[[0, 0, 0]])
    for _ in range(4000):           # settle on the static floor
        sim.step(2e-5)
    return sim


def _set_rigid(sim, Vx):
    sim._mesh_vels = wp.array([[Vx, 0.0, 0.0]], dtype=wp.vec3, device=sim.device)


def _set_pervertex(sim, per_vertex_vel):
    vv, _off = sim.vertex_velocity_buffer()
    a = vv.numpy()
    a[:] = np.asarray(per_vertex_vel, dtype=a.dtype)
    sim._mesh_vert_vel = wp.array(a, dtype=wp.vec3, device=sim.device)
    sim.mark_mesh_deformable(0)


def _drag(sim, steps=8000):
    for _ in range(steps):
        sim.step(2e-5)
    _x, v = sim.get_state()
    return float(v[0][0])


def test_uniform_pervertex_equals_rigid():
    """Uniform per-vertex velocity (Vx,0,0) drags identically to the rigid table."""
    V, F = _plate_quad()
    Vx = 0.5

    s_rigid = _sim(V, F, [0.0, R, 0.0]); _set_rigid(s_rigid, Vx)
    s_def = _sim(V, F, [0.0, R, 0.0]); _set_pervertex(s_def, [[Vx, 0, 0]] * 4)

    vx_rigid = _drag(s_rigid)
    vx_def = _drag(s_def)
    assert vx_rigid > 0.05, f"rigid floor failed to drag: {vx_rigid:.4f}"
    # identical physics; only the velocity source differs (rigid table vs
    # per-vertex interp). Tiny fp differences from w0+u+v != 1 exactly.
    assert abs(vx_def - vx_rigid) < 1e-3, \
        f"uniform per-vertex {vx_def:.6f} != rigid {vx_rigid:.6f}"


def test_centroid_interpolation_weight():
    """Sphere over the centroid; only the far vertex moves at 3*V -> the 1/3
    barycentric weight makes the surface velocity V there. Drag must track a
    rigid V, not 3V and not 0 (proves weighted per-vertex read)."""
    V, F, cen = _triangle()
    Vx = 0.5
    steps = 1500   # short: sphere stays near the centroid, weights ~1/3 each

    s_field = _sim(V, F, (cen + [0, R, 0]).tolist())
    _set_pervertex(s_field, [[0, 0, 0], [0, 0, 0], [3 * Vx, 0, 0]])  # avg@centroid = (Vx,0,0)
    s_ref1 = _sim(V, F, (cen + [0, R, 0]).tolist()); _set_rigid(s_ref1, Vx)
    s_ref3 = _sim(V, F, (cen + [0, R, 0]).tolist()); _set_rigid(s_ref3, 3 * Vx)

    vx_field = _drag(s_field, steps)
    vx_ref1 = _drag(s_ref1, steps)
    vx_ref3 = _drag(s_ref3, steps)
    assert vx_ref1 > 0.01, f"reference drag too small: {vx_ref1:.4f}"
    # field tracks the 1/3-weighted V (close to ref1), clearly below 3V (ref3)
    assert abs(vx_field - vx_ref1) < 0.25 * vx_ref1, \
        f"centroid field {vx_field:.4f} not ~ rigid V {vx_ref1:.4f}"
    assert vx_field < 0.5 * (vx_ref1 + vx_ref3), \
        f"centroid field {vx_field:.4f} too close to 3V {vx_ref3:.4f}"


def test_deformable_at_rest_does_not_drag():
    """A deformable surface with zero per-vertex velocity drags nothing."""
    V, F = _plate_quad()
    s = _sim(V, F, [0.0, R, 0.0])
    _set_pervertex(s, [[0, 0, 0]] * 4)
    assert abs(_drag(s)) < 1e-3, "rest deformable surface should not drag"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
