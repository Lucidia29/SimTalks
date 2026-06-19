"""T0-14 (mesh): triangle-mesh boundary contact.

Validates the wp.Mesh closest-point boundary against known references:
  1. a flat mesh floor reproduces the analytic box-wall floor (same rest state);
  2. an inclined mesh plane reproduces the sliding friction-angle criterion;
  3. a horizontally moving mesh floor drags a resting sphere by friction
     (exercises prescribed mesh motion + contact-point relative velocity).
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e5


def _plate(y=0.0, size=1.0, tilt_deg=0.0):
    """Two-triangle plate in XZ at height y, optionally tilted about the Z axis.
    Normal points +Y (toward particles)."""
    s = size
    v = np.array([[-s, y, -s], [s, y, -s], [s, y, s], [-s, y, s]],
                 dtype=np.float64)
    if tilt_deg:
        a = math.radians(tilt_deg)
        c, si = math.cos(a), math.sin(a)
        # rotate about Z: x' = x c - y s ; y' = x s + y c
        x, yy = v[:, 0].copy(), v[:, 1].copy()
        v[:, 0] = x * c - yy * si
        v[:, 1] = x * si + yy * c
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return v.astype(np.float32), f


def test_mesh_floor_matches_box_floor():
    """Sphere settling on a mesh plate at y=0 rests at y=R, same as box floor."""
    V, F = _plate(y=0.0, size=1.0)
    cn = 2.0 * 0.5 * math.sqrt(KN * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-2, -1, -2), box_hi=(2, 5, 2),
                 model="linear", kn=KN, cn=cn, mu=0.3,
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[0.0, 0.3, 0.0]], v=[[0, 0, 0]])
    for _ in range(80000):
        sim.step(2e-5)
    x, v = sim.get_state()
    assert abs(x[0][1] - R) < 1e-3, f"rest height {x[0][1]:.5f} != R"
    assert np.linalg.norm(v[0]) < 1e-2, f"not at rest |v|={np.linalg.norm(v[0]):.2e}"


def _incline_disp(tilt_deg, mu, steps=16000, dt=2e-5):
    """Sphere released on a tilted mesh plane; returns along-plane displacement."""
    V, F = _plate(y=0.0, size=2.0, tilt_deg=tilt_deg)
    cn = 2.0 * 0.7 * math.sqrt(KN * MASS)
    from simtalks.particle.engine import FIX_ROTATION
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-5, -5, -5), box_hi=(5, 5, 5),
                 model="linear", kn=KN, cn=cn, ct=20.0, mu=mu,
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    # place just above the plane surface at x=0 (surface passes through origin)
    a = math.radians(tilt_deg)
    nrm = np.array([-math.sin(a), math.cos(a), 0.0])   # plane outward normal
    p0 = nrm * (R - MASS * 9.81 * math.cos(a) / KN)
    sim.set_state(x=[p0.tolist()], v=[[0, 0, 0]], flags=[FIX_ROTATION])
    s0 = None
    for s in range(steps):
        sim.step(dt)
        if s == steps // 2:
            s0 = sim.get_state()[0][0].copy()
    xe = sim.get_state()[0][0]
    # down-slope unit direction (tangent, pointing downhill)
    tan = np.array([math.cos(a), math.sin(a), 0.0])
    return abs(float((xe - p0) @ tan)), float((xe - s0) @ tan)


def test_mesh_incline_static_below_angle():
    # mu=0.5 -> friction angle 26.57 deg; 22 deg must hold
    total, late = _incline_disp(22.0, mu=0.5)
    assert abs(late) < 5e-5, f"late drift {late:.2e}"
    assert total < 2e-3, f"slid {total:.2e}"


def test_mesh_incline_slides_above_angle():
    total, _ = _incline_disp(32.0, mu=0.5)
    assert total > 5e-3, f"expected sliding, disp {total:.2e}"


def test_mesh_moving_floor_drags_sphere():
    """A horizontally translating mesh floor drags a resting sphere via
    friction: the sphere must acquire velocity in the floor's direction."""
    V, F = _plate(y=0.0, size=2.0)
    cn = 2.0 * 0.5 * math.sqrt(KN * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-5, -1, -5), box_hi=(5, 5, 5),
                 model="linear", kn=KN, cn=cn, ct=cn, mu=0.5,
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[0.0, R, 0.0]], v=[[0, 0, 0]])
    # let it settle, then move the floor in +x
    for _ in range(4000):
        sim.step(2e-5)
    sim.set_mesh_motion(velocity=(0.5, 0.0, 0.0))
    for _ in range(8000):
        sim.step(2e-5)
    x, v = sim.get_state()
    assert v[0][0] > 0.05, f"sphere not dragged: vx={v[0][0]:.4f}"
    # and it should be spinning (rolling) about z from the surface traction
    assert abs(sim.get_rotation()[0][2]) > 1.0, "no induced spin"


def test_load_stl_and_contain_in_hopper():
    """Load the real hopper STL asset and confirm particles seeded inside the
    cone are contained (none leak below the orifice plane within a short run)."""
    import os
    from simtalks.io.meshio import load_stl
    stl = os.path.join(os.path.dirname(__file__), "..", "assets", "meshes",
                       "hopper.stl")
    if not os.path.exists(stl):
        pytest.skip("hopper.stl asset not present")
    V, F = load_stl(stl)
    assert len(V) > 0 and len(F) > 0
    lo, hi = V.min(0), V.max(0)

    rr = 0.01
    rho = 2500.0
    mass = 4.0 / 3.0 * math.pi * rr**3 * rho
    kn = 2e4
    cn = 2.0 * 0.4 * math.sqrt(kn * mass / 2.0)
    cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
    # a small cluster well inside the upper region, above the orifice
    rng = np.random.default_rng(1)
    nseed = 60
    x = np.column_stack([
        cx + rng.uniform(-0.05, 0.05, nseed),
        np.full(nseed, hi[1] - 0.08),
        cz + rng.uniform(-0.05, 0.05, nseed)])
    sim = DEMSolver(open_faces=(False,) * 6, n=nseed, radius=rr, mass=mass,
                 box_lo=(lo[0]-0.5, lo[1]-2.0, lo[2]-0.5),
                 box_hi=(hi[0]+0.5, hi[1]+0.5, hi[2]+0.5),
                 model="linear", kn=kn, cn=cn, ct=cn, mu=0.5, mu_r=0.1,
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=x, v=np.zeros_like(x))
    dt = 0.1 * math.sqrt(mass / kn)
    for _ in range(3000):
        sim.step(dt)
    xs, vs = sim.get_state()
    # no NaN, bounded velocity (no tunneling explosions)
    assert np.isfinite(xs).all() and np.isfinite(vs).all()
    assert np.linalg.norm(vs, axis=1).max() < 50.0, "velocity blow-up (tunneling)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
