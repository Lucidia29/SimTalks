"""Bond shear/bending corotation (BACKLOG review_d6).

The parallel-bond shear force and bending moment are material vectors embedded
in the bond; they must COROTATE with the bond as it moves. The old kernel only
re-projected them onto the plane perpendicular to the current normal each step.

Re-projection happens to approximate the bond-AXIS TILT well (a vector
projected onto a slowly tilting plane tracks the tilt to leading order), so
that case is only ~O(omega*dt) off. But projection misses the TWIST about the
bond axis entirely: a vector already in the plane is unchanged by projection,
so when the material spins about n the stored shear does not follow it. The
corotation term n*(w_mean . n) fixes exactly this.

Discriminating test: pre-load a y-shear on an x-aligned bond and twist the
material 90 deg about x. Corotation carries the shear into +z; projection-only
leaves it in y. The momentum test guards that the fix stays antisymmetric.
"""
import math

import numpy as np
import warp as wp

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = RHO * 4.0 / 3.0 * math.pi * R ** 3


def _bonded_pair(a):
    """Two spheres at +/- a on x, bonded, no contact (gap > 0), strong bonds."""
    sim = DEMSolver(n=2, radius=R, mass=MASS, box_lo=(-1, -1, -1),
                 box_hi=(1, 1, 1), model="linear", kn=1e6, cn=0.0,
                 bond_kn=1e8, bond_sigma_c=1e30, bond_tau_c=1e30,
                 gravity=(0, 0, 0), open_faces=(False,) * 6)
    sim.set_state(x=[[-a, 0, 0], [a, 0, 0]], v=[[0, 0, 0], [0, 0, 0]])
    nb = sim.bond_particles(gap_factor=0.3)
    assert nb >= 1
    return sim


def _preload_shear(sim, f0):
    """Write an antisymmetric transverse (y) shear into the bond state."""
    bid = sim.b_ids.numpy()
    bfs = sim.b_fs.numpy()
    s0 = int(np.where(bid[0] == 1)[0][0])
    s1 = int(np.where(bid[1] == 0)[0][0])
    bfs[0, s0] = [0.0, f0, 0.0]
    bfs[1, s1] = [0.0, -f0, 0.0]
    sim.b_fs = wp.array(bfs, dtype=wp.vec3, device=sim.device)
    return s0


def test_shear_corotates_with_twist():
    """Twisting an x-bond 90 deg about x carries a y-shear into z (projection-
    only would leave it in y). This isolates the n*(w.n) corotation term."""
    a = 0.0105
    f0 = 1.0
    omega = 200.0
    dt = 1e-5
    sim = _bonded_pair(a)
    s0 = _preload_shear(sim, f0)

    quarter = int((math.pi / 2 / omega) / dt)
    xfix = np.array([[-a, 0, 0], [a, 0, 0]], np.float32)
    zerov = np.zeros((2, 3), np.float32)
    wtwist = np.array([[omega, 0, 0], [omega, 0, 0]], np.float32)
    for _ in range(quarter):
        sim.x = wp.array(xfix, dtype=wp.vec3, device=sim.device)
        sim.v = wp.array(zerov, dtype=wp.vec3, device=sim.device)
        sim.w = wp.array(wtwist, dtype=wp.vec3, device=sim.device)
        sim.step(dt)

    fs = sim.b_fs.numpy()[0, s0]
    assert abs(fs[2] - f0) < 0.05 * f0, f"shear did not corotate with twist: {fs}"
    assert abs(fs[1]) < 0.05 * f0
    assert abs(np.linalg.norm(fs) - f0) < 0.05 * f0


def test_bending_corotates_with_twist():
    """Same twist test on the bending moment vector (b_mb)."""
    a = 0.0105
    m0 = 1.0
    omega = 200.0
    dt = 1e-5
    sim = _bonded_pair(a)
    bid = sim.b_ids.numpy()
    bmb = sim.b_mb.numpy()
    s0 = int(np.where(bid[0] == 1)[0][0])
    s1 = int(np.where(bid[1] == 0)[0][0])
    bmb[0, s0] = [0.0, m0, 0.0]
    bmb[1, s1] = [0.0, -m0, 0.0]
    sim.b_mb = wp.array(bmb, dtype=wp.vec3, device=sim.device)

    quarter = int((math.pi / 2 / omega) / dt)
    xfix = np.array([[-a, 0, 0], [a, 0, 0]], np.float32)
    zerov = np.zeros((2, 3), np.float32)
    wtwist = np.array([[omega, 0, 0], [omega, 0, 0]], np.float32)
    for _ in range(quarter):
        sim.x = wp.array(xfix, dtype=wp.vec3, device=sim.device)
        sim.v = wp.array(zerov, dtype=wp.vec3, device=sim.device)
        sim.w = wp.array(wtwist, dtype=wp.vec3, device=sim.device)
        sim.step(dt)

    mb = sim.b_mb.numpy()[0, s0]
    assert abs(mb[2] - m0) < 0.05 * m0, f"bending did not corotate: {mb}"
    assert abs(np.linalg.norm(mb) - m0) < 0.05 * m0


def test_corotation_preserves_pair_antisymmetry():
    """Both bond copies stay equal-and-opposite after corotation (Newton III:
    bond force/moment net to zero over the free pair -> momentum conserved)."""
    a = 0.0105
    sim = _bonded_pair(a)
    _preload_shear(sim, 0.7)
    sim.w = wp.array(np.array([[5.0, 3.0, 8.0], [5.0, 3.0, 8.0]], np.float32),
                     dtype=wp.vec3, device=sim.device)
    p0, l0 = sim.momentum()
    for _ in range(2000):
        sim.step(1e-5)
    p1, l1 = sim.momentum()
    xs, vs = sim.get_state()
    assert np.isfinite(xs).all() and np.isfinite(vs).all()
    assert np.linalg.norm(p1 - p0) < 1e-9 + 1e-6 * np.linalg.norm(p0)
    assert np.linalg.norm(l1 - l0) < 0.02 * np.linalg.norm(l0) + 1e-12
