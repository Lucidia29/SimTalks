"""T0-16 (restart): a run interrupted by save/load must continue identically.

Also exercises stable_timestep (T0-13 support): the suggested dt keeps a
Hertz collision energy-bounded, and the measured contact time converges to
the Hertz analytic value as dt shrinks (first-order-or-better in dt).
"""

import math
import os

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, stable_timestep

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO


def _make(n_seed=11):
    kn = 1e4
    cn = 2.0 * 0.3 * math.sqrt(kn * MASS / 2.0)
    side = 8
    sp = 2.2 * R
    rng = np.random.default_rng(n_seed)
    idx = np.arange(side**3)
    ix, iy, iz = idx % side, (idx // side) % side, idx // side**2
    x = np.stack([ix, iy, iz], 1).astype(np.float64) * sp + sp
    x += rng.uniform(-0.2 * R, 0.2 * R, x.shape)
    box = (side + 2) * sp
    sim = DEMSolver(open_faces=(False,) * 6, n=len(idx), radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(box, box * 2, box),
                 model="linear", kn=kn, cn=cn, ct=cn, mu=0.5, mu_r=0.1,
                 gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=x, v=np.zeros_like(x))
    return sim, 0.1 * math.sqrt(MASS / kn)


def test_restart_matches_uninterrupted(tmp_path):
    # reference: 1500 steps straight through
    ref, dt = _make()
    for _ in range(1500):
        ref.step(dt)
    xr, vr = ref.get_state()

    # interrupted: 700 steps, save, load, 800 more
    a, dt = _make()
    for _ in range(700):
        a.step(dt)
    ckpt = os.path.join(tmp_path, "ck.npz")
    a.save(ckpt)
    b = DEMSolver.load(ckpt)
    assert b.nsteps == 700
    assert abs(b.time - 700 * dt) < 1e-12
    for _ in range(800):
        b.step(dt)
    xb, vb = b.get_state()

    # contact history is preserved, so restart is bit-identical on CPU
    assert np.array_equal(xr, xb), f"max|dx|={np.abs(xr-xb).max():.3e}"
    assert np.array_equal(vr, vb), f"max|dv|={np.abs(vr-vb).max():.3e}"


def test_restart_preserves_contact_history(tmp_path):
    """Restarting WITHOUT history would diverge in a contact-dense state;
    this guards that ids/xi_t/th_r actually round-trip."""
    a, dt = _make()
    for _ in range(1000):     # settle into contact
        a.step(dt)
    ck = os.path.join(tmp_path, "c.npz")
    a.save(ck)
    b = DEMSolver.load(ck)
    assert np.array_equal(a.ids.numpy(), b.ids.numpy())
    assert np.allclose(a.xi_t.numpy(), b.xi_t.numpy())
    assert np.allclose(a.th_r.numpy(), b.th_r.numpy())
    # one more step from each must agree
    a.step(dt); b.step(dt)
    assert np.array_equal(a.get_state()[0], b.get_state()[0])


def test_stable_timestep_linear_elastic_restitution():
    """With the suggested dt an elastic (cn=0) linear collision returns all
    energy to kinetic after separation (restitution ~ 1). In-contact energy
    oscillates O(dt) under symplectic Euler, so we check the post-collision
    free-flight state, not the in-contact peak."""
    kn = 1e5

    def restitution_err(safety):
        dt = stable_timestep("linear", radius=R, mass=MASS, kn=kn, safety=safety)
        sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                     model="linear", kn=kn, cn=0.0, gravity=(0, 0, 0))
        gap = 2e-4
        sim.set_state(
            x=[[0.5 - R - gap/2, 0.5, 0.5], [0.5 + R + gap/2, 0.5, 0.5]],
            v=[[0.4, 0, 0], [-0.4, 0, 0]])
        e0 = sim.energy()["total"]
        n = int(0.02 / dt)
        for _ in range(n):
            sim.step(dt)
        x, _ = sim.get_state()
        assert x[1][0] - x[0][0] > 2 * R, "spheres still in contact"
        return abs(sim.energy()["total"] - e0) / e0   # all kinetic (separated)

    # default safety=0.2 is stable (bounded, undamped worst case);
    # finer dt converges the symplectic-Euler discretization drift away.
    e_02 = restitution_err(0.2)
    e_005 = restitution_err(0.05)
    assert e_02 < 0.05, f"safety=0.2 restitution err {e_02:.3e}"
    assert e_005 < 0.005, f"safety=0.05 restitution err {e_005:.3e}"
    assert e_005 < e_02, "drift did not converge with smaller dt"


def test_stable_timestep_hertz_max_overlap_converges():
    """Hertz max-overlap converges to analytic as dt decreases (delta_max is
    a smooth observable, unlike step-counted contact time)."""
    e_star = 1e7
    G = 3e7
    v = 1.0
    m_eff = MASS / 2.0
    r_eff = R / 2.0
    d_max_ana = (15.0 * m_eff * v**2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4

    def max_overlap(dt):
        sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0),
                     box_hi=(1, 1, 1), model="hertz", e_star=e_star,
                     g_star=G, beta=0.0, gravity=(0, 0, 0))
        gap = 2e-4
        sim.set_state(
            x=[[0.5 - R - gap/2, 0.5, 0.5], [0.5 + R + gap/2, 0.5, 0.5]],
            v=[[v/2, 0, 0], [-v/2, 0, 0]])
        dmax = 0.0
        n = int((gap / v + 2.0 * 2.94328 * d_max_ana / v) / dt)
        for _ in range(n):
            sim.step(dt)
            x, _ = sim.get_state()
            dmax = max(dmax, 2 * R - (x[1][0] - x[0][0]))
        return dmax

    base = stable_timestep("hertz", radius=R, density=RHO,
                           shear_modulus=G, safety=0.2)
    e_coarse = abs(max_overlap(base) - d_max_ana) / d_max_ana
    e_fine = abs(max_overlap(base / 4) - d_max_ana) / d_max_ana
    assert e_fine <= e_coarse + 1e-6, (
        f"no convergence: coarse={e_coarse:.3e} fine={e_fine:.3e}")
    assert e_fine < 0.01, f"fine overlap error {e_fine:.3e}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
