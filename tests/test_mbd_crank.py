"""T0-M3: slider-crank mechanism vs closed-form kinematics.

Exercises the full M0 joint library in one closed loop: 3x revolute +
prismatic + angle driver. The planar mechanism built from spatial joints is
intentionally redundant (consistent) — this is the regression test for the
regularized Schur solve handling redundancy.

Reference: scripts/mbd_ref.py slider_crank_kinematics (codex_D01).
"""
import numpy as np

from simtalks.multibody import MBDSolver
from scripts.mbd_ref import slider_crank_kinematics


def _rod_inertia(m, length, u, r_axial=0.01):
    u = np.asarray(u, dtype=float)
    i_tr = m * length * length / 12.0
    i_ax = 0.5 * m * r_axial * r_axial
    return i_tr * (np.eye(3) - np.outer(u, u)) + i_ax * np.outer(u, u)


def test_t0_m3_slider_crank_kinematics():
    r, l = 0.3, 1.0
    omega = 2.0 * np.pi
    ex = np.array([1.0, 0.0, 0.0])
    a_pt = np.array([r, 0.0, 0.0])           # crank pin at theta0 = 0
    b_pt = np.array([r + l, 0.0, 0.0])       # slider pin

    s = MBDSolver(gravity=(0.0, 0.0, 0.0))
    crank = s.add_body(mass=1.0, inertia=_rod_inertia(1.0, r, ex),
                       x=a_pt / 2.0)
    rod = s.add_body(mass=1.0, inertia=_rod_inertia(1.0, l, ex),
                     x=(a_pt + b_pt) / 2.0)
    slider = s.add_body(mass=1.0, inertia=np.diag([1e-3] * 3), x=b_pt)
    s.add_revolute(crank, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.add_revolute(rod, crank, point=a_pt, axis=(0, 0, 1))
    s.add_revolute(slider, rod, point=b_pt, axis=(0, 0, 1))
    s.add_prismatic(slider, MBDSolver.GROUND, point=b_pt, axis=(1, 0, 0))
    s.add_angle_driver(crank, MBDSolver.GROUND, point=(0, 0, 0),
                       axis=(0, 0, 1), omega=omega)
    s.finalize()

    dt = 1e-4
    xs, vs, ts = [], [], []
    for i in range(int(2.0 / dt)):           # two revolutions
        s.step(dt)
        if i % 20 == 0:
            st = s.get_state()
            xs.append(st["x"][slider][0])
            vs.append(st["v"][slider][0])
            ts.append(s.time)
    xs, vs, ts = map(np.asarray, (xs, vs, ts))

    ref = slider_crank_kinematics(r, l, omega, 0.0, ts)
    x_scale = r                                # stroke amplitude
    v_scale = r * omega
    a_scale = r * omega * omega

    assert np.sqrt(np.mean((xs - ref["x"]) ** 2)) / x_scale < 1e-4
    assert np.sqrt(np.mean((vs - ref["v"]) ** 2)) / v_scale < 1e-3

    # acceleration via central differences of the sampled sim velocity
    a_fd = (vs[2:] - vs[:-2]) / (ts[2:] - ts[:-2])
    assert np.sqrt(np.mean((a_fd - ref["a"][1:-1]) ** 2)) / a_scale < 1e-2

    # exact stroke limits: x in [l - r, l + r]
    assert abs(xs.max() - (l + r)) < 1e-4
    assert abs(xs.min() - (l - r)) < 1e-4

    # transverse escape and constraint drift stay bounded
    st = s.get_state()
    assert abs(st["x"][slider][1]) < 1e-6
    assert abs(st["x"][slider][2]) < 1e-6
    assert s.constraint_violation() < 1e-6
