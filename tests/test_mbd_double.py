"""T0-M4: compound double pendulum vs independent generalized-coordinate
reference (Lagrangian ODE + RK4, scripts/mbd_ref.py).

Cross-formulation check: maximal coordinates + constraints (this solver)
against generalized coordinates (reference) — agreement rules out systematic
errors common to one formulation.
"""
import numpy as np

from simtalks.multibody import MbdSystem
from scripts.mbd_ref import double_pendulum_reference

G = 9.81


def _rod_inertia(m, length, u, r_axial=0.01):
    u = np.asarray(u, dtype=float)
    i_tr = m * length * length / 12.0
    i_ax = 0.5 * m * r_axial * r_axial
    return i_tr * (np.eye(3) - np.outer(u, u)) + i_ax * np.outer(u, u)


def test_t0_m4_double_pendulum_trajectory():
    l1 = l2 = 1.0
    m1 = m2 = 1.0
    th1_0, th2_0 = 0.5, -0.3
    t_end = 2.0

    u1 = np.array([np.sin(th1_0), -np.cos(th1_0), 0.0])
    u2 = np.array([np.sin(th2_0), -np.cos(th2_0), 0.0])
    tip1 = l1 * u1

    s = MbdSystem(gravity=(0.0, -G, 0.0))
    b1 = s.add_body(mass=m1, inertia=_rod_inertia(m1, l1, u1),
                    x=0.5 * l1 * u1)
    b2 = s.add_body(mass=m2, inertia=_rod_inertia(m2, l2, u2),
                    x=tip1 + 0.5 * l2 * u2)
    s.add_revolute(b1, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.add_revolute(b2, b1, point=tip1, axis=(0, 0, 1))
    s.finalize()
    e0 = s.energy()["total"]

    dt = 2e-5
    sample = 100                      # every 2e-3 s
    th1_sim, th2_sim, ts = [], [], []
    for i in range(int(t_end / dt)):
        s.step(dt)
        if (i + 1) % sample == 0:
            st = s.get_state()
            c1 = st["x"][0]
            c2 = st["x"][1]
            v1 = c1 / np.linalg.norm(c1)
            tip = 2.0 * c1            # COM1 at l1/2 along the rod
            v2 = c2 - tip
            v2 = v2 / np.linalg.norm(v2)
            th1_sim.append(np.arctan2(v1[0], -v1[1]))
            th2_sim.append(np.arctan2(v2[0], -v2[1]))
            ts.append(s.time)
    th1_sim, th2_sim, ts = map(np.asarray, (th1_sim, th2_sim, ts))

    ref = double_pendulum_reference(l1, l2, m1, m2, G, th1_0, th2_0,
                                    t_end, dt=1e-5)
    th1_ref = np.interp(ts, ref["t"], ref["theta1"])
    th2_ref = np.interp(ts, ref["t"], ref["theta2"])

    rms1 = np.sqrt(np.mean((th1_sim - th1_ref) ** 2))
    rms2 = np.sqrt(np.mean((th2_sim - th2_ref) ** 2))
    assert rms1 < 1e-3
    assert rms2 < 1e-3

    e1 = s.energy()["total"]
    assert abs(e1 - e0) / abs(e0) < 1e-3
    assert s.constraint_violation() < 1e-6
