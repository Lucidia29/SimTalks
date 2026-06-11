"""MBD core sanity: free body dynamics, gyroscopic term, API contracts.

Complements the analytic V&V suite (T0-M1..M4 in test_mbd_pendulum /
test_mbd_crank / test_mbd_double)."""
import numpy as np
import pytest

from demcore.mbd import MbdSystem


def test_free_body_ballistic():
    """No joints: COM follows the gravity parabola exactly to integrator
    order; quaternion stays normalized under spin."""
    s = MbdSystem(gravity=(0.0, -9.81, 0.0))
    s.add_body(mass=2.0, inertia=np.diag([0.1, 0.2, 0.3]),
               x=(0.0, 0.0, 0.0), v=(1.0, 4.0, 0.0), w=(3.0, 0.0, 0.0))
    s.finalize()
    dt = 1e-4
    n = 5000
    for _ in range(n):
        s.step(dt)
    st = s.get_state()
    t = s.time
    # semi-implicit Euler: x(t) = x0 + sum v_k dt with v updated first;
    # exact discrete solution differs from continuum by 0.5*g*dt*t
    x_exact = np.array([1.0 * t, 4.0 * t - 0.5 * 9.81 * t * t, 0.0])
    assert np.allclose(st["x"][0], x_exact, atol=0.5 * 9.81 * dt * t + 1e-12)
    assert abs(np.linalg.norm(st["q"][0]) - 1.0) < 1e-12


def test_torque_free_top_conservation():
    """Symmetric top, zero gravity: world angular momentum and rotational
    KE conserved (validates I_w = R I_b R^T and the gyroscopic term)."""
    s = MbdSystem(gravity=(0.0, 0.0, 0.0))
    inertia = np.diag([0.2, 0.2, 0.05])
    w0 = np.array([0.5, 0.0, 20.0])     # spin + transverse component
    s.add_body(mass=1.0, inertia=inertia, x=(0.0, 0.0, 0.0), w=w0)
    s.finalize()
    L0 = inertia @ w0                    # world frame == body frame at t=0
    e0 = 0.5 * w0 @ inertia @ w0
    dt = 1e-5
    for _ in range(20000):
        s.step(dt)
    st = s.get_state()
    from demcore.mbd.system import _quat_to_mat_np
    rot = _quat_to_mat_np(st["q"][0])
    iw = rot @ inertia @ rot.T
    L1 = iw @ st["w"][0]
    e1 = 0.5 * st["w"][0] @ iw @ st["w"][0]
    assert np.linalg.norm(L1 - L0) / np.linalg.norm(L0) < 1e-3
    assert abs(e1 - e0) / e0 < 1e-3


def test_fixed_body_immobile():
    s = MbdSystem(gravity=(0.0, -9.81, 0.0))
    s.add_body(mass=1.0, inertia=np.eye(3), x=(0.0, 1.0, 0.0), fixed=True)
    s.finalize()
    for _ in range(1000):
        s.step(1e-3)
    st = s.get_state()
    assert np.allclose(st["x"][0], [0.0, 1.0, 0.0])
    assert np.allclose(st["v"][0], 0.0)


def test_api_contracts():
    s = MbdSystem()
    with pytest.raises(ValueError):
        s.add_body(mass=0.0, inertia=np.eye(3), x=(0, 0, 0))      # massless
    with pytest.raises(ValueError):
        s.add_body(mass=1.0, inertia=np.diag([1.0, 1.0, 0.0]),
                   x=(0, 0, 0))                                    # singular
    b = s.add_body(mass=1.0, inertia=np.eye(3), x=(0, 0, 0))
    with pytest.raises(ValueError):
        s.add_revolute(MbdSystem.GROUND, b, (0, 0, 0), (0, 0, 1))  # ground on a
    with pytest.raises(RuntimeError):
        s.step(1e-3)                                               # no finalize
    s.finalize()
    with pytest.raises(RuntimeError):
        s.add_body(mass=1.0, inertia=np.eye(3), x=(0, 0, 0))
    with pytest.raises(RuntimeError):
        s.finalize()
