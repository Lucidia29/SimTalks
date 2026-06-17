"""MBD core sanity: free body dynamics, gyroscopic term, API contracts.

Complements the analytic V&V suite (T0-M1..M4 in test_mbd_pendulum /
test_mbd_crank / test_mbd_double)."""
import numpy as np
import pytest

from simtalks.multibody import MbdSystem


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
    from simtalks.multibody.system import _quat_to_mat_np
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
    with pytest.raises(ValueError):
        s.add_body(mass=1.0, inertia=np.eye(3), x=(0, 0, 0),
                   v=(1.0, 0.0, 0.0), fixed=True)   # fixed + velocity drifts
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


def test_spherical_pendulum_energy():
    """3D spherical pendulum (out-of-plane velocity): energy conserved and
    the pivot distance locked — exercises the standalone spherical joint."""
    s = MbdSystem(gravity=(0.0, -9.81, 0.0))
    length = 1.0
    u = np.array([np.sin(0.8), -np.cos(0.8), 0.0])
    com = 0.5 * length * u
    inertia = (1.0 * length ** 2 / 12.0) * (np.eye(3) - np.outer(u, u)) \
        + 5e-5 * np.outer(u, u)
    # out-of-plane swing; v = w x r keeps the initial state consistent with
    # the velocity-level constraint (no Baumgarte transient at t=0)
    w0 = np.array([0.5, 0.3, 2.0])
    b = s.add_body(mass=1.0, inertia=inertia, x=com, v=np.cross(w0, com),
                   w=w0)
    s.add_spherical(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0))
    s.finalize()
    e0 = s.energy()["total"]
    d0 = np.linalg.norm(s.get_state()["x"][0])
    for _ in range(20000):
        s.step(1e-4)
    e1 = s.energy()["total"]
    d1 = np.linalg.norm(s.get_state()["x"][0])
    assert abs(e1 - e0) / abs(e0) < 1e-3
    assert abs(d1 - d0) < 1e-6           # COM stays on the sphere
    assert s.constraint_violation() < 1e-6


def test_driver_nyquist_guard():
    """Per-step driver rotation must stay well below pi (unwrap aliasing)."""
    s = MbdSystem(gravity=(0.0, 0.0, 0.0))
    b = s.add_body(mass=1.0, inertia=np.eye(3), x=(0, 0, 0))
    s.add_revolute(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.add_angle_driver(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1),
                       omega=100.0)
    s.finalize()
    with pytest.raises(ValueError):
        s.step(0.1)            # 100 * 0.1 = 10 rad/step >> guard
    s.step(1e-3)               # 0.1 rad/step is fine


def test_driver_accel_nyquist_guard():
    """With angular acceleration the instantaneous rate omega + accel*t grows;
    the Nyquist guard re-checks it each step, not just the base omega."""
    s = MbdSystem(gravity=(0.0, 0.0, 0.0))
    b = s.add_body(mass=1.0, inertia=np.eye(3), x=(0, 0, 0))
    s.add_revolute(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.add_angle_driver(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1),
                       omega=0.0, accel=5.0e4)
    s.finalize()
    dt = 1e-3
    s.step(dt)                 # rate ~0 at t=0, fine
    with pytest.raises(ValueError):
        for _ in range(100):   # rate climbs to 5e4*t; trips once rate*dt > 1.5
            s.step(dt)


def test_baumgarte_gain_guard():
    """Baumgarte feedback is integrated explicitly; alpha*dt above ~0.83 NaNs.
    A loud guard trips well below that (mirrors the driver Nyquist guard), so a
    too-stiff gain fails fast instead of silently producing NaN state."""
    def pend():
        s = MbdSystem(gravity=(0.0, -9.81, 0.0))
        b = s.add_body(mass=1.0, inertia=np.diag([0.01, 0.01, 0.34]),
                       x=(0.5, 0.0, 0.0))
        s.add_revolute(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
        return s.finalize()

    # default factor 0.2 and the documented sweep ceiling 0.5 both pass
    pend().step(1e-4)
    pend().step(1e-4, alpha=0.5 / 1e-4, beta=0.5 / 1e-4)
    # too-stiff factor and explicit gains both raise
    s = MbdSystem(gravity=(0.0, -9.81, 0.0), baumgarte_factor=0.9)
    b = s.add_body(mass=1.0, inertia=np.diag([0.01, 0.01, 0.34]), x=(0.5, 0, 0))
    s.add_revolute(b, MbdSystem.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.finalize()
    with pytest.raises(ValueError):
        s.step(1e-4)
    with pytest.raises(ValueError):
        pend().step(1e-4, alpha=0.7 / 1e-4, beta=0.7 / 1e-4)
