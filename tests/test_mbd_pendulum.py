"""T0-M1 / T0-M2: physical pendulum against analytic references.

T0-M1  large-amplitude period (elliptic integral) + energy + drift audit
T0-M2  constant-speed driver: motor torque multiplier vs rigid-body analytic
       (multiplier correctness is the foundation the DEM force-feedback
       audit trail stands on)

References from scripts/mbd_ref.py (codex_D01, provenance register #21).
Criteria provenance: docs/mbd_m0_design.md §6; |phi| bound documented from
the Baumgarte settling level at dt=1e-4 (see design doc, loosened from the
draft 1e-8 with reason recorded).
"""
import numpy as np

from simtalks.multibody import MbdSystem
from scripts.mbd_ref import (
    pendulum_period,
    driven_pendulum_torque,
)

G = 9.81


def _rod_inertia(m, length, u, r_axial=0.01):
    """Slender-rod inertia about COM, rod direction u (world frame at t=0),
    finite axial term to keep the tensor invertible."""
    u = np.asarray(u, dtype=float)
    i_tr = m * length * length / 12.0
    i_ax = 0.5 * m * r_axial * r_axial
    return i_tr * (np.eye(3) - np.outer(u, u)) + i_ax * np.outer(u, u)


def _hinged_rod(theta0, length=1.0, mass=1.0):
    """Uniform rod hinged at the origin, displaced theta0 from the downward
    vertical in the xy-plane, at rest. Returns (system, body_id)."""
    d = length / 2.0
    u = np.array([np.sin(theta0), -np.cos(theta0), 0.0])
    s = MbdSystem(gravity=(0.0, -G, 0.0))
    b = s.add_body(mass=mass, inertia=_rod_inertia(mass, length, u), x=d * u)
    s.add_revolute(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0),
                   axis=(0.0, 0.0, 1.0))
    return s, b


def test_t0_m1_pendulum_period_and_energy():
    length = mass = 1.0
    theta0 = np.deg2rad(60.0)
    d = length / 2.0
    i_pivot = mass * length * length / 3.0
    t_ana = pendulum_period(i_pivot, mass, G, d, theta0)

    s, _ = _hinged_rod(theta0, length, mass)
    s.finalize()
    e0 = s.energy()["total"]

    dt = 1e-4
    n_steps = int(10.2 * t_ana / dt)
    thetas, times = [], []
    for i in range(n_steps):
        s.step(dt)
        if i % 10 == 0:
            c = s.get_state()["x"][0]
            thetas.append(np.arctan2(c[0], -c[1]))
            times.append(s.time)
    thetas = np.asarray(thetas)
    times = np.asarray(times)

    # period from upward zero crossings, linear interpolation
    cross = []
    for i in range(1, len(thetas)):
        if thetas[i - 1] < 0.0 <= thetas[i]:
            f = thetas[i - 1] / (thetas[i - 1] - thetas[i])
            cross.append(times[i - 1] + f * (times[i] - times[i - 1]))
    assert len(cross) >= 10
    t_sim = np.diff(cross).mean()
    assert abs(t_sim - t_ana) / t_ana < 5e-3          # observed ~1e-6

    e1 = s.energy()["total"]
    assert abs(e1 - e0) / abs(e0) < 1e-3              # observed ~1e-4

    # amplitude preserved (no spurious damping from the constraint solve)
    assert abs(thetas.max() - theta0) < 1e-3
    assert abs(thetas.min() + theta0) < 1e-3

    # Baumgarte-stabilized position drift at dt=1e-4 (settles ~3.5e-7)
    assert s.constraint_violation() < 1e-6


def test_t0_m2_driver_torque_multiplier():
    length = mass = 1.0
    d = length / 2.0
    omega = 3.0
    u0 = np.array([0.0, -1.0, 0.0])

    s = MbdSystem(gravity=(0.0, -G, 0.0))
    b = s.add_body(mass=mass, inertia=_rod_inertia(mass, length, u0),
                   x=d * u0)
    s.add_revolute(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0),
                   axis=(0.0, 0.0, 1.0))
    jd = s.add_angle_driver(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0),
                            axis=(0.0, 0.0, 1.0), omega=omega)
    s.finalize()

    dt = 1e-4
    i_pivot = mass * length * length / 3.0
    sim_tau, ana_tau = [], []
    for i in range(int(2.0 / dt)):
        s.step(dt)
        if i % 50 == 0 and i > 100:        # skip the Baumgarte settling
            sim_tau.append(s.joint_multipliers(jd)[0])
            ana_tau.append(driven_pendulum_torque(
                i_pivot, mass, G, d, omega, 0.0, s.time))
    sim_tau = np.asarray(sim_tau)
    ana_tau = np.asarray(ana_tau)
    scale = mass * G * d
    rms = np.sqrt(np.mean((sim_tau - ana_tau) ** 2)) / scale
    assert rms < 1e-2                                  # observed ~2e-4
    assert s.constraint_violation() < 1e-6


def test_t0_m2b_driver_inertial_torque():
    """T0-M2 only tests the gravity-balance branch (constant omega, zero
    angular acceleration, so the motor never supplies inertial torque) — A
    review HIGH #2. Here gravity is off and the driver tracks a constant
    angular acceleration about a principal axis: the multiplier must equal the
    pure inertial torque I_axis * accel, with no gravity or gyroscopic term to
    hide behind. Distinct principal moments make it a wrong-component witness.

    Run Baumgarte-OFF (alpha = beta = 0): with stabilization on, the position
    feedback drags the body onto the commanded trajectory and the multiplier
    converges to I_zz*accel even when the f'' = accel term in gamma is wrong —
    the same masking A flagged. Consistent ICs (theta = theta_dot = 0 at t = 0)
    make the unstabilized run start clean, so the multiplier reflects gamma
    alone. The body is fully constrained (revolute 5 + driver 1 = 6), so the
    driver multiplier is exactly the axial torque needed: I_zz * accel."""
    izz, accel = 0.2, 2.0
    inertia = np.diag([0.3, 0.5, izz])          # drive z; izz != ixx, iyy
    s = MbdSystem(gravity=(0.0, 0.0, 0.0))
    b = s.add_body(mass=1.0, inertia=inertia, x=(0.0, 0.0, 0.0))
    s.add_revolute(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0),
                   axis=(0.0, 0.0, 1.0))
    jd = s.add_angle_driver(b, MbdSystem.GROUND, point=(0.0, 0.0, 0.0),
                            axis=(0.0, 0.0, 1.0), omega=0.0, accel=accel)
    s.finalize()

    dt = 1e-4
    tau = []
    for i in range(int(0.2 / dt)):
        s.step(dt, alpha=0.0, beta=0.0)         # no stabilization: pin gamma
        if i % 50 == 0 and i > 10:
            tau.append(s.joint_multipliers(jd)[0])
    tau = np.asarray(tau)
    tau_ana = izz * accel                        # tau_z = I_zz * theta_ddot
    assert np.max(np.abs(tau - tau_ana)) / abs(tau_ana) < 1e-2   # observed ~1e-4
    # Baumgarte-off, so the angle drifts only by integrator truncation when
    # gamma is right (~2e-5 here); a wrong f'' sends theta the wrong way and
    # the violation grows to O(accel*T^2) ~ 1e-1 — this bound separates them.
    assert s.constraint_violation() < 1e-4
