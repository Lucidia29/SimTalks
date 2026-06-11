import math

import numpy as np

from scripts.mbd_ref import (
    double_pendulum_reference,
    driven_pendulum_torque,
    pendulum_period,
    pendulum_small_omega,
    slider_crank_kinematics,
)


def test_pendulum_period_small_angle_limit():
    i_pivot = 2.0
    m = 3.0
    g = 9.81
    d = 0.4
    period = pendulum_period(i_pivot, m, g, d, 1e-4)
    small_period = 2.0 * math.pi / pendulum_small_omega(i_pivot, m, g, d)
    assert abs(period - small_period) / small_period < 1e-6


def test_pendulum_period_agm_known_value():
    period = pendulum_period(1.0, 1.0, 1.0, 1.0, math.pi / 2.0)
    elliptic_k = period / 4.0
    assert abs(elliptic_k - 1.85407467730137) / 1.85407467730137 < 1e-12


def test_slider_crank_long_rod_limit():
    r = 1.0
    l = 1e6 * r
    omega = 1.7
    theta0 = 0.2
    t = np.linspace(0.0, 2.0, 41)
    kin = slider_crank_kinematics(r, l, omega, theta0, t)
    theta = theta0 + omega * t
    reduced_x = kin["x"] - l
    harmonic_x = r * np.cos(theta)
    assert np.max(np.abs(reduced_x - harmonic_x)) / r < 1e-4


def test_slider_crank_velocity_and_acceleration_match_central_difference():
    r = 0.4
    l = 1.3
    omega = 500.0
    theta0 = 0.3
    t = np.array([0.0001, 0.0007, 0.0013, 0.0019], dtype=np.float64)
    h = 1e-6

    x0 = slider_crank_kinematics(r, l, omega, theta0, t)["x"]
    xp = slider_crank_kinematics(r, l, omega, theta0, t + h)["x"]
    xm = slider_crank_kinematics(r, l, omega, theta0, t - h)["x"]
    v_fd = (xp - xm) / (2.0 * h)
    a_fd = (xp - 2.0 * x0 + xm) / (h * h)

    kin = slider_crank_kinematics(r, l, omega, theta0, t)
    assert np.max(np.abs(kin["v"] - v_fd)) / np.max(np.abs(v_fd)) < 1e-6
    assert np.max(np.abs(kin["a"] - a_fd)) / np.max(np.abs(a_fd)) < 1e-6


def test_slider_crank_dead_center_positions_are_exact():
    r = 0.25
    l = 1.5
    x0 = slider_crank_kinematics(r, l, 0.0, 0.0, 0.0)["x"]
    xpi = slider_crank_kinematics(r, l, 0.0, math.pi, 0.0)["x"]
    assert float(x0) == r + l
    assert float(xpi) == l - r


def test_driven_pendulum_torque_cardinal_angles():
    m = 2.0
    g = 9.81
    d = 0.3
    scale = m * g * d
    tau0 = driven_pendulum_torque(1.0, m, g, d, 0.0, 0.0, 0.0)
    taupi = driven_pendulum_torque(1.0, m, g, d, 0.0, math.pi, 0.0)
    tauhalf = driven_pendulum_torque(1.0, m, g, d, 0.0, math.pi / 2.0, 0.0)
    assert float(tau0) == 0.0
    assert float(taupi) == 0.0
    assert float(tauhalf) == scale


def test_double_pendulum_energy_drift_is_small():
    ref = double_pendulum_reference(
        L1=1.0,
        L2=1.0,
        m1=1.0,
        m2=1.0,
        g=9.81,
        theta1_0=0.5,
        theta2_0=-0.3,
        t_end=2.0,
        dt=1e-5,
    )
    e = ref["energy"]
    drift = np.max(np.abs(e - e[0])) / abs(e[0])
    assert drift < 1e-8


def test_double_pendulum_degenerate_first_zero_matches_single_rod_period():
    theta1_0 = 0.3
    ref = double_pendulum_reference(
        L1=1.0,
        L2=1.0,
        m1=1.0,
        m2=1e-12,
        g=9.81,
        theta1_0=theta1_0,
        theta2_0=0.0,
        t_end=0.8,
        dt=2e-5,
    )
    theta1 = ref["theta1"]
    crossing_indices = np.flatnonzero((theta1[:-1] > 0.0) & (theta1[1:] <= 0.0))
    assert crossing_indices.size >= 1
    i = int(crossing_indices[0])
    t0 = ref["t"][i]
    t1 = ref["t"][i + 1]
    y0 = theta1[i]
    y1 = theta1[i + 1]
    first_zero = t0 - y0 * (t1 - t0) / (y1 - y0)

    single_period = pendulum_period(
        I_pivot=(1.0 / 3.0) * 1.0 * 1.0**2,
        m=1.0,
        g=9.81,
        d=0.5,
        theta0=theta1_0,
    )
    assert abs(first_zero - 0.25 * single_period) / (0.25 * single_period) < 1e-3


def test_double_pendulum_rk4_convergence_order():
    coarse = double_pendulum_reference(1.0, 0.8, 1.2, 0.9, 9.81, 0.4, -0.2, 1.0, 0.004)
    medium = double_pendulum_reference(1.0, 0.8, 1.2, 0.9, 9.81, 0.4, -0.2, 1.0, 0.002)
    fine = double_pendulum_reference(1.0, 0.8, 1.2, 0.9, 9.81, 0.4, -0.2, 1.0, 0.001)

    coarse_state = np.array(
        [coarse["theta1"][-1], coarse["theta2"][-1], coarse["thetad1"][-1], coarse["thetad2"][-1]]
    )
    medium_state = np.array(
        [medium["theta1"][-1], medium["theta2"][-1], medium["thetad1"][-1], medium["thetad2"][-1]]
    )
    fine_state = np.array(
        [fine["theta1"][-1], fine["theta2"][-1], fine["thetad1"][-1], fine["thetad2"][-1]]
    )
    ratio = np.linalg.norm(coarse_state - medium_state) / np.linalg.norm(medium_state - fine_state)
    assert 8.0 <= ratio <= 32.0
