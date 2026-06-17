"""Analytic reference solutions for MBD verification tests.

The functions in this module are intentionally independent from simtalks.multibody.
They provide textbook reference values for V&V tests and use only NumPy plus
the Python standard library.
"""

from __future__ import annotations

import math

import numpy as np


def _complete_elliptic_k_agm(k: float) -> float:
    """Complete elliptic integral K(k), evaluated by the AGM formula."""
    k = float(k)
    if not 0.0 <= k < 1.0:
        raise ValueError("elliptic modulus k must satisfy 0 <= k < 1")

    a = 1.0
    b = math.sqrt(1.0 - k * k)
    while abs(a - b) >= 1e-15:
        a_next = 0.5 * (a + b)
        b = math.sqrt(a * b)
        a = a_next
    return math.pi / (2.0 * a)


def pendulum_small_omega(I_pivot: float, m: float, g: float, d: float) -> float:
    """Small-angle angular frequency for a physical pendulum."""
    return math.sqrt(float(m) * float(g) * float(d) / float(I_pivot))


def pendulum_period(
    I_pivot: float,
    m: float,
    g: float,
    d: float,
    theta0: float,
) -> float:
    """Large-amplitude period for a physical pendulum released from rest.

    ``theta0`` is measured from the stable vertical-down direction and must
    satisfy ``0 < theta0 < pi``.
    """
    theta0 = float(theta0)
    if not 0.0 < theta0 < math.pi:
        raise ValueError("theta0 must satisfy 0 < theta0 < pi")

    k = math.sin(0.5 * theta0)
    return 4.0 * math.sqrt(float(I_pivot) / (float(m) * float(g) * float(d))) * (
        _complete_elliptic_k_agm(k)
    )


def driven_pendulum_torque(
    I_pivot: float,
    m: float,
    g: float,
    d: float,
    omega: float,
    theta0: float,
    t,
) -> np.ndarray:
    """Torque required to drive a physical pendulum at constant angular speed.

    The angle is ``theta(t) = theta0 + omega * t`` from vertical down.  The
    inertial term is zero for constant ``omega``, so the required torque is
    ``m * g * d * sin(theta)``.  ``I_pivot`` is accepted for API symmetry with
    the dynamic formula but is not used in this constant-speed specialization.
    """
    del I_pivot
    t_arr = np.asarray(t, dtype=np.float64)
    theta = float(theta0) + float(omega) * t_arr
    tau = float(m) * float(g) * float(d) * np.sin(theta)

    # Make the canonical validation angles exact despite floating pi rounding.
    near_zero = np.isclose(np.sin(theta), 0.0, rtol=0.0, atol=4.0 * np.finfo(float).eps)
    near_one = np.isclose(np.sin(theta), 1.0, rtol=0.0, atol=4.0 * np.finfo(float).eps)
    near_minus_one = np.isclose(np.sin(theta), -1.0, rtol=0.0, atol=4.0 * np.finfo(float).eps)
    scale = float(m) * float(g) * float(d)
    tau = np.where(near_zero, 0.0, tau)
    tau = np.where(near_one, scale, tau)
    tau = np.where(near_minus_one, -scale, tau)
    return np.asarray(tau, dtype=np.float64)


def slider_crank_kinematics(
    r: float,
    l: float,
    omega: float,
    theta0: float,
    t,
) -> dict[str, np.ndarray]:
    """Kinematics of an in-line planar slider-crank mechanism.

    The crank rotates at ``theta(t) = theta0 + omega * t``.  The slider moves on
    the x axis with the crank pivot at the origin.  ``phi`` follows the brief's
    convention ``phi = asin(r * sin(theta) / l)`` and is positive when the crank
    pin has positive y coordinate; it is the signed inclination magnitude of the
    connecting rod relative to the x axis.
    """
    r = float(r)
    l = float(l)
    if not l > r:
        raise ValueError("slider-crank geometry requires l > r")

    t_arr = np.asarray(t, dtype=np.float64)
    theta = float(theta0) + float(omega) * t_arr
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    h = np.sqrt(l * l - r * r * sin_theta * sin_theta)

    x = r * cos_theta + h
    dxdtheta = -r * sin_theta - (r * r * sin_theta * cos_theta) / h
    cos_2theta = cos_theta * cos_theta - sin_theta * sin_theta
    d2xdtheta2 = (
        -r * cos_theta
        - (r * r * cos_2theta) / h
        - (r**4 * sin_theta * sin_theta * cos_theta * cos_theta) / (h**3)
    )

    return {
        "theta": np.asarray(theta, dtype=np.float64),
        "x": np.asarray(x, dtype=np.float64),
        "v": np.asarray(float(omega) * dxdtheta, dtype=np.float64),
        "a": np.asarray(float(omega) * float(omega) * d2xdtheta2, dtype=np.float64),
        "phi": np.asarray(np.arcsin((r * sin_theta) / l), dtype=np.float64),
    }


def _double_pendulum_rhs(
    state: np.ndarray,
    L1: float,
    L2: float,
    m1: float,
    m2: float,
    g: float,
) -> np.ndarray:
    theta1, theta2, thetad1, thetad2 = state
    delta = theta1 - theta2
    cos_delta = math.cos(delta)
    sin_delta = math.sin(delta)

    m11 = (m1 / 3.0 + m2) * L1 * L1
    m12 = 0.5 * m2 * L1 * L2 * cos_delta
    m22 = (m2 / 3.0) * L2 * L2
    c1 = (
        0.5 * m2 * L1 * L2 * sin_delta * thetad2 * thetad2
        + (m1 / 2.0 + m2) * g * L1 * math.sin(theta1)
    )
    c2 = (
        -0.5 * m2 * L1 * L2 * sin_delta * thetad1 * thetad1
        + (m2 / 2.0) * g * L2 * math.sin(theta2)
    )

    det = m11 * m22 - m12 * m12
    qdd1 = (-c1 * m22 + m12 * c2) / det
    qdd2 = (m12 * c1 - m11 * c2) / det

    return np.array([thetad1, thetad2, qdd1, qdd2], dtype=np.float64)


def double_pendulum_reference(
    L1: float,
    L2: float,
    m1: float,
    m2: float,
    g: float,
    theta1_0: float,
    theta2_0: float,
    t_end: float,
    dt: float,
) -> dict[str, np.ndarray]:
    """Reference trajectory for two uniform rods released from rest.

    The equations are integrated by fixed-step classical RK4 exactly in the
    matrix form specified in the task brief.  Angles are measured from vertical
    down.
    """
    L1 = float(L1)
    L2 = float(L2)
    m1 = float(m1)
    m2 = float(m2)
    g = float(g)
    t_end = float(t_end)
    dt = float(dt)
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if t_end < 0.0:
        raise ValueError("t_end must be non-negative")

    n_steps = int(round(t_end / dt))
    t = np.arange(n_steps + 1, dtype=np.float64) * dt
    state = np.empty((n_steps + 1, 4), dtype=np.float64)
    state[0] = np.array([theta1_0, theta2_0, 0.0, 0.0], dtype=np.float64)

    for i in range(n_steps):
        y = state[i]
        k1 = _double_pendulum_rhs(y, L1, L2, m1, m2, g)
        k2 = _double_pendulum_rhs(y + 0.5 * dt * k1, L1, L2, m1, m2, g)
        k3 = _double_pendulum_rhs(y + 0.5 * dt * k2, L1, L2, m1, m2, g)
        k4 = _double_pendulum_rhs(y + dt * k3, L1, L2, m1, m2, g)
        state[i + 1] = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    theta1 = state[:, 0]
    theta2 = state[:, 1]
    thetad1 = state[:, 2]
    thetad2 = state[:, 3]
    delta = theta1 - theta2
    m11 = (m1 / 3.0 + m2) * L1 * L1
    m12 = 0.5 * m2 * L1 * L2 * np.cos(delta)
    m22 = (m2 / 3.0) * L2 * L2
    kinetic = 0.5 * (
        m11 * thetad1 * thetad1 + 2.0 * m12 * thetad1 * thetad2 + m22 * thetad2 * thetad2
    )
    potential = -((m1 / 2.0 + m2) * g * L1 * np.cos(theta1)) - (
        (m2 / 2.0) * g * L2 * np.cos(theta2)
    )
    energy = kinetic + potential

    return {
        "t": t,
        "theta1": np.asarray(theta1, dtype=np.float64),
        "theta2": np.asarray(theta2, dtype=np.float64),
        "thetad1": np.asarray(thetad1, dtype=np.float64),
        "thetad2": np.asarray(thetad2, dtype=np.float64),
        "energy": np.asarray(energy, dtype=np.float64),
    }


__all__ = [
    "pendulum_period",
    "pendulum_small_omega",
    "driven_pendulum_torque",
    "slider_crank_kinematics",
    "double_pendulum_reference",
]

# <!-- codex_D01 done -->
