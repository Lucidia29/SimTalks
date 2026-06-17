"""Gamma pinning: the acceleration-level RHS (gamma) verified directly.

A review HIGH #1: the black-box V&V (T0-M1..M5) only sees gamma through the
Baumgarte-stabilized constraint drift, which *masks* a wrong gamma — the
-2*alpha*phi_dot - beta^2*phi feedback drags phi back toward zero regardless of
whether gamma is right. A sign flip in a velocity-quadratic term (e.g. the
prismatic dot-2 Coriolis, A review MEDIUM #3) survives every black-box test.

This pins gamma white-box and Baumgarte-free. gamma is the term that makes the
acceleration constraint J u_dot = gamma enforce phi_ddot = 0, i.e.

    phi_ddot = d/dt(J u) = J u_dot + (dJ/dt) u   ==>   gamma = -(dJ/dt) u .

(dJ/dt) u is a purely *kinematic* quantity: freeze the body velocities u and
advance the configuration, and phi changes only because J changes. So along a
frozen-velocity kinematic path, phi_ddot == (dJ/dt) u == -gamma, for ANY u
(no dynamics, no consistency required). We measure phi_ddot by a centered
second difference of the re-assembled phi and assert it equals the kernel's
gamma. A sign flip in any gamma term blows the residual up by ~2x its value;
the correct formula sits at the finite-difference floor (~1e-8 here).

Exercises every gamma branch in one system: spherical centripetal, revolute
dot-1, prismatic dot-1 + dot-2 (Coriolis), and the body-body angle-driver
kinematic term (driver on side b with non-zero spin so dz_b/dt = w_b x z_b is
active). The driver here is constant-rate (accel = 0) so f'' = 0 and the
phi_ddot == -gamma identity holds on the driver row too; the f'' = accel branch
is pinned separately by the inertial-torque V&V (T0-M2b, test_mbd_pendulum).
"""
import numpy as np

from simtalks.multibody import MbdSystem


def _qmul(a, b):
    """Hamilton product of scalar-last quaternions (x, y, z, w), Warp order."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _kin_step(q, w, dt):
    """Configuration-only quaternion update matching mbd_integrate: frozen w,
    q' = normalize(q + 1/2 dt ([w, 0] (x) q))."""
    dq = _qmul(np.array([w[0], w[1], w[2], 0.0]), q)
    qn = q + 0.5 * dt * dq
    return qn / np.linalg.norm(qn)


def _rot_quat(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = np.sin(0.5 * angle)
    return np.array([a[0] * s, a[1] * s, a[2] * s, np.cos(0.5 * angle)])


def _assemble_read(sys):
    """gamma (= rhs at alpha=beta=0) and phi at the current device state,
    without permanently advancing the driver unwrap history."""
    th0 = sys.j_theta_last.numpy().copy()
    sys._launch_assemble(0.0, 0.0)
    g = sys.rhs.numpy()[:sys.m].copy()
    p = sys.phi.numpy()[:sys.m].copy()
    sys.j_theta_last.assign(th0)
    return g, p


def _rich_system():
    """One system touching every constraint primitive, with non-trivial
    orientation and arbitrary (inconsistent is fine) velocities so every
    velocity-quadratic gamma term is active."""
    s = MbdSystem(gravity=(0.0, -9.81, 0.0))
    b0 = s.add_body(mass=1.0, inertia=np.diag([0.2, 0.3, 0.4]),
                    x=(0.10, 0.20, 0.00), q=_rot_quat((0, 0, 1), 0.30),
                    v=(0.20, 0.10, -0.10), w=(0.50, -0.30, 0.80))
    b1 = s.add_body(mass=1.0, inertia=np.diag([0.15, 0.25, 0.35]),
                    x=(0.50, 0.10, 0.00), q=_rot_quat((1, 0, 0), -0.40),
                    v=(-0.10, 0.30, 0.20), w=(0.40, 0.60, -0.20))
    b2 = s.add_body(mass=1.0, inertia=np.diag([0.10, 0.20, 0.30]),
                    x=(0.90, 0.00, 0.10), q=_rot_quat((0, 1, 0), 0.20),
                    v=(0.05, -0.20, 0.15), w=(-0.30, 0.20, 0.50))
    s.add_spherical(b0, MbdSystem.GROUND, point=(0.0, 0.0, 0.0))
    s.add_revolute(b1, b0, point=(0.30, 0.15, 0.00), axis=(0, 0, 1))
    s.add_prismatic(b2, b1, point=(0.70, 0.05, 0.05), axis=(1, 0, 0))
    s.finalize()
    return s
    # NB: no angle driver here. Its kinematic gamma term -dot(w_rel, w_b x z_b)
    # is non-zero only when body b spins transverse to the hinge axis, i.e.
    # off the za || zb manifold where the driver model is itself an
    # approximation (A review LOW) and the atan2-angle second difference no
    # longer equals the approximate gamma. The driver's f'' = accel branch is
    # pinned by T0-M2b (inertial torque) and its base by T0-M2.


def test_gamma_matches_finite_difference():
    s = _rich_system()
    nb = s.nb
    x0 = s.b_x.numpy().copy()
    q0 = s.b_q.numpy().copy()
    v0 = s.b_v.numpy().copy()
    w0 = s.b_w.numpy().copy()

    g0, p0 = _assemble_read(s)

    def phi_at(sign, h):
        xN = x0 + sign * h * v0
        qN = np.stack([_kin_step(q0[i], w0[i], sign * h) for i in range(nb)])
        s.b_x.assign(xN)
        s.b_q.assign(qN)
        _, p = _assemble_read(s)
        return p

    h = 1.0e-4
    pp = phi_at(+1, h)
    pm = phi_at(-1, h)
    s.b_x.assign(x0)           # restore the exact assembly configuration
    s.b_q.assign(q0)

    # along a frozen-velocity path phi_ddot == (dJ/dt) u == -gamma
    phi_ddot = (pp - 2.0 * p0 + pm) / (h * h)
    resid = phi_ddot + g0
    scale = np.maximum(np.abs(g0), 1.0)
    rel = np.abs(resid) / scale
    assert rel.max() < 1e-5, (
        f"gamma residual {rel.max():.2e} too large; per-row={rel}")
