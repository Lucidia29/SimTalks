"""MbdSystem: host-side API for the MBD domain (rigid bodies, joints, drivers).

Standalone by design — this module must not import the particle domain
(sim.py); the only bridge is demcore/coupling/particle_mbd.py
(docs/ARCHITECTURE.md: cross-domain imports are forbidden).

Bodies and joints are declared in world coordinates at the assembly
configuration; finalize() converts attachments/triads to body-local frames
and measures the initial constraint values so every constraint starts at
exactly zero violation. All device state is float64 (see design doc §2).
"""
import numpy as np
import warp as wp

from . import kernels as K

_FLOAT64 = wp.float64


def _quat_to_mat_np(q):
    """Rotation matrix from quaternion (x, y, z, w), scalar-last (Warp order)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _triad_from_axis(axis):
    """Right-handed orthonormal triad with the given axis as third column."""
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0.0:
        raise ValueError("joint axis must be non-zero")
    a = a / n
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, ref)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return np.column_stack([u, v, a])


_N_ROWS = {K.J_SPHERICAL: 3, K.J_REVOLUTE: 5, K.J_PRISMATIC: 5,
           K.J_DRIVER_ANGLE: 1}


class MbdSystem:
    """Rigid multibody system: maximal coordinates + Lagrange multipliers
    + Baumgarte stabilization, semi-implicit Euler at the caller's dt."""

    GROUND = -1

    def __init__(self, gravity=(0.0, -9.81, 0.0), device=None,
                 baumgarte_factor=0.2, eps_rel=1.0e-10):
        self.device = wp.get_device(device)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.baumgarte_factor = float(baumgarte_factor)
        self.eps_rel = float(eps_rel)
        self.time = 0.0
        self._bodies = []        # host records
        self._joints = []
        self._finalized = False

    # -- model definition ---------------------------------------------------
    def add_body(self, mass, inertia, x, q=(0.0, 0.0, 0.0, 1.0),
                 v=(0.0, 0.0, 0.0), w=(0.0, 0.0, 0.0), fixed=False):
        """inertia: body-frame 3x3 about COM, or length-3 principal diagonal.
        x is the COM position; q is (x, y, z, w). Returns the body index."""
        if self._finalized:
            raise RuntimeError("add_body after finalize")
        inertia = np.asarray(inertia, dtype=np.float64)
        if inertia.shape == (3,):
            inertia = np.diag(inertia)
        if inertia.shape != (3, 3):
            raise ValueError("inertia must be 3-vector or 3x3 matrix")
        if not fixed:
            if mass <= 0.0:
                raise ValueError("dynamic body needs mass > 0")
            if np.linalg.det(inertia) <= 0.0:
                raise ValueError("dynamic body needs positive-definite inertia "
                                 "(idealized thin rods: give the small but "
                                 "finite axial term)")
        elif np.any(np.asarray(v, dtype=np.float64)) or \
                np.any(np.asarray(w, dtype=np.float64)):
            # fixed kills accelerations, not velocities — a fixed body with
            # initial velocity would silently drift (codex_D02 finding #4)
            raise ValueError("fixed body must have zero initial v and w "
                             "(prescribed motion goes through drivers)")
        qn = np.asarray(q, dtype=np.float64)
        qn = qn / np.linalg.norm(qn)
        self._bodies.append(dict(
            mass=float(mass), inertia=inertia,
            x=np.asarray(x, dtype=np.float64), q=qn,
            v=np.asarray(v, dtype=np.float64),
            w=np.asarray(w, dtype=np.float64), fixed=bool(fixed)))
        return len(self._bodies) - 1

    def _add_joint(self, typ, body_a, body_b, point, axis):
        if self._finalized:
            raise RuntimeError("add joint after finalize")
        if body_a == self.GROUND:
            raise ValueError("body_a must be a real body (swap sides: "
                             "ground goes on side b)")
        self._joints.append(dict(
            type=typ, a=int(body_a), b=int(body_b),
            point=np.asarray(point, dtype=np.float64),
            axis=None if axis is None else np.asarray(axis, dtype=np.float64),
            drv=np.zeros(3)))
        return len(self._joints) - 1

    def add_spherical(self, body_a, body_b, point):
        return self._add_joint(K.J_SPHERICAL, body_a, body_b, point, None)

    def add_revolute(self, body_a, body_b, point, axis):
        return self._add_joint(K.J_REVOLUTE, body_a, body_b, point, axis)

    def add_prismatic(self, body_a, body_b, point, axis):
        return self._add_joint(K.J_PRISMATIC, body_a, body_b, point, axis)

    def add_angle_driver(self, body_a, body_b, point, axis, omega,
                         theta0=0.0):
        """Drive the relative angle about `axis` between a and b:
        theta(t) = theta0 + omega * t, measured from the assembly
        configuration. Pair it with a revolute on the same axis."""
        j = self._add_joint(K.J_DRIVER_ANGLE, body_a, body_b, point, axis)
        self._joints[j]["drv"] = np.array([float(theta0), float(omega), 0.0])
        return j

    # -- finalize -----------------------------------------------------------
    def finalize(self):
        if self._finalized:
            raise RuntimeError("finalize called twice")
        nb = len(self._bodies)
        if nb == 0:
            raise ValueError("no bodies")
        nj = len(self._joints)
        dev = self.device

        bx = np.array([b["x"] for b in self._bodies])
        bq = np.array([b["q"] for b in self._bodies])
        bv = np.array([b["v"] for b in self._bodies])
        bw = np.array([b["w"] for b in self._bodies])
        inv_m = np.array([0.0 if b["fixed"] else 1.0 / b["mass"]
                          for b in self._bodies])
        ib = np.array([b["inertia"] for b in self._bodies])
        inv_ib = np.array([np.zeros((3, 3)) if b["fixed"]
                           else np.linalg.inv(b["inertia"])
                           for b in self._bodies])

        # joints: world spec -> local frames + measured row constants
        j_type = np.zeros(nj, dtype=np.int32)
        j_a = np.zeros(nj, dtype=np.int32)
        j_b = np.zeros(nj, dtype=np.int32)
        j_pa = np.zeros((nj, 3))
        j_pb = np.zeros((nj, 3))
        j_fa = np.zeros((nj, 3, 3))
        j_fb = np.zeros((nj, 3, 3))
        j_rc = np.zeros((nj, 5))
        j_drv = np.zeros((nj, 3))
        j_row0 = np.zeros(nj, dtype=np.int32)
        self._joint_rows = []   # (row0, nrows) per joint, host metadata

        m = 0
        for jid, jt in enumerate(self._joints):
            typ, a, b = jt["type"], jt["a"], jt["b"]
            j_type[jid], j_a[jid], j_b[jid] = typ, a, b
            j_drv[jid] = jt["drv"]
            p_w = jt["point"]
            t_w = (np.eye(3) if jt["axis"] is None
                   else _triad_from_axis(jt["axis"]))

            ra = _quat_to_mat_np(bq[a])
            pa_l = ra.T @ (p_w - bx[a])
            fa_l = ra.T @ t_w
            j_pa[jid], j_fa[jid] = pa_l, fa_l
            if b == self.GROUND:
                pb_l, fb_l = p_w, t_w
                rb = np.eye(3)
                xb = np.zeros(3)
            else:
                rb = _quat_to_mat_np(bq[b])
                pb_l = rb.T @ (p_w - bx[b])
                fb_l = rb.T @ t_w
                xb = bx[b]
            j_pb[jid], j_fb[jid] = pb_l, fb_l

            # measured initial constraint values -> row constants
            pa_w = bx[a] + ra @ pa_l
            pb_w = xb + rb @ pb_l
            ta_w = ra @ fa_l
            tb_w = rb @ fb_l
            if typ in (K.J_SPHERICAL, K.J_REVOLUTE):
                j_rc[jid, 0:3] = pa_w - pb_w
            if typ == K.J_REVOLUTE:
                j_rc[jid, 3] = ta_w[:, 2] @ tb_w[:, 0]
                j_rc[jid, 4] = ta_w[:, 2] @ tb_w[:, 1]
            if typ == K.J_PRISMATIC:
                h = pb_w - pa_w
                j_rc[jid, 0] = ta_w[:, 2] @ tb_w[:, 0]
                j_rc[jid, 1] = ta_w[:, 2] @ tb_w[:, 1]
                j_rc[jid, 2] = ta_w[:, 0] @ tb_w[:, 1]
                j_rc[jid, 3] = ta_w[:, 0] @ h
                j_rc[jid, 4] = ta_w[:, 1] @ h
            nrows = _N_ROWS[typ]
            j_row0[jid] = m
            self._joint_rows.append((m, nrows))
            m += nrows
        self.m = m
        self.nb = nb
        self.nj = nj

        def arr(data, dtype, ndim=1):
            return wp.array(data, dtype=dtype, device=dev)

        self.b_x = arr(bx, wp.vec3d)
        self.b_q = arr(bq, wp.quatd)
        self.b_v = arr(bv, wp.vec3d)
        self.b_w = arr(bw, wp.vec3d)
        self.b_inv_m = arr(inv_m, _FLOAT64)
        self.b_inertia = arr(ib, wp.mat33d)
        self.b_inv_inertia = arr(inv_ib, wp.mat33d)
        self.b_inv_iw = wp.zeros(nb, dtype=wp.mat33d, device=dev)
        self.b_fv = wp.zeros(nb, dtype=wp.vec3d, device=dev)
        self.b_fw = wp.zeros(nb, dtype=wp.vec3d, device=dev)
        # external wrench inputs (coupling writes these; persistent otherwise)
        self.f_ext = wp.zeros(nb, dtype=wp.vec3d, device=dev)
        self.t_ext = wp.zeros(nb, dtype=wp.vec3d, device=dev)

        self.j_type = arr(j_type, wp.int32)
        self.j_a = arr(j_a, wp.int32)
        self.j_b = arr(j_b, wp.int32)
        self.j_pa = arr(j_pa, wp.vec3d)
        self.j_pb = arr(j_pb, wp.vec3d)
        self.j_fa = arr(j_fa, wp.mat33d)
        self.j_fb = arr(j_fb, wp.mat33d)
        self.j_rc = wp.array(j_rc, dtype=_FLOAT64, device=dev)
        self.j_drv = arr(j_drv, wp.vec3d)
        self.j_theta_last = wp.zeros(nj, dtype=_FLOAT64, device=dev)
        self.j_alarm = wp.zeros(max(nj, 1), dtype=wp.int32, device=dev)
        self.j_row0 = arr(j_row0, wp.int32)
        # fastest driver command rate, for the per-step Nyquist guard
        self._drv_rate_max = max(
            (abs(jt["drv"][1]) for jt in self._joints
             if jt["type"] == K.J_DRIVER_ANGLE), default=0.0)

        mr = max(m, 1)
        self.row_a = wp.zeros(mr, dtype=wp.int32, device=dev)
        self.row_b = wp.zeros(mr, dtype=wp.int32, device=dev)
        self.jva = wp.zeros(mr, dtype=wp.vec3d, device=dev)
        self.jwa = wp.zeros(mr, dtype=wp.vec3d, device=dev)
        self.jvb = wp.zeros(mr, dtype=wp.vec3d, device=dev)
        self.jwb = wp.zeros(mr, dtype=wp.vec3d, device=dev)
        self.rhs = wp.zeros(mr, dtype=_FLOAT64, device=dev)
        self.phi = wp.zeros(mr, dtype=_FLOAT64, device=dev)
        self.rhs_c = wp.zeros(mr, dtype=_FLOAT64, device=dev)
        self.lam = wp.zeros(mr, dtype=_FLOAT64, device=dev)
        self.s_mat = wp.zeros((mr, mr), dtype=_FLOAT64, device=dev)

        self._finalized = True
        return self

    # -- stepping -----------------------------------------------------------
    def step(self, dt, alpha=None, beta=None):
        """One semi-implicit Euler step. Baumgarte gains default to
        baumgarte_factor / dt (alpha = beta)."""
        if not self._finalized:
            raise RuntimeError("finalize() before step()")
        if self._drv_rate_max * dt > 1.5:
            raise ValueError(
                f"driver rate {self._drv_rate_max:g} rad/s at dt={dt:g} "
                "exceeds the unwrap Nyquist guard (|omega|*dt < 1.5); "
                "reduce dt or the driver speed")
        a = self.baumgarte_factor / dt if alpha is None else alpha
        b = a if beta is None else beta
        dev = self.device
        wp.launch(K.mbd_bias, dim=self.nb, device=dev, inputs=[
            self.b_q, self.b_w, self.b_inv_m, self.b_inertia,
            self.b_inv_inertia, self.f_ext, self.t_ext,
            wp.vec3d(*self.gravity),
            self.b_inv_iw, self.b_fv, self.b_fw])
        if self.m > 0:
            wp.launch(K.mbd_assemble, dim=self.nj, device=dev, inputs=[
                self.b_x, self.b_q, self.b_v, self.b_w,
                self.j_type, self.j_a, self.j_b, self.j_pa, self.j_pb,
                self.j_fa, self.j_fb, self.j_rc, self.j_drv,
                self.j_theta_last, self.j_alarm, self.j_row0,
                _FLOAT64(self.time), _FLOAT64(a), _FLOAT64(b),
                self.row_a, self.row_b, self.jva, self.jwa, self.jvb,
                self.jwb, self.rhs, self.phi])
            wp.launch(K.mbd_schur, dim=self.m * self.m, device=dev, inputs=[
                self.row_a, self.row_b, self.jva, self.jwa, self.jvb,
                self.jwb, self.b_inv_m, self.b_inv_iw, self.m, self.s_mat])
            wp.launch(K.mbd_schur_rhs, dim=self.m, device=dev, inputs=[
                self.row_a, self.row_b, self.jva, self.jwa, self.jvb,
                self.jwb, self.b_inv_m, self.b_inv_iw, self.b_fv, self.b_fw,
                self.rhs, self.rhs_c])
            wp.launch(K.mbd_solve, dim=1, device=dev, inputs=[
                self.s_mat, self.rhs_c, self.m, _FLOAT64(self.eps_rel),
                self.lam])
        wp.launch(K.mbd_integrate, dim=self.nb, device=dev, inputs=[
            self.row_a, self.row_b, self.jva, self.jwa, self.jvb, self.jwb,
            self.lam, self.m, self.b_inv_m, self.b_inv_iw,
            self.b_fv, self.b_fw, _FLOAT64(dt),
            self.b_x, self.b_q, self.b_v, self.b_w])
        self.time += dt

    # -- diagnostics (host readbacks; never called inside the step loop) ----
    def get_state(self):
        return dict(x=self.b_x.numpy(), q=self.b_q.numpy(),
                    v=self.b_v.numpy(), w=self.b_w.numpy())

    def constraint_violation(self):
        """max |phi| over all rows at the CURRENT (post-step) state.

        Re-assembles the rows diagnostically — step() leaves phi at the
        pre-integration state, which understates the drift by one step
        (codex_D02 finding #1). The unwrap update is idempotent at a fixed
        state, so the extra assemble is safe. Raises if the driver unwrap
        watchdog has fired at any point (loud failure, no silent aliasing)."""
        if self.m == 0:
            return 0.0
        z = _FLOAT64(0.0)
        wp.launch(K.mbd_assemble, dim=self.nj, device=self.device, inputs=[
            self.b_x, self.b_q, self.b_v, self.b_w,
            self.j_type, self.j_a, self.j_b, self.j_pa, self.j_pb,
            self.j_fa, self.j_fb, self.j_rc, self.j_drv,
            self.j_theta_last, self.j_alarm, self.j_row0,
            _FLOAT64(self.time), z, z,
            self.row_a, self.row_b, self.jva, self.jwa, self.jvb,
            self.jwb, self.rhs, self.phi])
        if self.nj > 0 and self.j_alarm.numpy()[:self.nj].any():
            raise RuntimeError(
                "driver unwrap watchdog fired: a step saw relative rotation "
                "near/above pi — angle history is unreliable (reduce dt or "
                "driver/body spin rate)")
        return float(np.abs(self.phi.numpy()[:self.m]).max())

    def joint_multipliers(self, joint_id):
        """Lagrange multipliers (constraint/driver generalized forces) of one
        joint as of the last step. For an angle driver, the single value is
        the motor torque about the joint axis."""
        r0, nr = self._joint_rows[joint_id]
        return self.lam.numpy()[r0:r0 + nr].copy()

    def energy(self):
        """Mechanical energy (KE + gravity PE referenced to origin)."""
        s = self.get_state()
        inv_m = self.b_inv_m.numpy()
        ke = 0.0
        pe = 0.0
        for i in range(self.nb):
            if inv_m[i] == 0.0:
                continue
            mass = 1.0 / inv_m[i]
            rot = _quat_to_mat_np(s["q"][i])
            iw = rot @ self._bodies[i]["inertia"] @ rot.T
            ke += 0.5 * mass * s["v"][i] @ s["v"][i]
            ke += 0.5 * s["w"][i] @ iw @ s["w"][i]
            pe -= mass * self.gravity @ s["x"][i]
        return dict(ke=ke, pe=pe, total=ke + pe)
