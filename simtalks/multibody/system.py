"""MBDSolver: host-side API for the MBD domain (rigid bodies, joints, drivers).

Standalone by design — this module must not import the particle domain
(sim.py); the only bridge is simtalks/coupling/particle_mbd.py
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

# Per-step Baumgarte gain ceiling (alpha*dt). The explicit feedback goes
# unstable near 0.83; guard below that with margin (A review MEDIUM #4).
_BAUMGARTE_GAIN_MAX = 0.5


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


class MBDSolver:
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
                         theta0=0.0, accel=0.0):
        """Drive the relative angle about `axis` between a and b:
        theta(t) = theta0 + omega * t + 1/2 * accel * t^2, measured from the
        assembly configuration. accel != 0 makes the motor track a constant
        angular acceleration, so the multiplier carries the inertial torque
        I_axis * accel (not just the gravity-balance term). Pair it with a
        revolute on the same axis."""
        j = self._add_joint(K.J_DRIVER_ANGLE, body_a, body_b, point, axis)
        self._joints[j]["drv"] = np.array(
            [float(theta0), float(omega), float(accel)])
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
        # driver command coefficients, for the per-step Nyquist guard. With a
        # non-zero accel the instantaneous rate omega + accel*t grows, so the
        # guard re-evaluates |rate| at the current time each step (host params
        # only; no device readback).
        drv = [(jt["drv"][1], jt["drv"][2]) for jt in self._joints
               if jt["type"] == K.J_DRIVER_ANGLE]
        self._drv_omega = np.array([d[0] for d in drv]) if drv else np.zeros(0)
        self._drv_accel = np.array([d[1] for d in drv]) if drv else np.zeros(0)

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
    def _launch_assemble(self, alpha, beta):
        """Launch the constraint-row assembly at the current device state with
        the given Baumgarte gains. Shared by step() and the alpha=beta=0
        diagnostics (constraint_violation, gamma residual) so the long input
        list lives in one place."""
        wp.launch(K.mbd_assemble, dim=self.nj, device=self.device, inputs=[
            self.b_x, self.b_q, self.b_v, self.b_w,
            self.j_type, self.j_a, self.j_b, self.j_pa, self.j_pb,
            self.j_fa, self.j_fb, self.j_rc, self.j_drv,
            self.j_theta_last, self.j_alarm, self.j_row0,
            _FLOAT64(self.time), _FLOAT64(alpha), _FLOAT64(beta),
            self.row_a, self.row_b, self.jva, self.jwa, self.jvb,
            self.jwb, self.rhs, self.phi])

    def step(self, dt, alpha=None, beta=None):
        """One semi-implicit Euler step. Baumgarte gains default to
        baumgarte_factor / dt (alpha = beta)."""
        if not self._finalized:
            raise RuntimeError("finalize() before step()")
        if self._drv_omega.size:
            rate = float(np.max(np.abs(
                self._drv_omega + self._drv_accel * self.time)))
            if rate * dt > 1.5:
                raise ValueError(
                    f"driver rate {rate:g} rad/s at dt={dt:g} (t={self.time:g}) "
                    "exceeds the unwrap Nyquist guard (|rate|*dt < 1.5); "
                    "reduce dt or the driver speed/accel")
        a = self.baumgarte_factor / dt if alpha is None else alpha
        b = a if beta is None else beta
        # Baumgarte stabilization is integrated explicitly; with alpha = beta
        # (critical damping, xi = 1) the per-step gain alpha*dt drives the
        # constraint feedback unstable as it approaches ~0.83 and silently
        # NaNs. Trip a loud guard well below that, mirroring the driver Nyquist
        # guard (A review MEDIUM #4). Default factor 0.2 and the documented
        # sweep ceiling 0.5 both pass.
        if max(a, b) * dt > _BAUMGARTE_GAIN_MAX + 1e-9:
            raise ValueError(
                f"Baumgarte gain alpha*dt={max(a, b) * dt:g} exceeds the "
                f"stability guard {_BAUMGARTE_GAIN_MAX} (explicit feedback "
                "NaNs near 0.83); lower baumgarte_factor or alpha/beta")
        dev = self.device
        wp.launch(K.mbd_bias, dim=self.nb, device=dev, inputs=[
            self.b_q, self.b_w, self.b_inv_m, self.b_inertia,
            self.b_inv_inertia, self.f_ext, self.t_ext,
            wp.vec3d(*self.gravity),
            self.b_inv_iw, self.b_fv, self.b_fw])
        if self.m > 0:
            self._launch_assemble(a, b)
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
        self._launch_assemble(0.0, 0.0)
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

    # -- Solver ABI (R5b-3a: Solver + SteppableSolver; dispatch on capabilities) --
    @classmethod
    def from_spec(cls, spec, *, device=None):
        """Thin factory: build a bare MBDSolver from a spec dict (= __init__ kwargs:
        gravity / baumgarte_factor / eps_rel / device).

        Only the *solver* is constructed here. The model (add_body / add_joint /
        add_*_driver + finalize) is incremental assembly and stays orchestration —
        the same construction/orchestration split forward uses for DEM (R5b-2). The
        explicit ``device`` arg overrides any ``device`` in the spec (authoritative).
        """
        spec = dict(spec)
        if device is not None:
            spec["device"] = device
        return cls(**spec)

    @classmethod
    def spec_schema(cls):
        """Machine-readable spec surface, introspected from ``__init__`` so it never
        drifts. MBD's ``__init__`` takes only solver-level params (all optional); the
        model itself is built via add_body/add_joint/finalize (orchestration)."""
        import inspect
        required, optional = [], {}
        for name, p in inspect.signature(cls.__init__).parameters.items():
            if name == "self":
                continue
            if p.default is inspect.Parameter.empty:
                required.append(name)
            else:
                d = p.default
                optional[name] = d if isinstance(
                    d, (int, float, str, bool, type(None))) else repr(d)
        return {"required": required, "optional": optional, "hints": {}}

    def preferred_dt(self):
        """No fixed preference: semi-implicit Euler at the caller's dt (bounded by
        the Baumgarte-gain and driver-Nyquist guards inside step). None = defer."""
        return None

    def advance(self, dt):
        """SteppableSolver: advance one step. Thin alias of ``step(dt)`` (Baumgarte
        gains default to baumgarte_factor/dt inside step)."""
        self.step(dt)

    def capabilities(self):
        """Machine-readable, versioned self-description (see simtalks.core.solver).

        Honest by construction: ``state_access='observable'`` — get_state reads the
        full body state (x/q/v/w) but there is NO set_state or save/load, so the
        orchestrator cannot snapshot+restore an MBDSolver (no checkpoint at all;
        adding one is an R5b-4 item). ``differentiable='none'`` until R5b-5 exposes
        the multibody adjoint through a GradientProvider.
        """
        from ..core.solver import Capabilities, FieldSpec, ObservableSpec
        return Capabilities(
            domain="multibody", method="mbd",
            steppable=True, supports_reiteration=False, can_rollback=False,
            state_access="observable",          # get_state reads x/q/v/w; no set_state/save/load
            restart_fidelity="observable_only", # no checkpoint at all -> not "exact" (the default)
            differentiable="none",              # multibody adjoint exists; ABI-reachable after R5b-5
            device=str(self.device), precision="fp64",
            deterministic=True,                 # no atomics: per-entry Schur assembly +
                                                # single-thread direct solve -> run-to-run reproducible
            coupling_fields=[
                # Mirror of DEM's mesh coupling (coupling/particle_mbd.py): MBD READS the
                # per-body contact reaction wrench applied to it (-> f_ext/t_ext) and WRITES
                # its resulting pose + spatial velocity, which the partner consumes as the
                # mesh boundary's rigid surface motion. All fp64 — the MBD interface state
                # (b_x/b_q/b_v/b_w/f_ext/t_ext) is vec3d/quatd, so dtype must override the
                # FieldSpec float32 default (which is right for fp32 DEM, wrong here).
                FieldSpec(name="applied_force", location="body",
                          quantity="force", unit="N", shape=(3,), direction="read",
                          extensivity="extensive", transfer_policy="conservative",
                          dtype="float64"),
                FieldSpec(name="applied_torque", location="body",
                          quantity="torque", unit="N*m", shape=(3,), direction="read",
                          extensivity="extensive", transfer_policy="conservative",
                          dtype="float64"),
                FieldSpec(name="body_position", location="body",
                          quantity="position", unit="m", shape=(3,), direction="write",
                          extensivity="intensive", transfer_policy="sample",
                          dtype="float64"),
                FieldSpec(name="body_orientation", location="body",
                          quantity="orientation", unit="1", shape=(4,), direction="write",
                          extensivity="intensive", transfer_policy="sample",
                          dtype="float64"),  # quaternion (x,y,z,w)
                FieldSpec(name="body_velocity", location="body",
                          quantity="velocity", unit="m/s", shape=(3,), direction="write",
                          extensivity="intensive", transfer_policy="sample",
                          dtype="float64"),
                FieldSpec(name="body_angular_velocity", location="body",
                          quantity="angular_velocity", unit="rad/s", shape=(3,), direction="write",
                          extensivity="intensive", transfer_policy="sample",
                          dtype="float64"),
            ],
            observables=[
                ObservableSpec(name="kinetic_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="potential_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="total_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="time", unit="s"),
                # max |phi| over all constraint rows; rows mix length (m) and angle
                # (rad) constraints so the unit is heterogeneous -> drift indicator only.
                ObservableSpec(name="constraint_violation", unit="mixed",
                               host_readback=True, needs_sync=True, diagnostic_only=True),
            ],
            supported_loads=["gravity", "joint_driver", "external_wrench"],
            cost_hint="O(m^3) dense constraint (Schur) solve per step, m = constraint rows",
            failure_modes=["driver_unwrap_alarm", "baumgarte_gain_instability"],
        )

    def observe(self, name):
        """Read a named observable (names declared in ``capabilities().observables``)."""
        if name == "kinetic_energy":       return self.energy()["ke"]
        if name == "potential_energy":     return self.energy()["pe"]
        if name == "total_energy":         return self.energy()["total"]
        if name == "time":                 return self.time
        if name == "constraint_violation": return self.constraint_violation()
        raise KeyError(f"unknown observable '{name}'; see capabilities().observables")


# Repack R4 (2026-06-16): class renamed MbdSystem -> MBDSolver; alias kept for
# backward compatibility, incl. the old submodule path
# `from simtalks.multibody.system import MbdSystem` (via shim). Removed at Repack R5.
MbdSystem = MBDSolver
