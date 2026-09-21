"""Opt-in, one-shot GPU-resident corotational stepping.

Errors are asynchronous: call check() at an explicit boundary. A rejected trial
never overwrites accepted x/u/v. One owner and one ordered stream are required;
external in-place mutation while running is unsupported. The synchronous
FemSolid API is unchanged. This is the small-material-strain corotational model.
"""
import numpy as np
import warp as wp
from . import resident_velocity64 as velocity64
from . import resident_time
from .fem_explicit import (
    COROTATIONAL_JACOBIAN_MIN, COROTATIONAL_POLAR_TOLERANCE, _corotational_deformation_gradient,
    _proper_polar_rotation64, _polar_residual64, _identity33d,
)

# These four guarded kernels mirror the synchronous guards and arithmetic. The
# verification script compares their AST bodies after removing the entry guard.


@wp.kernel
def _guarded_force(
    status: wp.array(dtype=wp.int32),
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    jacobian_min: wp.float64,
    polar_tolerance: wp.float64,
    failed_element: wp.array(dtype=wp.int32),
    jacobian_out: wp.array2d(dtype=float),
    polar_residual_out: wp.array2d(dtype=wp.float64),
    runtime_minimum_jacobian: wp.array(dtype=float),
    fe: wp.array2d(dtype=wp.vec3),
):
    if status[0] >= 0:
        return
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    jacobian = wp.determinant(F)
    jacobian_out[0, e] = wp.float32(jacobian)
    if wp.isfinite(jacobian):
        wp.atomic_min(runtime_minimum_jacobian, 0, wp.float32(jacobian))
    valid = wp.isfinite(jacobian) and jacobian >= jacobian_min
    for i in range(3):
        for j in range(3):
            valid = valid and wp.isfinite(F[i, j])
    polar_residual_out[0, e] = wp.float64(-1.0)
    if not valid:
        wp.atomic_min(failed_element, 0, e)
        for a in range(4):
            fe[e, a] = wp.vec3(0.0, 0.0, 0.0)
        return

    rotation = _proper_polar_rotation64(F)
    residual = _polar_residual64(F, rotation)
    polar_residual_out[0, e] = residual
    if residual > polar_tolerance:
        wp.atomic_min(failed_element, 0, e)
        for a in range(4):
            fe[e, a] = wp.vec3(0.0, 0.0, 0.0)
        return
    stretch = wp.float64(0.5) * (
        wp.transpose(rotation) * F + wp.transpose(F) * rotation)
    eps = stretch - _identity33d()
    lam = wp.float64(lam_elem[e])
    mu = wp.float64(mu_elem[e])
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    stress = lam * tr * _identity33d() + wp.float64(2.0) * mu * eps
    first_piola = rotation * stress
    ve = wp.float64(vol[e])
    for a in range(4):
        force = ve * (first_piola * grad_N[e, a])
        fe[e, a] = wp.vec3(wp.float32(force[0]), wp.float32(force[1]), wp.float32(force[2]))


@wp.kernel
def _guarded_monitor(
    status: wp.array(dtype=wp.int32),
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    jacobian_min: wp.float64,
    polar_tolerance: wp.float64,
    stage_index: int,
    failed_element: wp.array(dtype=wp.int32),
    jacobian_out: wp.array2d(dtype=float),
    polar_residual_out: wp.array2d(dtype=wp.float64),
    runtime_minimum_jacobian: wp.array(dtype=float),
):
    if status[0] >= 0:
        return
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    jacobian = wp.determinant(F)
    jacobian_out[stage_index, e] = wp.float32(jacobian)
    if wp.isfinite(jacobian):
        wp.atomic_min(runtime_minimum_jacobian, 0, wp.float32(jacobian))
    valid = wp.isfinite(jacobian) and jacobian >= jacobian_min
    for i in range(3):
        for j in range(3):
            valid = valid and wp.isfinite(F[i, j])
    polar_residual_out[stage_index, e] = wp.float64(-1.0)
    if not valid:
        wp.atomic_min(failed_element, stage_index, e)
        return
    residual = _polar_residual64(F, _proper_polar_rotation64(F))
    polar_residual_out[stage_index, e] = residual
    if residual > polar_tolerance:
        wp.atomic_min(failed_element, stage_index, e)


@wp.kernel
def _guarded_gather(
    status: wp.array(dtype=wp.int32),
    ne_ptr: wp.array(dtype=wp.int32),
    ne_elem: wp.array(dtype=wp.int32),
    ne_local: wp.array(dtype=wp.int32),
    fe: wp.array2d(dtype=wp.vec3),
    f_int: wp.array(dtype=wp.vec3),
):
    """K2: per-node atomic-free gather of element nodal forces.

    Node i sums the contributions fe[e, a] of every (element e, local node
    a) incident on it, in a fixed ascending order fixed by the CSR table
    (ne_ptr/ne_elem/ne_local). No atomics => bitwise-deterministic."""
    if status[0] >= 0:
        return
    i = wp.tid()
    f = wp.vec3(0.0, 0.0, 0.0)
    start = ne_ptr[i]
    end = ne_ptr[i + 1]
    for k in range(start, end):
        f = f + fe[ne_elem[k], ne_local[k]]
    f_int[i] = f


@wp.kernel
def _guarded_trial(
    status: wp.array(dtype=wp.int32),
    f_ext: wp.array(dtype=wp.vec3d),
    f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=wp.float64),
    free_mask: wp.array(dtype=float),
    damping: wp.float64,
    dt: wp.float64,
    v: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3),
    position_offset: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3),
    u_new: wp.array(dtype=wp.vec3d),
    x_new: wp.array(dtype=wp.vec3),
):
    """Mass-consistent mixed-precision central-difference update.

    The optional ``mass_precision='float64'`` path keeps external force,
    inverse mass, damping, and the actual force-to-acceleration product in
    fp64.  Velocity and force/stress state otherwise retain the established
    fp32 ABI, so the final velocity is rounded only after the fp64 update.
    """
    if status[0] >= 0:
        return
    i = wp.tid()
    fm = wp.float64(free_mask[i])
    vx = wp.float64(v[i][0])
    vy = wp.float64(v[i][1])
    vz = wp.float64(v[i][2])
    fx = (
        f_ext[i][0]
        - wp.float64(f_int[i][0])
        - damping * vx
    )
    fy = (
        f_ext[i][1]
        - wp.float64(f_int[i][1])
        - damping * vy
    )
    fz = (
        f_ext[i][2]
        - wp.float64(f_int[i][2])
        - damping * vz
    )
    inv_mass = m_inv[i]
    vn = wp.vec3(
        wp.float32(vx + dt * inv_mass * fx * fm),
        wp.float32(vy + dt * inv_mass * fy * fm),
        wp.float32(vz + dt * inv_mass * fz * fm),
    )
    delta_u = wp.vec3d(
        dt * wp.float64(vn[0]),
        dt * wp.float64(vn[1]),
        dt * wp.float64(vn[2]),
    )
    un = u[i] + delta_u
    v_new[i] = vn
    u_new[i] = un
    un32 = wp.vec3(
        wp.float32(un[0]),
        wp.float32(un[1]),
        wp.float32(un[2]),
    )
    x_new[i] = X[i] + position_offset[0] + un32

@wp.kernel
def _nodes_finite(status: wp.array(dtype=wp.int32), stage: int,
                  x: wp.array(dtype=wp.vec3), u: wp.array(dtype=wp.vec3d),
                  v: wp.array(dtype=wp.vec3), f_ext: wp.array(dtype=wp.vec3d),
                  f_int: wp.array(dtype=wp.vec3),
                  failed: wp.array(dtype=wp.int32)):
    if status[0] >= 0:
        return
    i = wp.tid()
    valid = True
    for c in range(3):
        valid = valid and wp.isfinite(x[i][c]) and wp.isfinite(u[i][c]) and wp.isfinite(v[i][c])
        if stage == 0:
            valid = valid and wp.isfinite(f_ext[i][c]) and wp.isfinite(f_int[i][c])
    if not valid:
        wp.atomic_min(failed, stage, i)


@wp.kernel
def _latch(status: wp.array(dtype=wp.int32),
           saved_j: wp.array(dtype=wp.float64), attempted_step: int, stage: int,
           elements: int, nodes: int, bad_e: wp.array(dtype=wp.int32),
           bad_n: wp.array(dtype=wp.int32), j: wp.array2d(dtype=float),
           polar: wp.array2d(dtype=wp.float64), saved_polar: wp.array(dtype=wp.float64),
           nan_value: wp.float64):
    # One thread after all reductions, same stream. First error wins forever.
    if status[0] >= 0:
        return
    e = bad_e[stage]
    n = bad_n[stage]
    if e < elements:
        status[0] = attempted_step
        status[1] = stage
        status[2] = e
        status[3] = -1
        saved_j[0] = wp.float64(j[stage, e])
        saved_polar[0] = polar[stage, e]
    elif n < nodes:
        status[0] = attempted_step
        status[1] = stage
        status[2] = -1
        status[3] = n
        saved_j[0] = nan_value
        saved_polar[0] = wp.float64(-1.0)


@wp.kernel
def _commit(status: wp.array(dtype=wp.int32), xn: wp.array(dtype=wp.vec3),
            un: wp.array(dtype=wp.vec3d), vn: wp.array(dtype=wp.vec3),
            x: wp.array(dtype=wp.vec3), u: wp.array(dtype=wp.vec3d),
            v: wp.array(dtype=wp.vec3)):
    if status[0] >= 0:
        return
    i = wp.tid()
    x[i] = xn[i]
    u[i] = un[i]
    v[i] = vn[i]


class ResidentCorotationalError(FloatingPointError):
    """First rejected step; J retains FP32 storage, polar residual is FP64."""
    def __init__(self, status, jacobian, polar_residual=-1.0):
        self.step_index, stage, self.element_id, self.node_id = map(int, status)
        self.stage = ("pre_force", "post_integrate")[stage]
        self.jacobian = float(jacobian)
        self.residual = float(polar_residual)
        self.reason = ("polar" if self.residual >= 0.0 else
                       ("jacobian" if self.element_id >= 0 else "nonfinite_node"))
        self.threshold = (COROTATIONAL_POLAR_TOLERANCE if self.reason == "polar"
                          else COROTATIONAL_JACOBIAN_MIN)
        super().__init__(
            f"resident corotational failure step={self.step_index} stage={self.stage} "
            f"element={self.element_id} node={self.node_id} J={self.jacobian} "
            f"reason={self.reason} polar_residual={self.residual} threshold={self.threshold}")


class ResidentCorotationalStepper:
    """No reset/recovery; step() enqueues work, check() validates at the boundary.

    Velocity defaults to float64; explicit float32 selects FP32 storage.
    Time integration defaults to central_difference with a physical v0 and a
    half first kick. Explicit legacy_kick_drift preserves historical arithmetic.
    Force buffers are scratch; they need not belong to the accepted position.
    time_state() labels the next required force evaluation, not scratch age.
    FP64 ownership makes synchronous FemSolid methods unavailable for the
    lifetime of this runner, including after completion.

    Configuration and buffer identities remain frozen. Do not interleave the
    original synchronous solver or mutate device contents during a run.
    """
    _buffer_names = (
        "x", "u", "v", "x_new", "u_new", "v_new", "X", "conn",
        "_corotational_grad_N", "vol", "lam_elem", "mu_elem", "m_node", "m_inv",
        "free_mask", "ne_ptr", "ne_elem", "ne_local", "fe", "f_int",
        "_position_offset", "_f_ext_zero", "_corotational_failed_element",
        "_corotational_jacobian", "_corotational_runtime_minimum_jacobian",
        "_corotational_polar_residual",
    )

    @property
    def velocity_precision(self):
        """Frozen velocity storage precision; forces retain FP32."""
        return self._velocity_precision

    @staticmethod
    def _validate_configuration(solid, velocity_precision):
        if velocity_precision not in ("float32", "float64"):
            raise ValueError("velocity_precision must be float32 or float64")
        if solid.kinematics != "corotational" or solid.mass_precision != "float64" or solid.damping != 0.:
            raise ValueError("requires corotational, float64 mass, zero damping")
        if getattr(solid, "_resident_corotational_owner", None) is not None:
            raise RuntimeError("FemSolid already has a one-shot resident owner")
        device = wp.get_device(solid.device)
        for name in ("v", "v_new"):
            a = getattr(solid, name)
            if not isinstance(a, wp.array) or a.dtype != wp.vec3:
                raise TypeError("initial velocity buffers must use legacy wp.vec3 storage")
            if a.shape != (solid.n_node,) or a.device != device or not a.is_contiguous:
                raise ValueError("initial velocity has wrong shape, device, or layout")
        return wp.vec3d if velocity_precision == "float64" else wp.vec3

    def __init__(self, solid, *, velocity_precision="float64", time_scheme="central_difference"):
        if time_scheme not in ("central_difference", "legacy_kick_drift"):
            raise ValueError("unknown time_scheme")
        dtype = self._validate_configuration(solid, velocity_precision)
        self.solid = solid
        self.device = wp.get_device(solid.device)
        self._stream = wp.get_stream(self.device).cuda_stream if self.device.is_cuda else None
        self.status = wp.full(4, -1, dtype=wp.int32, device=self.device)
        self.saved_jacobian = wp.full(1, float("nan"), dtype=wp.float64, device=self.device)
        self.saved_polar_residual = wp.full(1, -1.0, dtype=wp.float64, device=self.device)
        self.failed_node = wp.full(2, solid.n_node, dtype=wp.int32, device=self.device)
        self.attempted_steps = 0
        self._time_scheme = time_scheme
        self._time_scheme_binding = time_scheme
        self._previous_dt = None
        self._time_s = 0.0
        self._pending_dt = None
        # Allocate before rebinding. Promotion exactly widens the existing FP32
        # state; it does not reinterpret the user's nominal initial velocity.
        if velocity_precision == "float64":
            v = wp.empty(solid.n_node, dtype=dtype, device=self.device)
            v_new = wp.empty(solid.n_node, dtype=dtype, device=self.device)
            wp.launch(velocity64._promote_velocity, solid.n_node,
                      inputs=[solid.v, v], device=self.device)
            solid.v, solid.v_new = v, v_new
        self._velocity_precision = velocity_precision
        self._precision_binding = (velocity_precision, dtype)
        self._trial_kernel = velocity64._guarded_trial if dtype == wp.vec3d else _guarded_trial
        self._finite_kernel = velocity64._nodes_finite if dtype == wp.vec3d else _nodes_finite
        self._commit_kernel = velocity64._commit if dtype == wp.vec3d else _commit
        self._bindings = tuple(getattr(solid, n) for n in self._buffer_names)
        solid._resident_corotational_owner = self

    def _assert_binding(self):
        s = self.solid
        if self.time_scheme != self._time_scheme_binding:
            raise RuntimeError("resident time scheme changed")
        if (self.velocity_precision, s.v.dtype) != self._precision_binding or s.v_new.dtype != self._precision_binding[1]:
            raise RuntimeError("resident velocity precision changed")
        if getattr(s, "_resident_corotational_owner", None) is not self:
            raise RuntimeError("resident owner changed")
        if any(getattr(s, n) is not a for n, a in zip(self._buffer_names, self._bindings)):
            raise RuntimeError("resident FemSolid buffer was rebound")
        if s.kinematics != "corotational" or s.mass_precision != "float64" or s.damping != 0.:
            raise RuntimeError("resident configuration changed")
        if self.device.is_cuda and wp.get_stream(self.device).cuda_stream != self._stream:
            raise RuntimeError("resident work requires its original ordered stream")

    def _force_array(self, force):
        f = self.solid._f_ext_zero if force is None else force
        if not isinstance(f, wp.array) or f.dtype != wp.vec3d:
            raise TypeError("external force must be a resident wp.vec3d array")
        if f.shape != (self.solid.n_node,) or f.device != self.device or not f.is_contiguous:
            raise ValueError("external force has wrong shape, device, or layout")
        return f

    def _latch_stage(self, stage):
        s = self.solid
        wp.launch(_latch, 1, inputs=[
            self.status, self.saved_jacobian, self.attempted_steps, stage,
            s.n_elem, s.n_node, s._corotational_failed_element, self.failed_node,
            s._corotational_jacobian, s._corotational_polar_residual,
            self.saved_polar_residual, wp.float64(float("nan"))], device=self.device)

    def _validate(self, force):
        self._assert_binding()
        if self.attempted_steps >= 2**31-1:
            raise OverflowError("resident step index exceeds int32")
        s = self.solid
        s.f_ext = force
        s._corotational_failed_element.fill_(s.n_elem)
        self.failed_node.fill_(s.n_node)
        wp.launch(_guarded_force, s.n_elem, inputs=[
            self.status, s.u, s.conn, s._corotational_grad_N, s.vol, s.lam_elem,
            s.mu_elem, wp.float64(COROTATIONAL_JACOBIAN_MIN),
            wp.float64(COROTATIONAL_POLAR_TOLERANCE),
            s._corotational_failed_element, s._corotational_jacobian,
            s._corotational_polar_residual,
            s._corotational_runtime_minimum_jacobian, s.fe], device=self.device)
        wp.launch(_guarded_gather, s.n_node, inputs=[
            self.status, s.ne_ptr, s.ne_elem, s.ne_local, s.fe, s.f_int], device=self.device)
        wp.launch(self._finite_kernel, s.n_node, inputs=[
            self.status, 0, s.x, s.u, s.v, force, s.f_int, self.failed_node], device=self.device)
        self._latch_stage(0)

    @property
    def time_scheme(self):
        return self._time_scheme

    def time_state(self):
        """Validated accepted boundary; stored velocity has its own time label."""
        self.check()
        half = 0.0 if self._previous_dt is None else 0.5 * self._previous_dt
        return dict(time_scheme=self.time_scheme, step_index=self.attempted_steps,
                    position_time_s=self._time_s, next_force_time_s=self._time_s,
                    velocity_time_s=self._time_s - (half if self.time_scheme == "central_difference" else 0.0),
                    previous_dt=self._previous_dt,
                    velocity_kind=("physical_initial" if self._previous_dt is None else
                                   ("staggered" if self.time_scheme == "central_difference" else "legacy_algorithmic")))

    def synchronized_velocity(self, f_ext=None):
        """Read-only diagnostic at t_n. Supply the force at t_n, not the previous step."""
        force = self._force_array(f_ext)
        self._validate(force)
        self.check()
        s = self.solid
        v = s.v.numpy().astype(np.float64)
        if self.time_scheme == "central_difference" and self._previous_dt is not None:
            a = s.m_inv.numpy()[:, None] * s.free_mask.numpy()[:, None] * (
                force.numpy() - s.f_int.numpy().astype(np.float64))
            v += 0.5 * self._previous_dt * a
        return v

    def mass_properties(self):
        """Audit stored mass against the undeformed material domain."""
        self.check()
        from .mass_discretization import mass_properties
        s = self.solid
        return mass_properties(s._X_host, s._conn_host,
                               s.rho_elem_host, s.m_node.numpy())

    def element_fields(self):
        """Native per-element Cauchy/PK1 stress and energy at position time.

        This explicit diagnostic allocates and reads back all element fields.
        It requires an accepted boundary and leaves x/u/v and time unchanged.
        """
        from .resident_fields import element_fields
        return element_fields(self)

    def save_checkpoint(self, path):
        from .resident_checkpoint import save_stepper
        return save_stepper(self, path)

    @classmethod
    def load_checkpoint(cls, path, *, device=None):
        from .resident_checkpoint import load_stepper
        return load_stepper(path, device=device)

    def _trial(self, dt, force):
        if not np.isfinite(dt) or dt <= 0 or not np.isfinite(self._time_s + dt) or self._time_s + dt <= self._time_s:
            raise ValueError("dt must advance finite time")
        self._pending_dt = float(dt)
        s = self.solid
        if self.time_scheme == "central_difference":
            kick = 0.5 * dt if self._previous_dt is None else 0.5 * self._previous_dt + 0.5 * dt
            kernel = resident_time._trial_64 if self.velocity_precision == "float64" else resident_time._trial_32
            wp.launch(kernel, s.n_node, inputs=[
                self.status, force, s.f_int, s.m_inv, s.free_mask, wp.float64(kick),
                wp.float64(dt), s.v, s.u, s.X, s._position_offset,
                s.v_new, s.u_new, s.x_new], device=self.device)
            return
        wp.launch(self._trial_kernel, s.n_node, inputs=[
            self.status, force, s.f_int, s.m_inv, s.free_mask, wp.float64(0.),
            wp.float64(dt), s.v, s.u, s.X, s._position_offset,
            s.v_new, s.u_new, s.x_new], device=self.device)

    def _post_and_commit(self, force):
        s = self.solid
        wp.launch(_guarded_monitor, s.n_elem, inputs=[
            self.status, s.u_new, s.conn, s._corotational_grad_N,
            wp.float64(COROTATIONAL_JACOBIAN_MIN), wp.float64(COROTATIONAL_POLAR_TOLERANCE),
            1, s._corotational_failed_element,
            s._corotational_jacobian, s._corotational_polar_residual,
            s._corotational_runtime_minimum_jacobian], device=self.device)
        wp.launch(self._finite_kernel, s.n_node, inputs=[
            self.status, 1, s.x_new, s.u_new, s.v_new, force, s.f_int,
            self.failed_node], device=self.device)
        self._latch_stage(1)
        wp.launch(self._commit_kernel, s.n_node, inputs=[
            self.status, s.x_new, s.u_new, s.v_new, s.x, s.u, s.v], device=self.device)
        self.attempted_steps += 1
        # Host scheduling metadata may lead a rejected asynchronous trial.
        # time_state/save/export all check the device error before exposing it.
        if self._pending_dt is not None:
            self._time_s += self._pending_dt
            self._previous_dt = self._pending_dt
            self._pending_dt = None

    def step(self, dt, f_ext=None):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        force = self._force_array(f_ext)
        self._validate(force)
        self._trial(dt, force)
        self._post_and_commit(force)

    def check(self):
        """Read the permanent first-error record; raises before result export."""
        self._assert_binding()
        status = self.status.numpy()
        if status[0] >= 0:
            raise ResidentCorotationalError(
                status, self.saved_jacobian.numpy()[0], self.saved_polar_residual.numpy()[0])
