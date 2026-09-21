"""One-shot free-body plane drop with resident corotational observations.

Contact positions use reference64 + displacement64 + device offset. Momentum
and energy use the integrator's stored (staggered) velocity, not time-centered
velocity. Stress is reference-volume-weighted true Cauchy stress.
"""
import time
import numpy as np
import warp as wp
from . import resident_velocity64 as velocity64
from . import contact_balance
from .history_stream import FrameSchedule, HistoryStream, output_plan, DEFAULT_OUTPUT_BUDGET
from .device_contact import DeviceRigidPlaneContact
from .resident_corotational import ResidentCorotationalStepper
from .fem_explicit import (
    COROTATIONAL_JACOBIAN_MIN, _corotational_deformation_gradient,
    _proper_polar_rotation64, _identity33d,
)

# COM numerator, P, L, contact F, contact torque, total external torque;
# KE, U, contact potential, gravity work, minJ, max||U-I||F, max penetration,
# active count, row-major Cauchy stress(9), invalid count.
N_CHANNELS = 36


@wp.kernel
def _positions(reference: wp.array(dtype=wp.vec3d), u: wp.array(dtype=wp.vec3d),
               offset: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3d),
               displacement: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    o = offset[0]
    total = u[i] + wp.vec3d(wp.float64(o[0]), wp.float64(o[1]), wp.float64(o[2]))
    displacement[i] = total
    x[i] = reference[i] + total


@wp.kernel
def _force(m: wp.array(dtype=wp.float64), g: wp.vec3d,
           contact: wp.array(dtype=wp.vec3d), f: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    f[i] = m[i] * g + contact[i]


@wp.kernel
def _clear(h: wp.array2d(dtype=wp.float64), row: int):
    c = wp.tid()
    value = wp.float64(0.)
    if c == 22:
        value = wp.float64(1.e300)
    h[row, c] = value


@wp.kernel
def _nodes(status: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3d),
           v: wp.array(dtype=wp.vec3), mass: wp.array(dtype=wp.float64),
           fc: wp.array(dtype=wp.vec3d), fe: wp.array(dtype=wp.vec3d),
           g: wp.vec3d, initial_com: wp.vec3d,
           h: wp.array2d(dtype=wp.float64), row: int):
    if status[0] >= 0:
        return
    i = wp.tid()
    vi = wp.vec3d(wp.float64(v[i][0]), wp.float64(v[i][1]), wp.float64(v[i][2]))
    p = mass[i] * vi
    l = wp.cross(x[i], p)
    tc = wp.cross(x[i], fc[i])
    te = wp.cross(x[i], fe[i])
    for c in range(3):
        wp.atomic_add(h, row, c, mass[i] * x[i][c])
        wp.atomic_add(h, row, 3+c, p[c])
        wp.atomic_add(h, row, 6+c, l[c])
        wp.atomic_add(h, row, 9+c, fc[i][c])
        wp.atomic_add(h, row, 12+c, tc[c])
        wp.atomic_add(h, row, 15+c, te[c])
    wp.atomic_add(h, row, 18, wp.float64(.5) * wp.dot(p, vi))
    wp.atomic_add(h, row, 21, mass[i] * wp.dot(g, x[i] - initial_com))


@wp.kernel
def _contact(status: wp.array(dtype=wp.int32), energy: wp.array(dtype=wp.float64),
             penetration: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
             h: wp.array2d(dtype=wp.float64), row: int):
    if status[0] >= 0:
        return
    i = wp.tid()
    wp.atomic_add(h, row, 20, energy[i])
    wp.atomic_max(h, row, 24, penetration[i])
    wp.atomic_add(h, row, 25, wp.float64(active[i]))


@wp.kernel
def _elements(status: wp.array(dtype=wp.int32), u: wp.array(dtype=wp.vec3d),
              conn: wp.array2d(dtype=wp.int32), grad: wp.array2d(dtype=wp.vec3d),
              vol: wp.array(dtype=float), lam: wp.array(dtype=float),
              mu: wp.array(dtype=float), total_volume: wp.float64,
              h: wp.array2d(dtype=wp.float64), row: int):
    if status[0] >= 0:
        return
    e = wp.tid()
    # Called only after pre validation and latch, on the same ordered stream.
    F = _corotational_deformation_gradient(u, conn, grad, e)
    J = wp.determinant(F)
    R = _proper_polar_rotation64(F)
    U = wp.float64(.5) * (wp.transpose(R)*F + wp.transpose(F)*R)
    eps = U - _identity33d()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    S = wp.float64(lam[e])*tr*_identity33d() + wp.float64(2.)*wp.float64(mu[e])*eps
    sigma = R*S*U*wp.transpose(R) / J
    sigma = wp.float64(.5)*(sigma+wp.transpose(sigma))
    se = wp.float64(0.)
    strain2 = wp.float64(0.)
    for a in range(3):
        for b in range(3):
            se = se + S[a,b]*eps[a,b]
            strain2 = strain2 + eps[a,b]*eps[a,b]
            wp.atomic_add(h, row, 26+a*3+b,
                          wp.float64(vol[e])/total_volume*wp.float64(wp.float32(sigma[a,b])))
    # Match the repaired synchronous per-element output ABI, reduce in fp64.
    energy = wp.float32(wp.float64(.5)*wp.float64(vol[e])*se)
    wp.atomic_add(h, row, 19, wp.float64(energy))
    wp.atomic_min(h, row, 22, J)
    wp.atomic_max(h, row, 23, wp.sqrt(strain2))


@wp.kernel
def _check_row(h: wp.array2d(dtype=wp.float64), row: int):
    c = wp.tid()
    if not wp.isfinite(h[row, c]):
        wp.atomic_add(h, row, 35, wp.float64(1.))


class ResidentCorotationalPlaneDrop:
    """Prepared free-body run; allocation at init, readback at extract/check.

    No recovery, reuse, state callback, friction, damping, or mass scaling.
    The underlying corotational law is qualified for small material strain.
    """
    @property
    def velocity_precision(self):
        return self.stepper.velocity_precision

    def __init__(self, solid, *, point, normal, stiffness, node_indices=None,
                 gravity=(0., 0., 0.), dt, steps, frame_interval=0,
                 velocity_precision="float64", time_scheme="central_difference",
                 stream_path=None, chunk_rows=256,
                 output_memory_budget_bytes=DEFAULT_OUTPUT_BUDGET,
                 disk_budget_bytes=8*1024**3, _stream_prefix=None):
        if time_scheme not in ("central_difference", "legacy_kick_drift"):
            raise ValueError("unknown time_scheme")
        velocity_dtype = ResidentCorotationalStepper._validate_configuration(solid, velocity_precision)
        if np.any(solid._free_mask_host != 1.):
            raise ValueError("plane runner supports free-body impact only")
        if not np.isfinite(dt) or dt <= 0 or type(steps) is not int or not 1 <= steps < 2**31-1:
            raise ValueError("positive finite dt and int32-range positive steps required")
        if type(frame_interval) is not int or frame_interval < 0:
            raise ValueError("frame_interval must be a nonnegative integer")
        g = np.asarray(gravity, dtype=np.float64)
        if g.shape != (3,) or not np.isfinite(g).all():
            raise ValueError("gravity must be a finite three-vector")
        self._surface_output = bool(getattr(self, "_surface_output", False))
        self.output_plan = output_plan(solid.n_node, steps, frame_interval,
            velocity_precision, self._surface_output, stream_path is not None,
            chunk_rows, output_memory_budget_bytes)
        self.frame_interval = frame_interval
        self._stream, self._buffer_rows, self._buffer_frames = None, 0, 0
        self._buffer_frame_steps = []
        if stream_path is not None:
            from pathlib import Path
            import shutil
            dest = Path(stream_path)
            if dest.exists():
                raise FileExistsError(dest)
            if not dest.parent.is_dir():
                raise FileNotFoundError(dest.parent)
            if type(disk_budget_bytes) is not int or disk_budget_bytes <= 0:
                raise ValueError("positive disk_budget_bytes required")
            reserve = (self.output_plan["requested_disk_payload_bytes"] +
                       ((steps+1)//self.output_plan["rows"]+1)*16384)
            if reserve > disk_budget_bytes or reserve > shutil.disk_usage(dest.parent).free:
                raise MemoryError("requested stream exceeds disk budget or available space")
        elif _stream_prefix is not None:
            raise ValueError("stream checkpoint requires a new stream_path")
        self.solid, self.device = solid, wp.get_device(solid.device)
        self.dt, self.steps, self.gravity = float(dt), steps, g.copy()
        self.contact = DeviceRigidPlaneContact(
            solid.n_node, point=point, normal=normal, stiffness=stiffness,
            node_indices=node_indices, device=self.device)
        masses = solid.m_node.numpy().astype(np.float64)
        self.mass = float(masses.sum())
        initial = solid._X_host + solid.u.numpy() + solid._position_offset.numpy()[0].astype(np.float64)
        self.initial_com = (masses[:, None]*initial).sum(axis=0)/self.mass
        self.total_volume = float(solid.vol.numpy().astype(np.float64).sum())
        self.reference = wp.array(solid._X_host, dtype=wp.vec3d, device=self.device)
        self.absolute = wp.empty(solid.n_node, dtype=wp.vec3d, device=self.device)
        self.displacement = wp.empty(solid.n_node, dtype=wp.vec3d, device=self.device)
        self.f_ext = wp.empty(solid.n_node, dtype=wp.vec3d, device=self.device)
        capacity = self.output_plan["rows"]
        self.history = wp.empty((capacity, N_CHANNELS), dtype=wp.float64, device=self.device)
        self.balance = wp.empty((capacity, contact_balance.N_BALANCE), dtype=wp.float64, device=self.device)
        self.frame_steps = FrameSchedule(steps, frame_interval) if stream_path is not None else list(FrameSchedule(steps, frame_interval))
        self._frame_map = {} if stream_path is not None else {n:i for i,n in enumerate(self.frame_steps)}
        self._frame_capacity = self.output_plan["frame_capacity"]
        size = self._frame_capacity*solid.n_node
        self.frame_x = wp.empty(size, dtype=wp.vec3d, device=self.device)
        self.frame_u = wp.empty(size, dtype=wp.vec3d, device=self.device)
        self.frame_v = wp.empty(size, dtype=velocity_dtype, device=self.device)
        if stream_path is not None:
            from .resident_checkpoint import _source, _runtime
            meta = dict(nodes=solid.n_node, elements=solid.n_elem, surface=self._surface_output,
                dt=self.dt, steps=self.steps, frame_interval=frame_interval,
                precision=velocity_precision, time_scheme=time_scheme,
                capacity=capacity, mass=self.mass, gravity=self.gravity.tolist(),
                source=_source(), runtime=_runtime(self.device), output_plan=self.output_plan,
                disk_budget_bytes=disk_budget_bytes)
            if _stream_prefix is None:
                self._stream = HistoryStream(stream_path, meta)
            else:
                if _stream_prefix["meta"] != dict(meta, format="simtalks-resident-chunks-v1"):
                    raise ValueError("stream checkpoint configuration mismatch")
                self._stream = HistoryStream.fork(_stream_prefix, stream_path)
        self._next_step, self._finished = 0, False
        # Claim exclusive ownership only after validating runner configuration.
        self.stepper = ResidentCorotationalStepper(solid, velocity_precision=velocity_precision, time_scheme=time_scheme)
        self._nodes_kernel = velocity64._nodes if velocity_dtype == wp.vec3d else _nodes

    @property
    def time_scheme(self):
        return self.stepper.time_scheme

    def save_checkpoint(self, path):
        from .resident_checkpoint import save_drop
        return save_drop(self, path)

    @classmethod
    def load_checkpoint(cls, path, *, device=None, stream_path=None):
        from .resident_checkpoint import load_drop
        result = load_drop(path, device=device, stream_path=stream_path)
        if type(result) is not cls:
            raise ValueError("checkpoint runner type mismatch")
        return result

    def _prepare(self):
        self.stepper._assert_binding()
        s = self.solid
        wp.launch(_positions, s.n_node, inputs=[
            self.reference, s.u, s._position_offset, self.absolute, self.displacement], device=self.device)
        self.contact.evaluate(self.absolute)
        wp.launch(_force, s.n_node, inputs=[
            s.m_node, wp.vec3d(*self.gravity), self.contact.forces, self.f_ext], device=self.device)
        self.stepper._validate(self.f_ext)

    def _observe(self, physical_row):
        row = self._buffer_rows if self._stream is not None else physical_row
        s = self.solid
        wp.launch(_clear, N_CHANNELS, inputs=[self.history, row], device=self.device)
        wp.launch(self._nodes_kernel, s.n_node, inputs=[
            self.stepper.status, self.absolute, s.v, s.m_node, self.contact.forces,
            self.f_ext, wp.vec3d(*self.gravity), wp.vec3d(*self.initial_com),
            self.history, row], device=self.device)
        wp.launch(_contact, self.contact.n_face if self._surface_output else len(self.contact._selected_host), inputs=[
            self.stepper.status, self.contact.energy, self.contact.penetration,
            self.contact.active, self.history, row], device=self.device)
        wp.launch(_elements, s.n_elem, inputs=[
            self.stepper.status, s.u, s.conn, s._corotational_grad_N, s.vol,
            s.lam_elem, s.mu_elem, wp.float64(self.total_volume), self.history, row], device=self.device)
        wp.launch(_check_row, N_CHANNELS-1, inputs=[self.history, row], device=self.device)
        contact_balance.observe(self, row, physical_row)
        if physical_row in (self.frame_steps if self._stream is not None else self._frame_map):
            off = (self._buffer_frames if self._stream is not None else self._frame_map[physical_row])*s.n_node
            wp.copy(self.frame_x, self.absolute, dest_offset=off, count=s.n_node)
            wp.copy(self.frame_u, self.displacement, dest_offset=off, count=s.n_node)
            wp.copy(self.frame_v, s.v, dest_offset=off, count=s.n_node)
            if self._surface_output:
                wp.copy(self.frame_contact_force, self.contact.forces, dest_offset=off, count=s.n_node)
            if self._stream is not None:
                self._buffer_frames += 1
                self._buffer_frame_steps.append(physical_row)
        if self._stream is not None:
            self._buffer_rows += 1

    def _flush_stream(self):
        if self._stream is None:
            return
        if self._stream.failed:
            raise RuntimeError("stream has failed")
        try:
            self.stepper.check()
            if not self._buffer_rows:
                return
            rows, frames = self._buffer_rows, self._buffer_frames
            data = dict(history=self.history.numpy()[:rows],
                        balance=self.balance.numpy()[:rows],
                        frame_steps=np.asarray(self._buffer_frame_steps, dtype=np.int64))
            names = ("frame_x", "frame_u", "frame_v") + (("frame_contact_force",) if self._surface_output else ())
            for name in names:
                data[name] = getattr(self,name).numpy()[:frames*self.solid.n_node]
            self._stream.append(self._stream.rows, data)
            self._buffer_rows = self._buffer_frames = 0
            self._buffer_frame_steps.clear()
        except Exception as exc:
            self._stream.fail(exc)
            raise

    def advance(self, row):
        if self._finished or type(row) is not int or row != self._next_step or row >= self.steps:
            raise ValueError("advance each step once in order")
        if self._stream is not None and self._stream.failed:
            raise RuntimeError("stream has failed")
        self._prepare()
        self._observe(row)
        self.stepper._trial(self.dt, self.f_ext)
        self.stepper._post_and_commit(self.f_ext)
        self._next_step += 1
        # Fixed-grid runner uses the same canonical time as its exported rows.
        self.stepper._time_s = self._next_step * self.dt
        if self._stream is not None and self._buffer_rows == self.output_plan["rows"]:
            self._flush_stream()

    def finish(self):
        if self._finished or self._next_step != self.steps:
            raise RuntimeError("finish once, after all steps")
        self._prepare()
        self._observe(self.steps)
        if self._stream is not None:
            self._flush_stream()
            try:
                self._stream.finish()
            except Exception as exc:
                self._stream.fail(exc)
                raise
        self._finished = True

    def resume(self):
        """Continue a checked native checkpoint or partially advanced runner."""
        if self._finished:
            raise RuntimeError("runner already finished")
        self.stepper.check()
        for row in range(self._next_step, self.steps):
            self.advance(row)
        self.finish()
        self.stepper.check()
        return self.extract()

    def run(self):
        if self._next_step != 0 or self._finished:
            raise RuntimeError("run requires a fresh one-shot runner")
        wp.synchronize_device(self.device)
        start = time.perf_counter()
        for row in range(self.steps):
            self.advance(row)
        self.finish()
        wp.synchronize_device(self.device)
        elapsed = time.perf_counter()-start
        self.stepper.check()
        return elapsed

    def extract(self):
        if not self._finished:
            raise RuntimeError("cannot export incomplete run")
        # Mandatory error boundary BEFORE any history or frame readback.
        self.stepper.check()
        if self._stream is not None:
            if not self._stream.complete or self._stream.failed:
                raise RuntimeError("stream is not complete")
            return dict(stream_path=str(self._stream.path),
                        history_format="simtalks-resident-chunks-v1",
                        summary=dict(self._stream.summary.values),
                        output_plan=dict(self.output_plan), time_scheme=self.time_scheme)
        h = self.history.numpy()
        if not np.isfinite(h).all() or np.any(h[:,35] != 0):
            raise FloatingPointError("nonfinite resident observation")
        if np.any(h[:,22] < COROTATIONAL_JACOBIAN_MIN):
            raise FloatingPointError("invalid observed deformation Jacobian")
        history = dict(
            time_s=np.arange(self.steps+1, dtype=np.float64)*self.dt,
            com_position_m=h[:,:3]/self.mass,
            momentum_kg_m_s=h[:,3:6], angular_momentum_kg_m2_s=h[:,6:9],
            contact_force_n=h[:,9:12], contact_torque_nm=h[:,12:15],
            external_torque_nm=h[:,15:18], kinetic_energy_j=h[:,18],
            strain_energy_j=h[:,19], contact_energy_j=h[:,20], gravity_work_j=h[:,21],
            minimum_jacobian=h[:,22], max_stretch_norm=h[:,23],
            max_penetration_m=h[:,24], active_nodes=h[:,25],
            cauchy_stress_pa=h[:,26:35].reshape((-1,3,3)))
        velocity_times = np.arange(self.steps+1, dtype=np.float64)*self.dt
        if self.time_scheme == "central_difference":
            velocity_times[1:] -= 0.5*self.dt
        history["velocity_time_s"] = velocity_times
        result = dict(history=history, time_scheme=self.time_scheme,
                      velocity_kind=("staggered_after_initial" if self.time_scheme == "central_difference" else "legacy_algorithmic"),
                      kinetic_energy_time="velocity_time_s",
                      angular_momentum_time="position_at_time_s_cross_momentum_at_velocity_time_s")
        if self.frame_steps:
            shape = (len(self.frame_steps), self.solid.n_node, 3)
            result["frames"] = dict(
                time_s=np.asarray(self.frame_steps)*self.dt,
                positions=self.frame_x.numpy().reshape(shape),
                displacement=self.frame_u.numpy().reshape(shape),
                velocity=self.frame_v.numpy().reshape(shape),
                velocity_time_s=velocity_times[self.frame_steps])
        result["balance"] = contact_balance.extract(self, h, self.balance.numpy())
        return result
