"""Native restart of the undamped resident Tet4 state at checked boundaries.

NPZ contains data only (allow_pickle=False), a version, source/runtime identity,
and a digest of every field plus metadata. Restore creates a new exclusive
owner. Forces and memoryless penalty contact are freshly evaluated. This is
not a portable checkpoint across builds/devices or a history streaming format.
"""
from pathlib import Path
import hashlib
import json
import os
import platform
import tempfile
import numpy as np
import warp as wp

_VERSION = 1
_STATIC = ("X", "conn", "_corotational_grad_N", "vol", "lam_elem", "mu_elem",
           "m_node", "m_inv", "free_mask", "ne_ptr", "ne_elem", "ne_local",
           "_position_offset")
_DYNAMIC = ("x", "u", "v", "_corotational_runtime_minimum_jacobian")
_HOST = ("_X_host", "_conn_host", "E_elem_host", "nu_elem_host", "rho_elem_host",
         "_fixed_host", "_position_offset_host")
_SOURCE = ("fem_explicit.py", "resident_corotational.py", "resident_time.py",
           "resident_velocity64.py", "resident_corotational_drop.py",
           "resident_surface_drop.py", "device_contact.py",
           "device_surface_contact.py", "resident_checkpoint.py", "resident_fields.py", "mass_discretization.py", "contact_balance.py", "history_stream.py")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _source():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in _SOURCE}


def _runtime(device):
    d = wp.get_device(device)
    return dict(warp=wp.__version__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.platform(), device=str(d), device_name=d.name,
                arch=d.arch if d.is_cuda else None,
                driver=list(wp.get_cuda_driver_version()) if d.is_cuda else None)


def _digest(a):
    if a.dtype.hasobject or a.dtype.kind not in "biuf":
        raise ValueError("checkpoint requires numeric arrays")
    if not np.isfinite(a).all():
        raise ValueError("nonfinite checkpoint array")
    h = hashlib.sha256()
    h.update(_json(dict(dtype=a.dtype.str, shape=list(a.shape))).encode())
    data = memoryview(np.ascontiguousarray(a)).cast("B") if a.size else b""
    for start in range(0, len(data), 1<<20):
        h.update(data[start:start+(1<<20)])
    return h.hexdigest()


def _write(path, meta, arrays):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    meta = dict(meta, version=_VERSION, source=_source(),
                fields={k: _digest(v) for k, v in arrays.items()})
    encoded = _json(meta).encode()
    # Publish the complete file exclusively. A failed write never replaces
    # an existing checkpoint; the private temporary file is always cleaned.
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, metadata=np.frombuffer(encoded, dtype=np.uint8),
                     metadata_sha=np.frombuffer(hashlib.sha256(encoded).digest(), dtype=np.uint8),
                     **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dict(path=str(path.resolve()), version=_VERSION,
                sha256=_file_sha(path))


def _file_sha(path):
    from .history_stream import file_sha
    return file_sha(path)


def _read(path, kind, device):
    with np.load(path, allow_pickle=False) as z:
        raw = z["metadata"].tobytes()
        if hashlib.sha256(raw).digest() != z["metadata_sha"].tobytes():
            raise ValueError("checkpoint metadata checksum mismatch")
        meta = json.loads(raw)
        if meta["version"] != _VERSION or meta["kind"] != kind:
            raise ValueError("checkpoint version/kind mismatch")
        if meta["source"] != _source():
            raise ValueError("checkpoint source mismatch")
        selected = meta["runtime"]["device"] if device is None else device
        if meta["runtime"] != _runtime(selected):
            raise ValueError("checkpoint runtime/device mismatch")
        if set(z.files) != set(meta["fields"]) | {"metadata", "metadata_sha"}:
            raise ValueError("checkpoint member mismatch")
        arrays = {k: z[k] for k in meta["fields"]}
        for k, a in arrays.items():
            if _digest(a) != meta["fields"][k]:
                raise ValueError("checkpoint checksum mismatch: " + k)
    clock = meta["clock"]
    n, t, h = clock["step_index"], clock["position_time_s"], clock["previous_dt"]
    if (type(n) is not int or not 0 <= n < 2**31-1 or not np.isfinite(t) or t < 0
            or (n == 0 and (h is not None or t != 0))
            or (n > 0 and (h is None or not np.isfinite(h) or h <= 0 or t <= 0))):
        raise ValueError("invalid checkpoint clock")
    if clock["time_scheme"] not in ("central_difference", "legacy_kick_drift"):
        raise ValueError("invalid checkpoint time scheme")
    return meta, arrays, selected


def _collect(stepper):
    # This validates the current accepted geometry, including the zero-step
    # case. No staged trial is accepted as a restart state.
    if stepper._pending_dt is not None:
        raise RuntimeError("checkpoint requires a completed step boundary")
    stepper._validate(stepper._force_array(None))
    clock = stepper.time_state()
    s = stepper.solid
    arrays = {"solid_" + n: getattr(s, n).numpy().copy() for n in _STATIC + _DYNAMIC}
    arrays.update({"host_" + n: np.asarray(getattr(s, n)).copy() for n in _HOST})
    return dict(runtime=_runtime(stepper.device), clock=clock,
                velocity_precision=stepper.velocity_precision), arrays


def _new_solid(arrays, device):
    from .fem_explicit import FemSolid
    s = FemSolid(arrays["host__X_host"], arrays["host__conn_host"],
                 E=arrays["host_E_elem_host"], nu=arrays["host_nu_elem_host"],
                 rho=arrays["host_rho_elem_host"], device=device,
                 fixed_nodes=np.flatnonzero(arrays["host__fixed_host"]),
                 global_damping=0.0, kinematics="corotational", mass_precision="float64")
    # Retain custom lumped masses and driven masks, including their exact bytes.
    for n in _STATIC:
        _put(getattr(s, n), arrays["solid_" + n], n)
    s._free_mask_host = arrays["solid_free_mask"].copy()
    s._position_offset_host = arrays["host__position_offset_host"].copy()
    s._refresh_mass_cfl()
    return s


def _put(dest, value, name):
    current = dest.numpy()
    if value.shape != current.shape or value.dtype != current.dtype:
        raise ValueError("checkpoint shape/dtype mismatch: " + name)
    dest.assign(value)


def _restore(stepper, meta, arrays):
    for n in _DYNAMIC:
        _put(getattr(stepper.solid, n), arrays["solid_" + n], n)
    c = meta["clock"]
    stepper.attempted_steps = c["step_index"]
    stepper._time_s = c["position_time_s"]
    stepper._previous_dt = c["previous_dt"]
    stepper._validate(stepper._force_array(None))
    if stepper.time_state() != c:
        raise ValueError("checkpoint time-layer mismatch")


def save_stepper(stepper, path):
    meta, arrays = _collect(stepper)
    return _write(path, dict(meta, kind="stepper"), arrays)


def load_stepper(path, *, device=None):
    from .resident_corotational import ResidentCorotationalStepper
    meta, arrays, selected = _read(path, "stepper", device)
    s = _new_solid(arrays, selected)
    r = ResidentCorotationalStepper(s, velocity_precision=meta["velocity_precision"],
                                   time_scheme=meta["clock"]["time_scheme"])
    _restore(r, meta, arrays)
    return r


def save_drop(run, path):
    from .resident_surface_drop import ResidentSurfacePlaneDrop
    from .resident_corotational_drop import ResidentCorotationalPlaneDrop
    if type(run) not in (ResidentSurfacePlaneDrop, ResidentCorotationalPlaneDrop):
        raise TypeError("unsupported runner type")
    if run._next_step != run.stepper.attempted_steps:
        raise RuntimeError("runner and stepper boundary mismatch")
    if run._stream is not None:
        run._flush_stream()
    meta, arrays = _collect(run.stepper)
    surface = type(run) is ResidentSurfacePlaneDrop
    c = run.contact
    config = dict(surface=surface, dt=run.dt, steps=run.steps,
                  frame_steps=None if run._stream is not None else run.frame_steps,
                  frame_interval=run.frame_interval, gravity=run.gravity.tolist(),
                  point=[float(x) for x in c.point], normal=[float(x) for x in c.normal],
                  next_step=run._next_step, finished=run._finished,
                  initial_com=run.initial_com.tolist())
    if run._stream is not None:
        config["stream_prefix"] = run._stream.checkpoint()
        config["output_memory_budget_bytes"] = run.output_plan["output_memory_budget_bytes"]
        config["chunk_rows"] = run.output_plan["rows"]
        config["disk_budget_bytes"] = run._stream.meta["disk_budget_bytes"]
    if surface:
        config["kappa"] = c.kappa
        arrays["contact_faces"] = c.faces.numpy()
        arrays["contact_area"] = c.area.numpy()
    else:
        arrays["contact_selected"] = c.selected.numpy()
        arrays["contact_stiffness"] = c.stiffness.numpy()
    rows = 0 if run._stream is not None else (run.steps + 1 if run._finished else run._next_step)
    frames = 0 if run._stream is not None else sum(i < rows for i in run.frame_steps)
    arrays["history"] = run.history.numpy()[:rows].copy() if rows else np.empty((0,36),dtype=np.float64)
    arrays["balance"] = run.balance.numpy()[:rows].copy() if rows else np.empty((0,13),dtype=np.float64)
    for n in ("frame_x", "frame_u", "frame_v") + (("frame_contact_force",) if surface else ()):
        if frames:
            arrays[n] = getattr(run, n).numpy()[:frames*run.solid.n_node].copy()
        else:
            dtype = np.float32 if n == "frame_v" and run.velocity_precision == "float32" else np.float64
            arrays[n] = np.empty((0,3),dtype=dtype)
    return _write(path, dict(meta, kind="drop", config=config), arrays)


def load_drop(path, *, device=None, stream_path=None):
    from .resident_surface_drop import ResidentSurfacePlaneDrop
    from .resident_corotational_drop import ResidentCorotationalPlaneDrop
    meta, arrays, selected = _read(path, "drop", device)
    c = meta["config"]
    steps, n, frame_steps = c["steps"], c["next_step"], c["frame_steps"]
    if (type(steps) is not int or type(n) is not int or not 0 <= n <= steps
            or n != meta["clock"]["step_index"] or type(c["finished"]) is not bool
            or (c["finished"] and n != steps)):
        raise ValueError("invalid runner checkpoint progress")
    streaming = "stream_prefix" in c
    if streaming:
        if stream_path is None:
            raise ValueError("stream restart requires a new stream_path")
        interval = c["frame_interval"]
        prefix = c["stream_prefix"]
        want_rows = steps+1 if c["finished"] else n
        if prefix["rows"] != want_rows:
            raise ValueError("checkpoint stream/solver boundary mismatch")
    else:
        if stream_path is not None:
            raise ValueError("resident checkpoint has no stream prefix")
        interval = frame_steps[1] if len(frame_steps) > 1 else 0
        expected = list(range(0, steps+1, interval)) if interval else []
        if interval and expected[-1] != steps:
            expected.append(steps)
        if expected != frame_steps:
            raise ValueError("invalid checkpoint frame schedule")
    s = _new_solid(arrays, selected)
    kw = dict(point=c["point"], normal=c["normal"], gravity=c["gravity"],
              dt=c["dt"], steps=steps, frame_interval=interval,
              velocity_precision=meta["velocity_precision"],
              time_scheme=meta["clock"]["time_scheme"])
    if streaming:
        kw.update(stream_path=stream_path, _stream_prefix=c["stream_prefix"],
                  chunk_rows=c["chunk_rows"],
                  output_memory_budget_bytes=c["output_memory_budget_bytes"],
                  disk_budget_bytes=c["disk_budget_bytes"])
    if c["surface"]:
        r = ResidentSurfacePlaneDrop(s, faces=arrays["contact_faces"], kappa=c["kappa"], **kw)
        _put(r.contact.area, arrays["contact_area"], "contact_area")
    else:
        idx = arrays["contact_selected"]
        # Constructor gives global N-entry stiffness precedence. Use a global
        # vector so a nontrivial all-node permutation cannot permute k twice.
        k = np.ones(s.n_node)
        k[idx] = arrays["contact_stiffness"]
        r = ResidentCorotationalPlaneDrop(s, node_indices=idx, stiffness=k, **kw)
    # Avoid normalizing an already normalized vector a second time.
    r.contact.point = wp.vec3d(*c["point"])
    r.contact.normal = wp.vec3d(*c["normal"])
    _restore(r.stepper, meta, arrays)
    r.initial_com = np.asarray(c["initial_com"], dtype=float)
    r._next_step, r._finished = n, c["finished"]
    rows = 0 if streaming else (steps + 1 if r._finished else n)
    frames = 0 if streaming else sum(i < rows for i in frame_steps)
    if arrays["history"].shape != (rows, 36):
        raise ValueError("invalid checkpoint history")
    if rows:
        wp.copy(r.history, wp.array(arrays["history"], dtype=wp.float64, device=selected),
                count=rows*36)
    if arrays["balance"].shape != (rows, 13):
        raise ValueError("invalid checkpoint balance")
    if rows:
        wp.copy(r.balance, wp.array(arrays["balance"], dtype=wp.float64, device=selected), count=rows*13)
    for name in ("frame_x", "frame_u", "frame_v") + (("frame_contact_force",) if c["surface"] else ()):
        dest, values = getattr(r, name), arrays[name]
        if values.shape != (frames*s.n_node, 3) or values.dtype != dest.numpy().dtype:
            raise ValueError("invalid checkpoint frames")
        if len(values):
            wp.copy(dest, wp.array(values, dtype=dest.dtype, device=selected), count=len(values))
    if streaming and r._finished:
        r._stream.finish()
    return r
