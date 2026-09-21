"""Bounded Phase10 storage and finished-run export; no integration is performed.

The caller must pin OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS
to 1 before importing NumPy/Warp in the child process. Callback stages receive
only a string, for resource observation; callbacks must not mutate the runner.
"""
import copy
import hashlib
import math
from pathlib import Path
import zipfile

import numpy as np

PAYLOAD_BLOCK_BYTES = 16 * 1024 * 1024


def _dtype(value):
    d = np.dtype(value)
    if (d.hasobject or d.fields is not None or d.subdtype is not None
            or d.metadata or d.kind not in "biufcU" or d.itemsize <= 0
            or d.itemsize > PAYLOAD_BLOCK_BYTES or not type(d)._legacy):
        raise TypeError("only built-in numeric or fixed Unicode dtypes are allowed")
    return d


def _blocks(array):
    # Logical C order even for Fortran, negative-stride or column views.
    with np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                   order="C", buffersize=PAYLOAD_BLOCK_BYTES // array.itemsize) as it:
        for block in it:
            if block.nbytes > PAYLOAD_BLOCK_BYTES:
                raise RuntimeError("payload block exceeds 16 MiB")
            yield block


def _finite(array):
    if array.dtype.kind != "U":
        for block in _blocks(array):
            if not np.isfinite(block).all():
                raise FloatingPointError("nonfinite trajectory/member")


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(PAYLOAD_BLOCK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


class StoredNPZ:
    """Exclusive, poisoned-on-failure ZIP_STORED writer.

    schema: name -> {dtype: string, shape: tuple/list}.
    write accepts an ndarray or a scalar, never converts lists/full datasets.
    finish is idempotent and returns JSON-only metadata. A normal context exit
    also finishes; missing fields raise. Failure leaves its partial archive
    as failed evidence and makes successful finish permanently unavailable.
    """

    def __init__(self, path, schema):
        if not isinstance(schema, dict) or not schema:
            raise ValueError("nonempty schema required")
        self.path = Path(path)
        self._schema = {}
        for name, entry in schema.items():
            if (not isinstance(name, str) or not name or name in (".", "..")
                    or any(c in name for c in ("/", "\\", "\0"))):
                raise ValueError("unsafe field name")
            if not isinstance(entry, dict) or set(entry) != {"dtype", "shape"}:
                raise ValueError("schema entries require exactly dtype and shape")
            shape = entry["shape"]
            if (not isinstance(shape, (tuple, list))
                    or any(type(n) is not int or n < 0 for n in shape)):
                raise ValueError("shape must contain nonnegative Python integers")
            self._schema[name] = (_dtype(entry["dtype"]), tuple(shape))
        self._fields = {}
        self._failed = False
        self._result = None
        self._zip = zipfile.ZipFile(self.path, "x", compression=zipfile.ZIP_STORED,
                                    allowZip64=True)

    def __enter__(self):
        return self

    def _abort(self):
        self._failed = True
        self._zip.close()

    def __exit__(self, typ, value, traceback):
        if typ is not None:
            self._abort()
        elif self._result is None:
            self.finish()
        return False

    def write(self, name, array):
        if self._failed or self._result is not None:
            raise RuntimeError("writer failed or finished")
        try:
            if name not in self._schema or name in self._fields:
                raise ValueError("unknown or duplicate field: " + str(name))
            if not isinstance(array, (np.ndarray, np.generic, bool, int, float,
                                      complex, str)):
                raise TypeError("write requires an ndarray or scalar")
            a = np.asarray(array)
            d, shape = self._schema[name]
            if _dtype(a.dtype).str != d.str or a.shape != shape:
                raise ValueError("wrong dtype or shape for " + name)
            h = hashlib.sha256()
            total = largest = 0
            with self._zip.open(name + ".npy", "w", force_zip64=True) as member:
                # Header intentionally records C order, not input memory layout.
                np.lib.format.write_array_header_1_0(
                    member, {"descr": d.str, "fortran_order": False, "shape": shape})
                for block in _blocks(a):
                    if d.kind != "U" and not np.isfinite(block).all():
                        raise FloatingPointError("nonfinite member " + name)
                    payload = block.tobytes(order="C")
                    if member.write(payload) != len(payload):
                        raise OSError("short NPY payload write")
                    h.update(payload)
                    total += len(payload)
                    largest = max(largest, len(payload))
                    del payload, block
            if total != math.prod(shape) * d.itemsize:
                raise OSError("incomplete NPY payload")
            self._fields[name] = dict(dtype=d.str, shape=list(shape), order="C",
                                     payload_sha256=h.hexdigest(), bytes=total,
                                     payload_bytes=total,
                                     max_payload_block_bytes=largest)
        except BaseException:
            self._abort()
            raise

    def finish(self):
        if self._failed:
            raise RuntimeError("failed writer has no successful metadata")
        if self._result is not None:
            return copy.deepcopy(self._result)
        try:
            missing = set(self._schema) - set(self._fields)
            if missing:
                raise ValueError("missing fields: " + ", ".join(sorted(missing)))
            self._zip.close()
            result = dict(schema_version=1, complete=True, format="NPZ_ZIP_STORED",
                          path=str(self.path), archive_bytes=self.path.stat().st_size,
                          archive_sha256=_sha(self.path), fields=self._fields)
            self._result = result
            return copy.deepcopy(result)
        except BaseException:
            self._abort()
            raise


# Surface history column25 is active_faces; column35 is internal invalid count.
_HISTORY = (
    ("momentum_kg_m_s", 3, 6), ("angular_momentum_kg_m2_s", 6, 9),
    ("contact_force_n", 9, 12), ("contact_torque_nm", 12, 15),
    ("external_torque_nm", 15, 18), ("kinetic_energy_j", 18, None),
    ("strain_energy_j", 19, None), ("contact_energy_j", 20, None),
    ("gravity_work_j", 21, None), ("minimum_jacobian", 22, None),
    ("max_stretch_norm", 23, None), ("max_penetration_m", 24, None),
    ("cauchy_stress_pa", 26, 35), ("active_faces", 25, None),
)
_BASE_HISTORY = (("contact_energy", 20), ("strain_energy", 19),
                 ("minimum_jacobian", 22), ("max_stretch_norm", 23))


def gpu_schema(samples, nodes, *, time_scheme="legacy_kick_drift"):
    """Legacy25 members; central differences add explicit velocity time labels."""
    if type(samples) is not int or samples < 2 or type(nodes) is not int or nodes < 1:
        raise ValueError("positive node count and at least two native states required")
    result = {"time_s": {"dtype": "<f8", "shape": (samples,)}}
    for name in ("x", "v", "contact_force"):
        result[name] = {"dtype": "<f8", "shape": (samples, nodes, 3)}
    for name, _ in _BASE_HISTORY:
        result[name] = {"dtype": "<f8", "shape": (samples,)}
    result["mass"] = {"dtype": "<f8", "shape": (nodes,)}
    result["gpu_time_s"] = {"dtype": "<f8", "shape": (samples,)}
    result["gpu_com_position_m"] = {"dtype": "<f8", "shape": (samples, 3)}
    for name, start, stop in _HISTORY:
        tail = (3, 3) if name == "cauchy_stress_pa" else (() if stop is None else (stop-start,))
        result["gpu_" + name] = {"dtype": "<f8", "shape": (samples,) + tail}
    if time_scheme == "central_difference":
        result["velocity_time_s"] = {"dtype": "<f8", "shape": (samples,)}
        result["time_scheme"] = {"dtype": "<U18", "shape": ()}
    elif time_scheme != "legacy_kick_drift":
        raise ValueError("unknown time scheme")
    return result


def _notify(callback, stage):
    if callback is not None:
        callback(stage)


def _write_history(writer, run, h):
    t = np.arange(run.steps + 1, dtype=np.float64) * run.dt
    writer.write("time_s", t)
    writer.write("gpu_time_s", t)
    if getattr(run, "time_scheme", "legacy_kick_drift") == "central_difference":
        t[1:] -= 0.5*run.dt
        writer.write("velocity_time_s", t)
        writer.write("time_scheme", np.asarray("central_difference", dtype="<U18"))
    del t
    for name, column in _BASE_HISTORY:
        writer.write(name, h[:, column])
    writer.write("gpu_com_position_m", h[:, :3] / run.mass)
    for name, start, stop in _HISTORY:
        view = h[:, start] if stop is None else h[:, start:stop]
        if name == "cauchy_stress_pa":
            view = view.reshape((-1, 3, 3))
        writer.write("gpu_" + name, view)
        del view


def _write_mass(writer, run, callback):
    mass = run.solid.m_node.numpy()
    _notify(callback, "mass_read")
    writer.write("mass", mass)
    # Returning drops the ndarray/hidden Warp host base before next stage.


def _write_nodal(writer, run, name, attr, callback):
    raw = getattr(run, attr).numpy()
    _notify(callback, name + "_read")
    precision = getattr(run, "velocity_precision", "float32")
    if precision not in ("float32", "float64"):
        raise ValueError("unexpected resident velocity precision")
    expected_dtype = np.dtype(precision if name == "v" else "float64")
    if raw.dtype != expected_dtype or raw.shape != ((run.steps+1)*run.solid.n_node, 3):
        raise ValueError("unexpected resident nodal buffer " + name)
    view = raw.reshape((run.steps+1, run.solid.n_node, 3))
    if name == "v" and precision == "float32":
        value = view.astype(float)  # exact frozen phase6 gpu_run conversion
        _notify(callback, "v_cast")
    else:
        value = view
    writer.write(name, value)
    # No ndarray escapes this call, even as writer metadata.


def export_finished_gpu(run, path, stage_callback=None):
    """Export an already finished runner; never run/finish/reset or free devices.

    Callback stages: status_checked, history_read/released, mass_read/released,
    x_read/released, v_read/cast/released, contact_force_read/released,
    archive_finished. Callback failures abort and no success metadata returns.
    """
    if not run._finished or run._next_step != run.steps:
        raise RuntimeError("cannot export incomplete run")
    run.stepper.check()  # original mandatory boundary before history/frame readback
    _notify(stage_callback, "status_checked")
    samples = run.steps + 1
    schema = gpu_schema(samples, run.solid.n_node, time_scheme=getattr(run, "time_scheme", "legacy_kick_drift"))
    if (not np.isfinite(run.dt) or run.dt <= 0
            or len(run.frame_steps) != samples or len(run._frame_map) != samples
            or any(step != i or run._frame_map.get(i) != i
                   for i, step in enumerate(run.frame_steps))):
        raise ValueError("complete all-native frame protocol required")
    h = run.history.numpy()
    _notify(stage_callback, "history_read")
    if h.dtype != np.dtype("float64") or h.shape != (samples, 36):
        raise ValueError("history must be float64 [T,36]")
    _finite(h)
    if np.any(h[:, 35] != 0):
        raise FloatingPointError("nonfinite resident observation")
    if np.any(h[:, 22] < 1.e-5):
        raise FloatingPointError("invalid observed deformation Jacobian")
    if not np.isfinite(run.mass) or run.mass <= 0:
        raise ValueError("invalid resident mass")
    with StoredNPZ(path, schema) as writer:
        _write_history(writer, run, h)
        del h
        _notify(stage_callback, "history_released")
        _write_mass(writer, run, stage_callback)
        _notify(stage_callback, "mass_released")
        for name, attr in (("x", "frame_x"), ("v", "frame_v"),
                           ("contact_force", "frame_contact_force")):
            _write_nodal(writer, run, name, attr, stage_callback)
            _notify(stage_callback, name + "_released")
        result = writer.finish()
        result["velocity_precision"] = getattr(run, "velocity_precision", "float32")
        result["time_scheme"] = getattr(run, "time_scheme", "legacy_kick_drift")
        result["velocity_time"] = ("velocity_time_s" if result["time_scheme"] == "central_difference" else "legacy_algorithmic")
        _notify(stage_callback, "archive_finished")
    return result


def prepare_gpu(spec, dt, steps, *, velocity_precision="float64"):
    """Phase6 setup with float64 resident velocity by default.

    Calling this helper allocates a GPU runner and requires separate run
    authorization. It is not called by the CPU qualification suite.
    """
    if velocity_precision not in ("float32", "float64"):
        raise ValueError("velocity_precision must be float32 or float64")
    from simtalks.solid.fem_explicit import FemSolid
    from simtalks.solid.resident_surface_drop import ResidentSurfacePlaneDrop
    X = np.asarray(spec["reference"])
    solid = FemSolid(X, spec["elements"], E=spec["E"], nu=spec["nu"], rho=spec["rho"],
                     device="cuda:0", global_damping=0., kinematics="corotational",
                     mass_precision="float64")
    solid.set_state(x=np.asarray(spec["nominal_x"]), v=np.asarray(spec["nominal_v"]))
    np.testing.assert_array_equal(
        X + solid.u.numpy() + solid._position_offset.numpy()[0].astype(float),
        spec["initial_x"])
    np.testing.assert_array_equal(solid.v.numpy().astype(float), spec["initial_v"])
    np.testing.assert_allclose(solid.m_node.numpy(), spec["mass"], atol=1.e-15, rtol=0)
    return ResidentSurfacePlaneDrop(
        solid, faces=spec["boundary_faces"], kappa=spec["kappa"],
        point=spec["point"], normal=spec["normal"], dt=dt, steps=steps,
        frame_interval=1, velocity_precision=velocity_precision, time_scheme="legacy_kick_drift")
