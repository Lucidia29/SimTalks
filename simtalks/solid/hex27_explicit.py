"""Restricted Cartesian Q2/GLL explicit plane-drop backend.

Opt-in research-to-program integration of the qualified S31 kernels. This is
not a general mesh/contact/material replacement for FemSolid. Units are SI.
Checkpoint reproducibility requires identical sources and runtime/device.
"""
from pathlib import Path
import hashlib
import json
import math
import zipfile
import numpy as np
import warp as wp
from ._hex27_contact import Hex27Plane
from ._hex27_observe import ChunkObserver
from ._hex27_gll import material
from .hex27_history import (Hex27History, canonical, checked_npz, write_npz,
                            iter_hex27_history, file_sha)
from .resident_checkpoint import _runtime, _digest

MIB = 1024**2
GIB = 1024**3
_VERSION = "simtalks-cartesian-q2-checkpoint-v1"
_SOURCE = ("hex27_explicit.py", "hex27_history.py", "_hex27_gll.py",
           "_hex27_contact.py", "_hex27_observe.py", "fem_explicit.py",
           "history_stream.py", "resident_checkpoint.py")


def _source():
    return {n: file_sha(Path(__file__).with_name(n)) for n in _SOURCE}


def _integer(value, name, lo=1, hi=2**31-2):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(name+" must be an integer in [%d, %d]" % (lo, hi))
    return value


def hex27_memory_plan(counts, *, steps, stride=1, probes=27, chunk_rows=256,
                      model_budget_bytes=6*GIB, output_budget_bytes=64*MIB,
                      disk_budget_bytes=2*GIB, outer_order=7):
    """Conservative allocation envelopes, not a runtime/driver VRAM hard cap.

    Model envelope includes construction and checkpoint staging. Output envelope
    and graph batch count are independent of the requested simulation duration.
    The disk budget is checked here and again before every chunk publication.
    """
    try:
        counts = tuple(counts)
    except TypeError as exc:
        raise ValueError("three positive integer counts required") from exc
    if len(counts) != 3:
        raise ValueError("three positive integer counts required")
    for n in counts:
        _integer(n, "counts")
    for val, name in [(steps, "steps"), (stride, "stride"), (probes, "probes"),
                      (chunk_rows, "chunk_rows"), (model_budget_bytes, "model budget"),
                      (output_budget_bytes, "output budget"), (disk_budget_bytes, "disk budget")]:
        _integer(val, name, hi=2**63-1)
    _integer(steps, "steps")
    _integer(stride, "stride")
    _integer(probes, "probes", hi=4096)
    _integer(chunk_rows, "chunk_rows", hi=16384)
    _integer(outer_order, "outer_order", lo=3, hi=31)
    ne = math.prod(counts)
    nn = math.prod(2*n+1 for n in counts)
    nf = 2*sum(counts[i]*counts[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    if ne*27 >= 2**31-1 or nn >= 2**31-1 or nf*9 >= 2**31-1:
        raise MemoryError("mesh connectivity exceeds int32 indexing")
    model_device = 204*nn+3240*ne+160*nf+16*outer_order+652*probes+4096
    host_envelope = 1024*nn+4096*ne+512*nf+4096*probes+4*MIB
    model_envelope = model_device+host_envelope
    if model_envelope > model_budget_bytes:
        raise MemoryError("Cartesian Hex27 model/checkpoint envelope exceeds budget")
    def output(rows):
        return rows*56+((rows+stride-1)//stride+1)*probes*72
    def envelope(rows):
        return 4*output(rows)+rows*32+65536
    if envelope(1) > output_budget_bytes:
        raise MemoryError("one output row exceeds output budget")
    lo, hi = 1, chunk_rows
    while lo < hi:
        mid = (lo+hi+1)//2
        if envelope(mid) <= output_budget_bytes:
            lo = mid
        else:
            hi = mid-1
    cap = lo
    disk = (steps+1)*64+(steps//stride+1)*(8+probes*72)
    disk += ((steps+cap)//cap)*16384+1024*1024
    if disk > disk_budget_bytes:
        raise MemoryError("planned history exceeds disk budget")
    return dict(nodes=nn, elements=ne, faces=nf, capacity=cap,
                model_owned_device_upper_bytes=model_device,
                model_host_staging_envelope_bytes=host_envelope,
                model_combined_envelope_bytes=model_envelope,
                output_owned_device_bytes=output(cap),
                output_staging_envelope_bytes=envelope(cap),
                planned_disk_upper_bytes=disk, graph_batch_limit=100,
                model_budget_bytes=model_budget_bytes, output_budget_bytes=output_budget_bytes,
                disk_budget_bytes=disk_budget_bytes,
                excludes="Warp/CUDA allocator cache, graph/runtime/driver allocations, other processes")


class CartesianHex27PlaneDrop:
    """Fixed-dt, positive diagonal mass Q2 block above the frictionless y=0 plane.

    Construct with physical integer-time initial_velocity, then advance(n) or
    run(). Output always streams. initial_displacement and fixed_mask are optional
    node arrays in Cartesian node order; fixed nodes must have zero u and v.
    """
    def __init__(self, counts, *, dt, steps, stream_path, lengths=(.02, .01, .01),
                 E=1e6, nu=.25, rho=1000., kappa=1e8, outer_order=7,
                 initial_displacement=None, initial_velocity=None, fixed_mask=None,
                 probe_points=None, probe_stride=1, chunk_rows=256, device="cuda:0",
                 model_budget_bytes=6*GIB, output_budget_bytes=64*MIB,
                 disk_budget_bytes=2*GIB):
        lengths = np.asarray(lengths, dtype=np.float64)
        if lengths.shape != (3,) or not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("three finite positive reference lengths required")
        material(E, nu)
        if not np.isfinite(rho) or rho <= 0 or not np.isfinite(kappa) or kappa < 0:
            raise ValueError("rho>0 and kappa>=0 required")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("finite positive dt required")
        if probe_points is None:
            probe_points = lengths[None, :]/2
        points = np.array(probe_points, dtype=np.float64, copy=True)
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points > lengths)):
            raise ValueError("finite reference probe points inside block required")
        counts = tuple(counts)
        plan = hex27_memory_plan(counts, steps=steps, stride=probe_stride, probes=len(points),
             chunk_rows=chunk_rows, model_budget_bytes=model_budget_bytes,
             output_budget_bytes=output_budget_bytes, disk_budget_bytes=disk_budget_bytes,
             outer_order=outer_order)
        if Path(stream_path).exists():
            raise FileExistsError(stream_path)
        nn = plan["nodes"]
        if fixed_mask is None:
            fixed = np.zeros(nn, dtype=np.int32)
        else:
            f = np.asarray(fixed_mask)
            if f.shape != (nn,) or not np.isin(f, [0, 1]).all():
                raise ValueError("fixed_mask must contain one boolean/0/1 per node")
            fixed = f.astype(np.int32)
        def state_array(value):
            a = np.zeros((nn, 3), dtype=np.float64) if value is None else np.array(value, dtype=np.float64, copy=True)
            if a.shape != (nn, 3) or not np.isfinite(a).all() or np.any(a[fixed != 0] != 0):
                raise ValueError("finite nodal initial state with zero fixed nodes required")
            return a
        u, v = state_array(initial_displacement), state_array(initial_velocity)
        config = dict(counts=list(counts), lengths=lengths.tolist(), E=float(E), nu=float(nu),
                      rho=float(rho), kappa=float(kappa), outer_order=outer_order,
                      dt=float(dt), steps=steps, points=points.tolist(), stride=probe_stride,
                      capacity=plan["capacity"], model_budget_bytes=model_budget_bytes,
                      output_budget_bytes=output_budget_bytes, disk_budget_bytes=disk_budget_bytes)
        self._build(config, plan, fixed, u, v, 0, device, stream_path, None)

    def _build(self, config, plan, fixed, u, velocity, step, device, stream_path, prefix):
        self._config = config
        self.memory_plan = plan
        self._error = None
        self._step = step
        self._finished = bool(prefix is not None and prefix["meta"]["state"] == "complete")
        s = Hex27Plane(config["counts"], lengths=config["lengths"], E=config["E"], nu=config["nu"],
                       rho=config["rho"], kappa=config["kappa"], outer_order=config["outer_order"],
                       fixed=fixed, device=device)
        self._s = s
        dt = config["dt"]
        if not np.isfinite(s.dtcrit) or s.dtcrit <= 0 or dt > s.dtcrit:
            raise ValueError("dt exceeds combined bulk/contact elastic bound")
        if prefix is None:
            s.initialize(u, velocity, dt)
        else:
            # Restore the preceding-half velocity directly: never initialize it
            # as an integer-time velocity or apply the startup half kick twice.
            s.dt = dt
            s.u.assign(u)
            s.v.assign(velocity)
            s.accepted.assign(np.array([step], dtype=np.int32))
            s._stress(s.u)
            s._forces()
            s.check()
        points = np.asarray(config["points"], dtype=np.float64)
        self._base = step+1 if prefix is not None else 0
        self._observer = ChunkObserver(s, config["capacity"], config["stride"], points, self._base)
        # No GPU output grows with total steps. Runtime graph storage is bounded
        # to one graph of at most 100 steps by ChunkObserver.
        if s.owned_bytes > plan["model_owned_device_upper_bytes"]+plan["output_owned_device_bytes"]:
            raise MemoryError("owned allocation accounting exceeded preflight")
        self._history = Hex27History(stream_path, steps=config["steps"], dt=dt,
             capacity=config["capacity"], stride=config["stride"], points=points,
             disk_budget_bytes=config["disk_budget_bytes"], prefix=prefix,
             memory_budget_bytes=config["output_budget_bytes"])

    @property
    def step_index(self):
        return self._step

    @property
    def dt(self):
        return self._config["dt"]

    @property
    def steps(self):
        return self._config["steps"]

    @property
    def owned_device_bytes(self):
        return self._s.owned_bytes

    def _check(self):
        if self._error is not None:
            raise RuntimeError("run is failed: "+str(self._error))
        self._s.check()
        if int(self._s.accepted.numpy()[0]) != self._step:
            raise RuntimeError("solver/runner accepted step mismatch")

    def time_state(self):
        self._check()
        return dict(step_index=self._step, position_time_s=self._step*self.dt,
                    velocity_time_s=(self._step-.5)*self.dt, dt=self.dt,
                    stored_velocity="preceding_half", diagnostic_velocity="integer_synchronized",
                    time_scheme="fixed_dt_central_difference")

    def _flush(self):
        end = self._step+1
        rows = end-self._base
        if rows == 0:
            return
        c = self._config
        first = ((self._base+c["stride"]-1)//c["stride"])*c["stride"]
        ps = np.arange(first, end, c["stride"], dtype=np.int64)
        self._history.append(np.arange(self._base, end, dtype=np.int64),
             self._observer.scalars.numpy()[:rows].copy(), ps,
             self._observer.probes.numpy()[:len(ps)].copy())
        self._base = end
        self._observer.base.assign(np.array([end], dtype=np.int32))

    def advance(self, count):
        _integer(count, "step count")
        self._check()
        if self._finished or self._step+count > self.steps:
            raise ValueError("requested batch exceeds remaining steps")
        target = self._step+count
        try:
            while self._step < target:
                free = self._config["capacity"]-(self._step+1-self._base)
                if free == 0:
                    self._flush()
                    free = self._config["capacity"]
                n = min(target-self._step, free, self.memory_plan["graph_batch_limit"])
                self._observer.advance(n)
                self._step += n
                if self._step+1-self._base == self._config["capacity"]:
                    self._flush()
            return self.time_state()
        except Exception as exc:
            self._error = exc
            self._step = int(self._s.accepted.numpy()[0])
            try:
                self._history.fail(exc)
            except Exception:
                pass
            raise

    def finish(self):
        self._check()
        if self._step != self.steps:
            raise ValueError("advance to the requested final step before finish")
        try:
            self._flush()
            self._history.finish()
            self._finished = True
        except Exception as exc:
            self._error = exc
            try:
                self._history.fail(exc)
            except Exception:
                pass
            raise
        return dict(stream_path=str(self._history.path), steps=self._step,
                    owned_device_bytes=self.owned_device_bytes)

    def run(self):
        if self._step < self.steps:
            self.advance(self.steps-self._step)
        return self.finish()

    def snapshot(self):
        self._check()
        s = self._s
        u, vh, force = s.u.numpy(), s.v.numpy(), s.force.numpy()
        velocity = vh-.5*self.dt*force/s.mass[:, None]
        velocity[s.fixed != 0] = 0
        sampler = (self._observer.ids, self._observer.grads)
        from ._hex27_gll import sample_stress
        # Reuse bounded observer storage for point evaluation outside graph
        # output, with dedicated temporary arrays that do not enter _arrays.
        out = wp.empty(len(sampler[0]), dtype=wp.mat33d, device=s.device)
        jac = wp.empty(len(sampler[0]), dtype=wp.float64, device=s.device)
        wp.launch(sample_stress, len(sampler[0]), inputs=[s.u, s.c, *sampler, s.lam, s.mu, out, jac], device=s.device)
        stress = out.numpy()
        if not np.isfinite(stress).all() or np.any(jac.numpy() <= 0):
            raise RuntimeError("invalid probe state")
        return dict(u=u, v_half=vh, velocity=velocity, stress_pa=stress,
                    time_state=self.time_state(), diagnostics=s.diagnostics())

    def save_checkpoint(self, path):
        """Save an accepted boundary and a checked output prefix, exclusively."""
        self._check()
        if Path(path).exists():
            raise FileExistsError(path)
        try:
            self._flush()
        except Exception as exc:
            self._error = exc
            try:
                self._history.fail(exc)
            except Exception:
                pass
            raise
        arrays = dict(u=self._s.u.numpy(), v_half=self._s.v.numpy(), fixed=self._s.fixed.copy())
        meta = dict(version=_VERSION, config=self._config, clock=self.time_state(),
                    runtime=_runtime(self._s.device), source=_source(),
                    finished=self._finished, prefix=self._history.checkpoint(),
                    fields={k: _digest(v) for k, v in arrays.items()})
        raw = canonical(meta)
        write_npz(path, dict(arrays, metadata=np.frombuffer(raw, dtype=np.uint8),
                            metadata_sha=np.frombuffer(hashlib.sha256(raw).digest(), dtype=np.uint8)))
        return dict(path=str(Path(path).resolve()), sha256=file_sha(path), step_index=self._step)

    @classmethod
    def load_checkpoint(cls, path, *, stream_path, device=None,
                        model_budget_bytes=6*GIB, output_budget_bytes=64*MIB,
                        disk_budget_bytes=2*GIB):
        """Fork an exact prefix, bounded by caller budgets.

        File metadata cannot increase these limits. Supply larger explicit
        budgets when restoring a model that exceeds the defaults.
        """
        if Path(stream_path).exists():
            raise FileExistsError(stream_path)
        # Metadata is small, numeric and bounded before loading other arrays.
        with zipfile.ZipFile(path) as z:
            if (len(z.namelist()) != 5 or set(z.namelist()) !=
                    {"u.npy", "v_half.npy", "fixed.npy", "metadata.npy", "metadata_sha.npy"}):
                raise ValueError("checkpoint members mismatch")
            for name in ("metadata.npy", "metadata_sha.npy"):
                if z.getinfo(name).file_size > 1024*1024:
                    raise ValueError("oversized checkpoint metadata")
                with z.open(name) as f:
                    version = np.lib.format.read_magic(f)
                    if version != (1, 0):
                        raise ValueError("unsupported checkpoint metadata header")
                    shape, fortran, typ = np.lib.format.read_array_header_1_0(f)
                    if (typ != np.dtype("uint8") or fortran or len(shape) != 1
                            or not 1 <= shape[0] <= 1024*1024
                            or z.getinfo(name).file_size != f.tell()+shape[0]
                            or (name == "metadata_sha.npy" and shape != (32,))):
                        raise ValueError("invalid checkpoint metadata header")
        with np.load(path, allow_pickle=False) as z:
            raw = z["metadata"].tobytes()
            if hashlib.sha256(raw).digest() != z["metadata_sha"].tobytes():
                raise ValueError("checkpoint metadata checksum mismatch")
        m = json.loads(raw)
        if m["version"] != _VERSION or m["source"] != _source():
            raise ValueError("checkpoint version/source mismatch")
        selected = m["runtime"]["device"] if device is None else device
        if m["runtime"] != _runtime(selected):
            raise ValueError("checkpoint runtime/device mismatch")
        c = dict(m["config"])
        for key, limit in (("model_budget_bytes", model_budget_bytes),
                           ("output_budget_bytes", output_budget_bytes),
                           ("disk_budget_bytes", disk_budget_bytes)):
            _integer(limit, "caller "+key, hi=2**63-1)
            _integer(c[key], "saved "+key, hi=2**63-1)
            c[key] = min(c[key], limit)
        lengths = np.asarray(c["lengths"])
        points = np.asarray(c["points"])
        if (lengths.shape != (3,) or not np.isfinite(lengths).all() or np.any(lengths <= 0)
                or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points > lengths)):
            raise ValueError("checkpoint reference geometry mismatch")
        material(c["E"], c["nu"])
        if (not np.isfinite(c["rho"]) or c["rho"] <= 0 or not np.isfinite(c["kappa"])
                or c["kappa"] < 0 or not np.isfinite(c["dt"]) or c["dt"] <= 0):
            raise ValueError("invalid checkpoint material/time step")
        plan = hex27_memory_plan(c["counts"], steps=c["steps"], stride=c["stride"],
              probes=len(points), chunk_rows=c["capacity"], outer_order=c["outer_order"],
              model_budget_bytes=c["model_budget_bytes"], output_budget_bytes=c["output_budget_bytes"],
              disk_budget_bytes=c["disk_budget_bytes"])
        if plan["capacity"] != c["capacity"]:
            raise ValueError("checkpoint output budget mismatch")
        clock = m["clock"]
        n = _integer(clock["step_index"], "checkpoint step", lo=0, hi=c["steps"])
        expected = dict(step_index=n, position_time_s=n*c["dt"],
                        velocity_time_s=(n-.5)*c["dt"], dt=c["dt"],
                        stored_velocity="preceding_half", diagnostic_velocity="integer_synchronized",
                        time_scheme="fixed_dt_central_difference")
        if clock != expected or type(m["finished"]) is not bool:
            raise ValueError("checkpoint time layer mismatch")
        prefix = m["prefix"]
        pm = prefix["meta"]
        if (pm["rows"] != n+1 or (m["finished"] and n != c["steps"])
                or (pm["state"] == "complete") != m["finished"]):
            raise ValueError("checkpoint output/solver boundary mismatch")
        nn = plan["nodes"]
        shapes = dict(u=((nn, 3), "float64"), v_half=((nn, 3), "float64"),
                      fixed=((nn,), "int32"), metadata=((len(raw),), "uint8"),
                      metadata_sha=((32,), "uint8"))
        data = checked_npz(path, shapes, max_payload_bytes=c["model_budget_bytes"])
        if set(m["fields"]) != {"u", "v_half", "fixed"}:
            raise ValueError("checkpoint fields mismatch")
        for k in m["fields"]:
            if _digest(data[k]) != m["fields"][k]:
                raise ValueError("checkpoint array checksum mismatch: "+k)
        fixed = data["fixed"]
        if (not np.isin(fixed, [0, 1]).all() or np.any(data["u"][fixed != 0] != 0)
                or np.any(data["v_half"][fixed != 0] != 0)):
            raise ValueError("checkpoint fixed node mismatch")
        obj = cls.__new__(cls)
        obj._build(c, plan, fixed, data["u"], data["v_half"], n, selected, stream_path, prefix)
        obj._check()
        return obj
