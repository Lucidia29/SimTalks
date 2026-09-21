"""Checked, constant-memory chunks for the restricted Cartesian Q2 backend.

Every scalar row has an integer accepted step. Probe rows use the global stride.
A restart forks an immutable, checksummed prefix into a new directory.
"""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import zipfile
import numpy as np
from .history_stream import file_sha, _json

FORMAT = "simtalks-cartesian-q2-history-v1"
COLUMNS = ["momentum_x", "momentum_y", "momentum_z", "kinetic_j",
           "elastic_j", "contact_j", "contact_force_y_n"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked_npz(path, shapes, *, max_payload_bytes=64*1024**2, keys=None):
    """Check every header; budget and decode only requested numeric payloads."""
    if type(max_payload_bytes) is not int or max_payload_bytes < 1:
        raise ValueError("positive integer payload budget required")
    selected = set(shapes) if keys is None else set(keys)
    if not selected <= set(shapes):
        raise ValueError("unknown selected numeric member")
    total = 0
    for key, (shape, dtype) in shapes.items():
        typ = np.dtype(dtype)
        if typ.hasobject or typ.kind not in "biuf" or any(not isinstance(n, (int, np.integer)) or n < 0 for n in shape):
            raise ValueError("invalid expected numeric array")
        if key in selected:
            total += int(np.prod(shape, dtype=object))*typ.itemsize
    if total > max_payload_bytes:
        raise MemoryError("numeric payload exceeds caller memory budget")
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != len(shapes) or set(z.namelist()) != {k+".npy" for k in shapes}:
            raise ValueError("numeric archive member mismatch")
        for key, (shape, dtype) in shapes.items():
            with z.open(key+".npy") as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    actual, fortran, typ = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    actual, fortran, typ = np.lib.format.read_array_header_2_0(f)
                else:
                    raise ValueError("unsupported numeric header")
                if actual != tuple(shape) or fortran or typ != np.dtype(dtype):
                    raise ValueError("numeric shape/dtype mismatch: "+key)
                size = int(np.prod(shape, dtype=object))*typ.itemsize
                if z.getinfo(key+".npy").file_size != f.tell()+size:
                    raise ValueError("numeric member length mismatch")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in shapes if k in selected}
    for a in data.values():
        if not np.isfinite(a).all():
            raise ValueError("nonfinite numeric payload")
    return data


def write_npz(path, arrays):
    """Exclusive publication; never overwrite a checkpoint or a chunk."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name+".", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read_status(path):
    p = Path(path)/"status.json"
    if p.stat().st_size > 1024*1024:
        raise ValueError("oversized history metadata")
    m = json.loads(p.read_text(encoding="utf-8"))
    sha = m.pop("manifest_sha256", None)
    if sha != hashlib.sha256(canonical(m)).hexdigest():
        raise ValueError("history manifest checksum mismatch")
    validate_meta(m)
    return m


def validate_meta(m):
    if m["format"] != FORMAT or m["state"] not in ("running", "complete", "failed"):
        raise ValueError("unsupported history format/state")
    for k in ("steps", "capacity", "stride", "probes", "rows", "chunks", "index_bytes", "disk_budget_bytes"):
        if type(m[k]) is not int or m[k] < 0:
            raise ValueError("invalid history integer: "+k)
    if (not 1 <= m["steps"] < 2**31-1 or not 1 <= m["capacity"] <= 16384 or not 1 <= m["stride"] < 2**31-1
            or not 1 <= m["probes"] <= 4096 or not 0 <= m["rows"] <= m["steps"]+1
            or not np.isfinite(m["dt"]) or m["dt"] <= 0
            or m["scalar_columns"] != COLUMNS):
        raise ValueError("invalid history dimensions")
    points = np.asarray(m["points"])
    if points.shape != (m["probes"], 3) or not np.isfinite(points).all():
        raise ValueError("invalid history probes")
    if m["state"] == "complete" and m["rows"] != m["steps"]+1:
        raise ValueError("incomplete final history")


def records(path, limit):
    with Path(path).open("rb") as f:
        while f.tell() < limit:
            raw = f.readline(4097)
            if not raw or len(raw) > 4096 or not raw.endswith(b"\n") or f.tell() > limit:
                raise ValueError("invalid history index record")
            yield json.loads(raw)
        if f.tell() != limit:
            raise ValueError("invalid history prefix length")


def payload(path, rec, meta, *, scalars_only=False, memory_budget_bytes=64*1024**2):
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise ValueError("positive integer reader memory budget required")
    if type(rec["bytes"]) is not int or not 0 < rec["bytes"] <= meta["disk_budget_bytes"]:
        raise MemoryError("chunk file exceeds recorded disk budget")
    start, rows = rec["start"], rec["rows"]
    if (type(start) is not int or type(rows) is not int or start < 0
            or not 1 <= rows <= meta["capacity"] or start+rows > meta["steps"]+1):
        raise ValueError("invalid history chunk range")
    if rec["name"] != "chunk_%09d.npz" % rec["chunk"]:
        raise ValueError("invalid history chunk filename")
    p = Path(path)/rec["name"]
    if p.stat().st_size != rec["bytes"] or file_sha(p) != rec["sha256"]:
        raise ValueError("history chunk checksum mismatch")
    stride = meta["stride"]
    first = ((start+stride-1)//stride)*stride
    npb = len(range(first, start+rows, stride))
    shapes = dict(steps=((rows,), "int64"), scalars=((rows, 7), "float64"),
                  probe_steps=((npb,), "int64"), stress_pa=((npb, meta["probes"], 3, 3), "float64"))
    keys = {"steps", "scalars", "probe_steps"} if scalars_only else None
    data = checked_npz(p, shapes, max_payload_bytes=max(1, memory_budget_bytes//4), keys=keys)
    if not np.array_equal(data["steps"], np.arange(start, start+rows, dtype=np.int64)):
        raise ValueError("history step sequence mismatch")
    if not np.array_equal(data["probe_steps"], np.arange(first, start+rows, stride, dtype=np.int64)):
        raise ValueError("history probe schedule mismatch")
    return data


def iter_hex27_history(path, *, allow_partial=False, scalars_only=False,
                       memory_budget_bytes=64*1024**2):
    """Yield bounded chunks; reject incomplete output unless explicitly requested.

    Times are steps*dt, where dt and units are in read_status(path).
    This iterator does not concatenate the complete history. The caller sets
    the decode budget independently of file metadata. scalars_only verifies
    all headers and the whole file checksum but decodes only scalar/schedule
    arrays; it does not check unselected stress values for finiteness.
    """
    if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
        raise ValueError("positive integer reader memory budget required")
    path = Path(path)
    m = read_status(path)
    if m["state"] != "complete" and not allow_partial:
        raise ValueError("history is not complete")
    index = path/"index.jsonl"
    if index.stat().st_size != m["index_bytes"] or file_sha(index) != m["index_sha256"]:
        raise ValueError("history index checksum mismatch")
    rows = chunks = 0
    for rec in records(index, m["index_bytes"]):
        if rec["chunk"] != chunks or rec["start"] != rows:
            raise ValueError("history chunk sequence mismatch")
        d = payload(path, rec, m, scalars_only=scalars_only, memory_budget_bytes=memory_budget_bytes)
        rows += rec["rows"]
        chunks += 1
        yield d
    if rows != m["rows"] or chunks != m["chunks"]:
        raise ValueError("history row/chunk count mismatch")


class Hex27History:
    def __init__(self, path, *, steps, dt, capacity, stride, points, disk_budget_bytes,
                 prefix=None, memory_budget_bytes=64*1024**2):
        if type(memory_budget_bytes) is not int or memory_budget_bytes < 1:
            raise ValueError("positive integer prefix reader memory budget required")
        self.memory_budget_bytes = memory_budget_bytes
        self.path = Path(path).resolve()
        self.meta = dict(format=FORMAT, state="running", steps=steps, dt=dt,
                         capacity=capacity, stride=stride, probes=len(points), points=points.tolist(),
                         scalar_columns=COLUMNS, rows=0, chunks=0, index_bytes=0,
                         index_sha256=hashlib.sha256(b"").hexdigest(), disk_budget_bytes=disk_budget_bytes)
        validate_meta(self.meta)
        if self.path.exists():
            raise FileExistsError(self.path)
        # Validate source prefix fully before creating the destination.
        if prefix is not None:
            src = Path(prefix["path"])
            pm = prefix["meta"]
            validate_meta(pm)
            for k in ("format", "steps", "dt", "capacity", "stride", "probes", "points", "scalar_columns"):
                if pm[k] != self.meta[k]:
                    raise ValueError("restart history configuration mismatch: "+k)
            if pm["state"] == "failed":
                raise ValueError("failed history cannot restart")
            if pm["index_bytes"] > disk_budget_bytes:
                raise MemoryError("restart index exceeds caller disk budget")
            index = src/"index.jsonl"
            if file_sha(index, pm["index_bytes"]) != pm["index_sha256"]:
                raise ValueError("restart history index checksum mismatch")
            rows = chunks = disk_bytes = 0
            for rec in records(index, pm["index_bytes"]):
                disk_bytes += rec["bytes"]+len(canonical(rec))+1
                if disk_bytes > disk_budget_bytes:
                    raise MemoryError("restart prefix exceeds caller disk budget")
                if rec["chunk"] != chunks or rec["start"] != rows:
                    raise ValueError("restart history sequence mismatch")
                payload(src, rec, pm, memory_budget_bytes=memory_budget_bytes)
                rows += rec["rows"]
                chunks += 1
            if rows != pm["rows"] or chunks != pm["chunks"]:
                raise ValueError("restart history prefix count mismatch")
        self.path.mkdir(parents=True)
        self.index = self.path/"index.jsonl"
        self.index.touch(exist_ok=False)
        self.index_hash = hashlib.sha256()
        self.disk_bytes = 0
        if prefix is not None:
            # Copy each checked chunk using bounded I/O. Continued source output
            # cannot alter the exact prefix recorded by this checkpoint.
            import shutil
            for rec in records(src/"index.jsonl", pm["index_bytes"]):
                shutil.copyfile(src/rec["name"], self.path/rec["name"])
                self._record(rec)
            self.meta["state"] = pm["state"]
        self._status()

    def _record(self, rec):
        raw = canonical(rec)+b"\n"
        with self.index.open("ab") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        self.index_hash.update(raw)
        self.meta["rows"] += rec["rows"]
        self.meta["chunks"] += 1
        self.meta["index_bytes"] += len(raw)
        self.meta["index_sha256"] = self.index_hash.hexdigest()
        self.disk_bytes += rec["bytes"]+len(raw)

    def _status(self):
        _json(self.path/"status.json", dict(self.meta,
              manifest_sha256=hashlib.sha256(canonical(self.meta)).hexdigest()))

    def append(self, steps, scalars, probe_steps, stress):
        if self.meta["state"] != "running":
            raise RuntimeError("history writer is closed")
        rows = len(steps)
        start = self.meta["rows"]
        stride = self.meta["stride"]
        first = ((start+stride-1)//stride)*stride
        if not np.array_equal(steps, np.arange(start, start+rows, dtype=np.int64)):
            raise ValueError("noncontiguous output rows")
        if not np.array_equal(probe_steps, np.arange(first, start+rows, stride, dtype=np.int64)):
            raise ValueError("wrong output probe rows")
        arrays = dict(steps=steps, scalars=scalars, probe_steps=probe_steps, stress_pa=stress)
        expected = {"steps": (rows,), "scalars": (rows, 7),
                    "probe_steps": (len(probe_steps),),
                    "stress_pa": (len(probe_steps), self.meta["probes"], 3, 3)}
        if rows < 1 or rows > self.meta["capacity"] or start+rows > self.meta["steps"]+1:
            raise ValueError("output capacity exceeded")
        for k, a in arrays.items():
            typ = np.int64 if k in ("steps", "probe_steps") else np.float64
            if a.shape != expected[k] or a.dtype != typ or not np.isfinite(a).all():
                raise ValueError("invalid output payload: "+k)
        # Includes archive/index overhead, before writing anything.
        if self.disk_bytes+sum(a.nbytes for a in arrays.values())+16384 > self.meta["disk_budget_bytes"]:
            raise MemoryError("history disk budget exceeded")
        name = "chunk_%09d.npz" % self.meta["chunks"]
        p = self.path/name
        write_npz(p, arrays)
        rec = dict(chunk=self.meta["chunks"], start=start, rows=rows, name=name,
                   bytes=p.stat().st_size, sha256=file_sha(p))
        self._record(rec)
        self._status()

    def checkpoint(self):
        self._status()
        return dict(path=str(self.path), meta=dict(self.meta))

    def finish(self):
        if self.meta["rows"] != self.meta["steps"]+1 or self.meta["state"] == "failed":
            raise RuntimeError("cannot complete unfinished/failed history")
        self.meta["state"] = "complete"
        self._status()

    def fail(self, reason):
        self.meta["state"] = "failed"
        self.meta["failure"] = str(reason)[:1024]
        self._status()
