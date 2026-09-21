"""Bounded, synchronous history chunks with checked native-prefix forks.

Output staging is bounded; FEM state and checkpoint state remain O(N + NE).
Chunk files are immutable. A complete status is only published after validation.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
import numpy as np
from .fem_explicit import COROTATIONAL_JACOBIAN_MIN

DEFAULT_OUTPUT_BUDGET = 512*1024**2


class FrameSchedule:
    """O(1) representation, including the requested final position state."""
    def __init__(self, steps, interval):
        if type(steps) is not int or steps < 0 or type(interval) is not int or interval < 0:
            raise ValueError("nonnegative integer frame schedule required")
        self.steps, self.interval = steps, interval

    def __len__(self):
        if not self.interval: return 0
        return self.steps//self.interval+1+int(self.steps % self.interval != 0)

    def __contains__(self, n):
        return bool(self.interval and 0 <= n <= self.steps and
                    (n % self.interval == 0 or n == self.steps))

    def __iter__(self):
        if self.interval:
            yield from range(0,self.steps+1,self.interval)
            if self.steps % self.interval: yield self.steps

    def __getitem__(self, i):
        if not isinstance(i,int): raise TypeError("integer frame index required")
        if i < 0: i += len(self)
        if not 0 <= i < len(self): raise IndexError(i)
        return min(i*self.interval,self.steps)


def output_plan(nodes, steps, interval, precision, surface, stream, chunk_rows, budget):
    if type(nodes) is not int or nodes < 1 or type(steps) is not int or not 1 <= steps < 2**31-1:
        raise ValueError("positive node count and int32-range positive steps required")
    if type(interval) is not int or interval < 0 or precision not in ("float32","float64"):
        raise ValueError("nonnegative integer frame interval and known precision required")
    if type(surface) is not bool or type(stream) is not bool:
        raise ValueError("boolean surface/stream options required")
    if type(budget) is not int or budget <= 0:
        raise ValueError("positive integer output_memory_budget_bytes required")
    if type(chunk_rows) is not int or chunk_rows < 1:
        raise ValueError("positive integer chunk_rows required")
    frames=len(FrameSchedule(steps,interval))
    vector_bytes=24+24+(24 if precision=="float64" else 12)+(24 if surface else 0)
    per_frame=nodes*vector_bytes
    def estimate(rows):
        nf=min(frames, rows, (rows+interval-1)//interval+1) if stream and interval else frames
        device=rows*49*8+nf*per_frame
        # Device, host readback, serialization/reader temporary plus reductions.
        total=4*device+rows*4096+65536
        return dict(rows=rows, frame_capacity=nf, device_output_bytes=device,
                    output_staging_envelope_bytes=total)
    rows=min(chunk_rows,steps+1) if stream else steps+1
    if stream:
        lo,hi=1,rows
        if estimate(1)["output_staging_envelope_bytes"] > budget:
            raise MemoryError("one output row/frame exceeds output budget; reduce requested frames or raise budget")
        while lo < hi:
            mid=(lo+hi+1)//2
            if estimate(mid)["output_staging_envelope_bytes"] <= budget: lo=mid
            else: hi=mid-1
        rows=lo
    result=estimate(rows)
    if result["output_staging_envelope_bytes"] > budget:
        raise MemoryError("resident output exceeds output budget; use stream_path or reduce frames")
    result.update(total_frames=frames, output_memory_budget_bytes=budget,
                  requested_disk_payload_bytes=(steps+1)*49*8+frames*per_frame,
                  excludes="FEM/contact state, runtime allocator, native checkpoint state")
    return result


def file_sha(path, limit=None):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        remaining=limit
        while remaining is None or remaining:
            b=f.read(1<<20 if remaining is None else min(1<<20,remaining))
            if not b:
                if remaining: raise ValueError("truncated file prefix")
                break
            h.update(b)
            if remaining is not None: remaining-=len(b)
    return h.hexdigest()


def _json(path,value):
    raw=json.dumps(value,sort_keys=True,allow_nan=False,indent=2).encode()
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+".",suffix=".partial")
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def _canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def _load_status(path):
    meta=json.loads((Path(path)/"status.json").read_text(encoding="utf-8"))
    digest=meta.pop("manifest_sha256",None)
    if digest!=hashlib.sha256(_canonical(meta)).hexdigest():
        raise ValueError("stream manifest checksum mismatch")
    if meta["format"]!="simtalks-resident-chunks-v1":
        raise ValueError("unknown stream format")
    index=Path(path)/"index.jsonl"
    if index.stat().st_size!=meta["index_bytes"] or file_sha(index)!=meta["index_sha256"]:
        raise ValueError("stream index checksum mismatch")
    return meta


def _record_name(i):
    return "chunk_%09d.npz"%i


def _records(path, limit=None):
    with Path(path).open("rb") as f:
        while limit is None or f.tell()<limit:
            line=f.readline(4097)
            if not line: break
            if len(line)>4096 or not line.endswith(b"\n") or (limit is not None and f.tell()>limit):
                raise ValueError("invalid stream index record")
            yield json.loads(line)
        if limit is not None and f.tell()!=limit: raise ValueError("truncated index")


def _payload(path,record,meta,scalars_only=False):
    if record["name"] != _record_name(record["chunk"]):
        raise ValueError("invalid chunk filename")
    if path.stat().st_size != record["bytes"] or file_sha(path) != record["sha256"]:
        raise ValueError("stream chunk checksum mismatch")
    rows,n,nf=record["rows"],meta["nodes"],record["frames"]
    if (type(rows) is not int or not 1 <= rows <= meta["capacity"] or
            type(nf) is not int or not 0 <= nf <= rows):
        raise ValueError("invalid chunk size")
    expected={"history","balance","frame_steps","frame_x","frame_u","frame_v"}
    if meta["surface"]:expected.add("frame_contact_force")
    # Validate declared shapes and uncompressed sizes before NumPy allocates.
    with zipfile.ZipFile(path) as archive:
        if set(archive.namelist())!={k+".npy" for k in expected}:
            raise ValueError("stream chunk members mismatch")
        for key in expected:
            with archive.open(key+".npy") as f:
                version=np.lib.format.read_magic(f)
                if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
                elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
                else:raise ValueError("unsupported numeric array format")
                want_shape=(rows,36) if key=="history" else (rows,13) if key=="balance" else (nf,) if key=="frame_steps" else (nf*n,3)
                want_type=np.dtype(np.int64 if key=="frame_steps" else
                    np.float32 if key=="frame_v" and meta["precision"]=="float32" else np.float64)
                if shape!=want_shape or dtype!=want_type or fortran:
                    raise ValueError("invalid numeric chunk header")
                if archive.getinfo(key+".npy").file_size!=f.tell()+int(np.prod(shape))*dtype.itemsize:
                    raise ValueError("invalid numeric member size")
    with np.load(path,allow_pickle=False) as z:
        selected={"history","balance","frame_steps"} if scalars_only else expected
        d={k:z[k] for k in selected}
    rows,n=record["rows"],meta["nodes"]
    if rows < 1 or rows>meta["capacity"] or d["history"].shape!=(rows,36) or d["balance"].shape!=(rows,13):
        raise ValueError("invalid chunk rows")
    fs=d["frame_steps"]
    if fs.dtype!=np.int64 or fs.ndim!=1 or len(fs)!=record["frames"]:
        raise ValueError("invalid frame indices")
    want=np.array([i for i in range(record["start"],record["start"]+rows)
                   if i in FrameSchedule(meta["steps"],meta["frame_interval"])],dtype=np.int64)
    if not np.array_equal(fs,want):raise ValueError("frame schedule mismatch")
    for k,a in d.items():
        if k!="frame_steps":
            dtype=np.float32 if k=="frame_v" and meta["precision"]=="float32" else np.float64
            if a.dtype!=dtype or not np.isfinite(a).all():raise ValueError("nonfinite or wrong dtype in chunk")
            if k.startswith("frame_") and a.shape!=(len(fs)*n,3):raise ValueError("frame shape mismatch")
    h=d["history"]
    if np.any(h[:,35]!=0) or np.any(h[:,22]<COROTATIONAL_JACOBIAN_MIN):
        raise FloatingPointError("invalid stream observations")
    return d


class StreamSummary:
    """Constant-memory diagnostics; individual event brackets are read lazily."""
    def __init__(self,meta):
        self.meta=meta
        self.count=0
        self.jc=np.zeros(3);self.ji=np.zeros(3);self.tc=np.zeros(3)
        self.tg=np.zeros(3);self.ti=np.zeros(3)
        self.values=dict(max_external_momentum_residual_ns=0.,max_arithmetic_momentum_residual_ns=0.,
                         max_arithmetic_angular_residual_nms=0.,max_energy_error_j=0.,
                         peak_contact_force_n=0.,max_penetration_m=0.,minimum_jacobian=1e300,
                         max_stretch_norm=0.,contact_interval_count=0,terminal_active=False)

    def add(self,h,b):
        for hn,bn in zip(h,b):
            t=self.count*self.meta["dt"]
            e=float(bn[6]+hn[19]+hn[20]-hn[21])
            if self.count==0:
                self.p0=bn[:3].copy();self.l0=bn[3:6].copy();self.e0=e
                prev_active=False
            else:
                hp,bp=self.prev_h,self.prev_b
                avg=lambda a,c: .5*(a+c) if self.meta["time_scheme"]=="central_difference" else a
                hdt=self.meta["dt"]
                self.jc+=hdt*avg(hp[9:12],hn[9:12]);self.ji+=hdt*avg(bp[7:10],bn[7:10])
                self.tc+=hdt*avg(hp[12:15],hn[12:15])
                self.tg+=hdt*avg(hp[15:18]-hp[12:15],hn[15:18]-hn[12:15])
                self.ti+=hdt*avg(bp[10:13],bn[10:13])
                prev_active=bool(hp[25]>0)
            jg=t*self.meta["mass"]*np.array(self.meta["gravity"])
            ext=bn[:3]-self.p0-self.jc-jg
            ar=ext-self.ji
            ang=bn[3:6]-self.l0-self.tc-self.tg-self.ti
            active=bool(hn[25]>0)
            vals=dict(max_external_momentum_residual_ns=float(np.linalg.norm(ext)),
                      max_arithmetic_momentum_residual_ns=float(np.linalg.norm(ar)),
                      max_arithmetic_angular_residual_nms=float(np.linalg.norm(ang)),
                      max_energy_error_j=abs(e-self.e0),peak_contact_force_n=float(np.linalg.norm(hn[9:12])),
                      max_penetration_m=float(hn[24]),max_stretch_norm=float(hn[23]))
            for k,v in vals.items():self.values[k]=max(self.values[k],v)
            self.values["minimum_jacobian"]=min(self.values["minimum_jacobian"],float(hn[22]))
            self.values["contact_interval_count"]+=int(active and not prev_active)
            self.values.update(terminal_active=active,terminal_time_s=t,terminal_energy_j=e,
                 initial_energy_j=self.e0,terminal_momentum_kg_m_s=bn[:3].tolist(),
                 contact_impulse_ns=self.jc.tolist(),internal_impulse_ns=self.ji.tolist())
            self.prev_h=hn.copy();self.prev_b=bn.copy();self.count+=1


class HistoryStream:
    def __init__(self,path,meta):
        self.path=Path(path).resolve()
        self.path.mkdir(parents=False,exist_ok=False)
        self.meta=dict(meta,format="simtalks-resident-chunks-v1")
        self.rows=0;self.frames=0;self.chunks=0;self.failed=False;self.complete=False
        self.summary=StreamSummary(self.meta)
        self.index_bytes=0;self._index_hash=hashlib.sha256()
        (self.path/"index.jsonl").touch(exist_ok=False)
        self._status("incomplete")

    def _status(self,state):
        value=dict(self.meta,state=state,rows=self.rows,frames=self.frames,chunks=self.chunks,
                   summary=self.summary.values,index_bytes=self.index_bytes,
                   index_sha256=self._index_hash.hexdigest())
        value["manifest_sha256"]=hashlib.sha256(_canonical(value)).hexdigest()
        _json(self.path/"status.json",value)

    def fail(self,error):
        self.failed=True
        try:self._status("failed")
        except OSError:pass

    def append(self,start,data):
        if self.failed or self.complete:raise RuntimeError("closed stream")
        if start!=self.rows:raise ValueError("noncontiguous stream rows")
        name=_record_name(self.chunks);path=self.path/name
        fd,tmp=tempfile.mkstemp(dir=self.path,prefix=name+".",suffix=".partial")
        try:
            with os.fdopen(fd,"wb") as f:
                np.savez(f,**data);f.flush();os.fsync(f.fileno())
            rec=dict(chunk=self.chunks,name=name,start=start,rows=len(data["history"]),
                frames=len(data["frame_steps"]),bytes=Path(tmp).stat().st_size,sha256=file_sha(tmp))
            # Validate the exact serialized bytes before publishing this chunk.
            _payload(Path(tmp),rec,self.meta)
            os.link(tmp,path)
            line=(json.dumps(rec,sort_keys=True)+"\n").encode()
            with (self.path/"index.jsonl").open("ab") as f:
                f.write(line);f.flush();os.fsync(f.fileno())
            self.index_bytes+=len(line);self._index_hash.update(line)
            self.summary.add(data["history"],data["balance"])
            self.rows+=rec["rows"];self.frames+=rec["frames"];self.chunks+=1
            self._status("incomplete")
        except Exception as exc:
            self.fail(exc);raise
        finally:Path(tmp).unlink(missing_ok=True)

    def finish(self):
        if self.failed or self.complete:raise RuntimeError("closed stream")
        if self.rows!=self.meta["steps"]+1 or self.frames!=len(FrameSchedule(self.meta["steps"],self.meta["frame_interval"])):
            raise RuntimeError("incomplete row/frame coverage")
        self._status("complete");self.complete=True

    def checkpoint(self):
        if self.failed:raise RuntimeError("failed stream")
        p=self.path/"index.jsonl"
        return dict(path=str(self.path),index_bytes=p.stat().st_size,index_sha256=file_sha(p),
                    rows=self.rows,frames=self.frames,chunks=self.chunks,meta=self.meta)

    @classmethod
    def fork(cls,prefix,path):
        source=Path(prefix["path"])
        if file_sha(source/"index.jsonl",prefix["index_bytes"])!=prefix["index_sha256"]:
            raise ValueError("checkpoint stream prefix checksum mismatch")
        result=cls(path,prefix["meta"])
        try:
            for rec in _records(source/"index.jsonl",prefix["index_bytes"]):
                if rec["chunk"]!=result.chunks or rec["start"]!=result.rows:
                    raise ValueError("invalid prefix order")
                d=_payload(source/rec["name"],rec,result.meta)
                result.append(rec["start"],d)
            if (result.rows,result.frames,result.chunks)!=(prefix["rows"],prefix["frames"],prefix["chunks"]):
                raise ValueError("checkpoint prefix coverage mismatch")
        except Exception as exc:result.fail(exc);raise
        return result


def iter_chunks(path,*,allow_partial=False,scalars_only=False):
    """Yield checked raw arrays, one bounded chunk at a time. Never concatenate."""
    path=Path(path)
    meta=_load_status(path)
    if meta["state"]!="complete" and not allow_partial:raise RuntimeError("stream is not complete")
    rows=frames=count=0
    for rec in _records(path/"index.jsonl"):
        if rec["chunk"]!=count or rec["start"]!=rows:raise ValueError("stream index order mismatch")
        d=_payload(path/rec["name"],rec,meta,scalars_only=scalars_only)
        rows+=rec["rows"];frames+=rec["frames"];count+=1
        yield rec["start"],d
    if (rows,frames,count)!=(meta["rows"],meta["frames"],meta["chunks"]):
        raise ValueError("stream manifest coverage mismatch")
    if meta["state"]=="complete" and (rows!=meta["steps"]+1 or frames!=len(FrameSchedule(meta["steps"],meta["frame_interval"]))):
        raise ValueError("incomplete stream marked complete")


def iter_events(path):
    """Yield sampled contact start/end brackets with O(1) retained event state."""
    meta=_load_status(path)
    begin=None;last_t=None;last_active=False
    for start,d in iter_chunks(path,scalars_only=True):
        for j,h in enumerate(d["history"]):
            t=(start+j)*meta["dt"];active=bool(h[25]>0)
            if active and not last_active:
                begin=dict(start_bracket_s=[t if last_t is None else last_t,t],
                           initial_contact=last_t is None)
            elif not active and last_active:
                yield dict(begin,end_bracket_s=[last_t,t],terminal_active=False)
                begin=None
            last_t,last_active=t,active
    if begin is not None:yield dict(begin,end_bracket_s=None,terminal_active=True)


def model_memory_plan(nodes,elements,faces=0,*,model_budget_bytes=4*1024**3):
    """Conservative admission estimate, callable BEFORE FemSolid construction.

    This is not an operating-system memory cap. It includes Tet4 preprocessing,
    resident/contact arrays and allocator allowance, but excludes output staging.
    Budget both returned envelopes and output_plan before constructing a model.
    """
    if any(type(v) is not int or v<0 for v in (nodes,elements,faces)) or not nodes or not elements:
        raise ValueError("positive node/element counts and nonnegative face count required")
    if type(model_budget_bytes) is not int or model_budget_bytes<=0:
        raise ValueError("positive model_budget_bytes required")
    device=512*nodes+512*elements+128*faces+256*1024**2
    host=2048*nodes+2048*elements+512*faces+256*1024**2
    result=dict(device_model_envelope_bytes=device,host_model_envelope_bytes=host,
                combined_model_envelope_bytes=device+host,model_budget_bytes=model_budget_bytes,
                scope="conservative current Tet4 preprocessing and resident state; excludes output")
    if device+host>model_budget_bytes:raise MemoryError("model admission estimate exceeds model budget")
    return result


def allocated_device_bytes(*objects):
    """Count distinct actual Warp array storage without copying it to the host."""
    import warp as wp
    storage={}
    for obj in objects:
        for value in vars(obj).values():
            if isinstance(value,wp.array) and value.ptr:
                storage[value.ptr]=max(storage.get(value.ptr,0),value.capacity)
    return sum(storage.values())
