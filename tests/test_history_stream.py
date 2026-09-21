"""S15: bounded output, corruption guards, and native-prefix restart."""
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop
from simtalks.solid.resident_surface_drop import ResidentSurfacePlaneDrop
from simtalks.solid.history_stream import FrameSchedule,output_plan,iter_chunks,iter_events

def make(device="cpu",surface=False,scheme="central_difference",precision="float64",
         path=None,chunk=3,interval=4,steps=11,budget=8*1024**2):
    s=FemSolid(np.vstack([np.zeros(3),np.eye(3)]),[[0,1,2,3]],E=1e3,nu=.25,
               rho=1000.,device=device,kinematics="corotational",mass_precision="float64")
    s.set_displacement(np.tile([0,-.001,0],(4,1)))
    s.set_velocity(np.tile([.013,-.2,.021],(4,1)))
    kw=dict(dt=1e-4,steps=steps,frame_interval=interval,point=(0,0,0),normal=(.1,1,.2),
            gravity=(0,-9.81,0),time_scheme=scheme,velocity_precision=precision,
            stream_path=path,chunk_rows=chunk,output_memory_budget_bytes=budget)
    if surface:return ResidentSurfacePlaneDrop(s,faces=[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],kappa=1e4,**kw)
    return ResidentCorotationalPlaneDrop(s,stiffness=1e4,**kw)

def read_small(path):
    chunks=list(iter_chunks(path))
    return {k:np.concatenate([d[k] for _,d in chunks]) for k in chunks[0][1]}

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("surface",[False,True])
@pytest.mark.parametrize("scheme",["central_difference","legacy_kick_drift"])
@pytest.mark.parametrize("precision",["float32","float64"])
@pytest.mark.parametrize("chunk",[1,3,7])
def test_stream_exact_observations_state_and_events(device,surface,scheme,precision,chunk,tmp_path):
    if device.startswith("cuda") and not wp.is_cuda_available():pytest.skip("no CUDA")
    a=make(device,surface,scheme,precision);b=make(device,surface,scheme,precision,tmp_path/"stream",chunk)
    a.run();b.run();d=read_small(tmp_path/"stream")
    np.testing.assert_array_equal(a.history.numpy(),d["history"])
    np.testing.assert_array_equal(a.balance.numpy(),d["balance"])
    for name in ["x","u","v"]:
        np.testing.assert_array_equal(getattr(a.solid,name).numpy(),getattr(b.solid,name).numpy())
    for name in ["frame_x","frame_u","frame_v"]+(["frame_contact_force"] if surface else []):
        np.testing.assert_array_equal(getattr(a,name).numpy(),d[name])
    np.testing.assert_array_equal(a.frame_steps,d["frame_steps"])
    assert list(iter_events(tmp_path/"stream"))==a.extract()["balance"]["events"]["intervals"]
    result=b.extract();assert "history" not in result and "summary" in result
    ref=a.extract()["balance"]
    assert result["summary"]["max_energy_error_j"]==pytest.approx(np.max(abs(ref["energy_error_j"])),abs=1e-15)
    assert result["summary"]["max_arithmetic_momentum_residual_ns"]<1e-5
    assert b.history.shape[0]<=chunk
    assert isinstance(b.frame_steps,FrameSchedule) and not b._frame_map

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("surface",[False,True])
@pytest.mark.parametrize("split",[0,1,3,10,11,12])
def test_native_stream_prefix_fork_exact(device,surface,split,tmp_path):
    a=make(device,surface,path=tmp_path/"original")
    for i in range(min(split,11)):a.advance(i)
    if split==12:a.finish()
    cp=tmp_path/"restart.npz";a.save_checkpoint(cp)
    if split<12:
        for i in range(a._next_step,a.steps):a.advance(i)
        a.finish()
    # Source may have advanced after checkpoint; only immutable prefix is reused.
    b=type(a).load_checkpoint(cp,device=device,stream_path=tmp_path/"fork")
    if not b._finished:b.resume()
    x,y=read_small(tmp_path/"original"),read_small(tmp_path/"fork")
    for name in x:np.testing.assert_array_equal(x[name],y[name])
    for name in ["x","u","v"]:np.testing.assert_array_equal(getattr(a.solid,name).numpy(),getattr(b.solid,name).numpy())

@pytest.mark.parametrize("interval",[0,1,4,100])
def test_schedule_and_budget_independent_of_duration(interval):
    assert list(FrameSchedule(11,interval))==([] if interval==0 else sorted(set([*range(0,12,interval),11])))
    a=output_plan(40000,100,interval,"float64",True,True,8,128*1024**2)
    b=output_plan(40000,1000000,interval,"float64",True,True,8,128*1024**2)
    assert a["device_output_bytes"]==b["device_output_bytes"]
    with pytest.raises(MemoryError):
        output_plan(40000,1000000,1,"float64",True,False,8,128*1024**2)
    with pytest.raises(MemoryError):
        output_plan(40000,100,1,"float64",True,True,8,1000)

def test_failure_and_write_error_do_not_publish_complete(tmp_path,monkeypatch):
    a=make(path=tmp_path/"failure",chunk=2)
    u=a.solid.u.numpy();u[1,0]=-2;a.solid.u.assign(u)
    with pytest.raises(Exception):a.run()
    with pytest.raises(RuntimeError):list(iter_chunks(tmp_path/"failure"))
    assert json.loads((tmp_path/"failure/status.json").read_text())["state"]=="failed"
    b=make(path=tmp_path/"io",chunk=2)
    def fail(*args,**kw):raise OSError("injected storage failure")
    with monkeypatch.context() as m:
        m.setattr(np,"savez",fail)
        with pytest.raises(OSError):b.run()
    with pytest.raises(RuntimeError):b.advance(b._next_step)
    assert json.loads((tmp_path/"io/status.json").read_text())["state"]=="failed"
    assert not list((tmp_path/"io").glob("*.partial"))

@pytest.mark.parametrize("target",["chunk","index"])
def test_corruption_and_checkpoint_prefix_rejected(tmp_path,target):
    a=make(path=tmp_path/"source",chunk=2);a.advance(0);a.advance(1)
    a.save_checkpoint(tmp_path/"cp.npz")
    if target=="chunk":
        p=next((tmp_path/"source").glob("chunk_*.npz"))
        raw=bytearray(p.read_bytes());raw[len(raw)//2]^=1;p.write_bytes(raw)
    else:
        p=tmp_path/"source/index.jsonl";p.write_bytes(p.read_bytes().replace(b'"start": 0',b'"start": 9'))
    with pytest.raises(ValueError):
        type(a).load_checkpoint(tmp_path/"cp.npz",stream_path=tmp_path/"fork")

def test_chunk_boundary_only_readback_and_incomplete_reader(tmp_path,monkeypatch):
    r=make(path=tmp_path/"stream",chunk=7,interval=0)
    with pytest.raises(RuntimeError):list(iter_chunks(tmp_path/"stream"))
    def forbidden(*args,**kw):raise AssertionError("readback away from chunk boundary")
    with monkeypatch.context() as m:
        m.setattr(wp.array,"numpy",forbidden)
        for i in range(6):r.advance(i)
    r.advance(6)
    assert r._stream.rows==7 and r._buffer_rows==0
    with pytest.raises(FileNotFoundError):type(r).load_checkpoint(tmp_path/"missing.npz") # path not present is OSError

def test_exclusive_path_and_preallocation_guard(tmp_path):
    (tmp_path/"existing").mkdir()
    with pytest.raises(FileExistsError):make(path=tmp_path/"existing")
    with pytest.raises(MemoryError):make(path=tmp_path/"oversized",budget=1)
    assert not (tmp_path/"oversized").exists()

def test_scalar_reader_skips_dense_fields_and_model_admission(tmp_path,monkeypatch):
    from simtalks.solid.history_stream import model_memory_plan
    r=make(path=tmp_path/"stream",chunk=3,interval=1);r.run()
    original=np.lib.npyio.NpzFile.__getitem__
    def guarded(self,key):
        if key in ["frame_x","frame_u","frame_v","frame_contact_force"]:
            raise AssertionError("dense frame loaded by scalar reader")
        return original(self,key)
    with monkeypatch.context() as m:
        m.setattr(np.lib.npyio.NpzFile,"__getitem__",guarded)
        chunks=list(iter_chunks(tmp_path/"stream",scalars_only=True))
        assert sum(len(d["history"]) for _,d in chunks)==12
        list(iter_events(tmp_path/"stream"))
    with pytest.raises(MemoryError):model_memory_plan(10000000,60000000,model_budget_bytes=2*1024**3)
    assert model_memory_plan(35937,196608)["combined_model_envelope_bytes"]<4*1024**3

@pytest.mark.parametrize("interval",[0,1,100])
def test_restart_sparse_frames_and_missing_destination(interval,tmp_path):
    r=make(path=tmp_path/"original",chunk=7,interval=interval)
    for i in range(5):r.advance(i)
    r.save_checkpoint(tmp_path/"cp.npz")
    with pytest.raises(ValueError):type(r).load_checkpoint(tmp_path/"cp.npz")
    q=type(r).load_checkpoint(tmp_path/"cp.npz",stream_path=tmp_path/"fork")
    r.resume();q.resume()
    a,b=read_small(tmp_path/"original"),read_small(tmp_path/"fork")
    for name in a:np.testing.assert_array_equal(a[name],b[name])

@pytest.mark.parametrize("target",["status","index"])
def test_finished_manifest_and_index_integrity(tmp_path,target):
    r=make(path=tmp_path/"stream");r.run()
    if target=="status":
        p=tmp_path/"stream/status.json";d=json.loads(p.read_text())
        d["gravity"][1]=-9.82;p.write_text(json.dumps(d))
    else:
        p=tmp_path/"stream/index.jsonl";p.write_bytes(p.read_bytes()+b"\n")
    with pytest.raises(ValueError):list(iter_chunks(tmp_path/"stream"))

def test_budget_can_fit_exactly_one_required_frame():
    p=output_plan(1000,100,1,"float64",False,True,64,400000)
    assert p["rows"]==1 and p["frame_capacity"]==1

@pytest.mark.parametrize("kwargs",[dict(nodes=-1),dict(steps=0),dict(interval=-1),dict(precision="bad"),dict(stream=1)])
def test_public_preflight_rejects_invalid_counts(kwargs):
    args=dict(nodes=4,steps=11,interval=1,precision="float64",surface=False,stream=True,chunk_rows=4,budget=1000000)
    args.update(kwargs)
    with pytest.raises(ValueError):output_plan(**args)
