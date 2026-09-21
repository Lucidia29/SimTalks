"""S32 restricted Q2 integration: accepted-time restart, bounded streams, guards."""
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from simtalks.solid import CartesianHex27PlaneDrop, hex27_memory_plan, iter_hex27_history
from simtalks.solid.hex27_history import read_status, canonical

@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param

def make(path, device="cpu", *, chunk=4, stride=3, steps=13, **kw):
    counts=(2,2,2)
    lengths=np.array([.02,.01,.01])
    nodes=np.indices((5,5,5)).reshape(3,-1).T*lengths/4
    v=np.array([.011,-.2,.013])+np.cross([0,0,10.],nodes-lengths/2)
    u=np.zeros_like(nodes)
    u[:,0]=2e-4*nodes[:,0]
    points=np.array([[.0027,.00071,.00193],[.00926,.00317,.00527],[.01646,.00683,.00811]])
    args=dict(dt=2e-6, steps=steps, stream_path=path, initial_velocity=v,
              initial_displacement=u, probe_points=points, probe_stride=stride,
              chunk_rows=chunk, device=device)
    args.update(kw)
    return CartesianHex27PlaneDrop(counts,**args)

def joined(path):
    chunks=list(iter_hex27_history(path))
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}

def same(a,b):
    x,y=a.snapshot(),b.snapshot()
    for k in ("u","v_half","velocity","stress_pa"):
        np.testing.assert_array_equal(x[k],y[k])
        assert x[k].tobytes()==y[k].tobytes()
    assert x["time_state"]==y["time_state"]
    assert x["diagnostics"]==y["diagnostics"]

@pytest.mark.parametrize("split",[0,1,3,4,7,13])
def test_restart_exact_multiple_boundaries(device,tmp_path,split):
    a=make(tmp_path/"a",device)
    if split:a.advance(split)
    a.save_checkpoint(tmp_path/"cp.npz")
    b=CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"cp.npz",stream_path=tmp_path/"b",device=device)
    same(a,b)
    a.run();b.run();same(a,b)
    ah,bh=joined(tmp_path/"a"),joined(tmp_path/"b")
    for k in ah:np.testing.assert_array_equal(ah[k],bh[k])
    assert ah["steps"].tolist()==list(range(14))
    assert ah["probe_steps"].tolist()==[0,3,6,9,12]
    b.save_checkpoint(tmp_path/"done.npz")
    c=CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"done.npz",stream_path=tmp_path/"c",device=device)
    same(b,c);c.finish()
    for k in bh:np.testing.assert_array_equal(bh[k],joined(tmp_path/"c")[k])

@pytest.mark.parametrize("chunk,stride",[(1,1),(1,7),(3,2),(5,3),(20,100)])
def test_chunk_stride_do_not_change_physics(device,tmp_path,chunk,stride):
    a=make(tmp_path/"a",device,chunk=chunk,stride=stride)
    b=make(tmp_path/"b",device,chunk=7,stride=1)
    a.run();b.run();same(a,b)
    ah,bh=joined(tmp_path/"a"),joined(tmp_path/"b")
    np.testing.assert_array_equal(ah["scalars"],bh["scalars"])
    np.testing.assert_array_equal(ah["stress_pa"],bh["stress_pa"][::stride])
    assert max(len(x["steps"]) for x in iter_hex27_history(tmp_path/"a"))<=chunk
    assert len(a._observer.graphs)<=1

def test_memory_preflight_duration_independent_and_no_allocate(monkeypatch,tmp_path):
    a=hex27_memory_plan((48,48,48),steps=48000,stride=8)
    b=hex27_memory_plan((48,48,48),steps=480000,stride=8)
    for k in ["capacity","model_owned_device_upper_bytes","model_combined_envelope_bytes",
              "output_owned_device_bytes","output_staging_envelope_bytes"]:
        assert a[k]==b[k]
    import simtalks.solid.hex27_explicit as mod
    monkeypatch.setattr(mod,"Hex27Plane",lambda *a,**k:pytest.fail("allocation before budget guard"))
    with pytest.raises(MemoryError):CartesianHex27PlaneDrop((1000,1000,1000),dt=1e-6,steps=10,stream_path=tmp_path/"x")
    with pytest.raises(MemoryError):make(tmp_path/"y",output_budget_bytes=1)
    with pytest.raises(MemoryError):make(tmp_path/"z",disk_budget_bytes=1)
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize("counts",[(2.5,2,2),(True,2,2),(0,2,2),(2,2)])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):hex27_memory_plan(counts,steps=10)

def rewrite_cp(src,dest,mutate):
    with np.load(src,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    m=json.loads(d["metadata"].tobytes());mutate(m,d)
    raw=canonical(m)
    d["metadata"]=np.frombuffer(raw,dtype=np.uint8)
    d["metadata_sha"]=np.frombuffer(hashlib.sha256(raw).digest(),dtype=np.uint8)
    np.savez(dest,**d)

@pytest.mark.parametrize("field",["clock","source","runtime","u","prefix","fixed","shape"])
def test_checkpoint_corruption_rejected(tmp_path,field):
    r=make(tmp_path/"r");r.advance(5);r.save_checkpoint(tmp_path/"cp.npz")
    def mutate(m,d):
        if field=="clock":m["clock"]["velocity_time_s"]+=1e-6
        elif field=="source":m["source"]={}
        elif field=="runtime":m["runtime"]["device_name"]="other device"
        elif field=="u":d["u"][0,0]+=.001
        elif field=="prefix":m["prefix"]["meta"]["rows"]-=1
        elif field=="fixed":d["fixed"][0]=3
        else:d["u"]=d["u"][:-1]
    rewrite_cp(tmp_path/"cp.npz",tmp_path/"bad.npz",mutate)
    with pytest.raises((ValueError,KeyError)):
        CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"bad.npz",stream_path=tmp_path/"bad")
    assert not (tmp_path/"bad").exists()

def test_prefix_fork_after_source_continues_and_second_restart(tmp_path,device):
    a=make(tmp_path/"a",device);a.advance(5);a.save_checkpoint(tmp_path/"cp.npz")
    a.run()
    b=CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"cp.npz",stream_path=tmp_path/"b")
    b.advance(2);b.save_checkpoint(tmp_path/"cp2.npz")
    c=CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"cp2.npz",stream_path=tmp_path/"c")
    b.run();c.run();same(a,b);same(b,c)
    for k,v in joined(tmp_path/"a").items():
        np.testing.assert_array_equal(v,joined(tmp_path/"c")[k])

@pytest.mark.parametrize("target",["status","index","chunk","missing"])
def test_history_integrity(tmp_path,target):
    r=make(tmp_path/"r");r.run()
    if target=="status":
        p=tmp_path/"r/status.json";m=json.loads(p.read_text());m["dt"]*=2;p.write_text(json.dumps(m))
    elif target=="index":
        p=tmp_path/"r/index.jsonl";p.write_bytes(p.read_bytes()+b"\n")
    else:
        p=next((tmp_path/"r").glob("chunk_*.npz"))
        if target=="missing":p.unlink()
        else:
            raw=bytearray(p.read_bytes());raw[len(raw)//2]^=1;p.write_bytes(raw)
    with pytest.raises((ValueError,FileNotFoundError)):
        list(iter_hex27_history(tmp_path/"r"))

def test_pending_complete_and_exclusive_guards(tmp_path):
    r=make(tmp_path/"r")
    with pytest.raises(ValueError):r.finish()
    with pytest.raises(ValueError):r.advance(14)
    assert r.step_index==0
    r.save_checkpoint(tmp_path/"cp.npz")
    with pytest.raises(FileExistsError):r.save_checkpoint(tmp_path/"cp.npz")
    with pytest.raises(FileExistsError):make(tmp_path/"r")
    with pytest.raises(ValueError):list(iter_hex27_history(tmp_path/"r"))
    assert len(list(iter_hex27_history(tmp_path/"r",allow_partial=True)))==1
    r.run()
    with pytest.raises(ValueError):r.advance(1)

def test_failed_trial_cannot_publish_checkpoint_or_complete(tmp_path,device):
    r=make(tmp_path/"r",device)
    before=r.snapshot()
    # Inject a trial that violates the supported stretch domain.
    r._s.v.assign(np.array(r._s.nodes)*1e8)
    with pytest.raises(RuntimeError):r.advance(1)
    np.testing.assert_array_equal(r._s.u.numpy(),before["u"])
    assert r.step_index==0
    with pytest.raises(RuntimeError):r.save_checkpoint(tmp_path/"bad.npz")
    with pytest.raises(RuntimeError):r.finish()
    assert not (tmp_path/"bad.npz").exists()
    assert read_status(tmp_path/"r")["state"]=="failed"

def test_write_failure_is_terminal(tmp_path,monkeypatch):
    r=make(tmp_path/"r",chunk=1)
    monkeypatch.setattr(r._history,"append",lambda *a:(_ for _ in ()).throw(OSError("injected full disk")))
    with pytest.raises(OSError):r.advance(1)
    assert r.step_index==0
    with pytest.raises(RuntimeError):r.save_checkpoint(tmp_path/"cp.npz")
    assert read_status(tmp_path/"r")["state"]=="failed"

def test_positive_mass_physical_startup_and_fixed_mask(tmp_path,device):
    fixed=np.zeros(125,dtype=np.int32);fixed[0]=1
    v=np.tile([.01,-.2,.03],(125,1));v[0]=0
    r=make(tmp_path/"r",device,fixed_mask=fixed,initial_displacement=np.zeros((125,3)),initial_velocity=v)
    np.testing.assert_allclose(r.snapshot()["velocity"],v,rtol=0,atol=1e-17)
    assert np.all(r._s.mass>0)
    r.run()
    np.testing.assert_array_equal(r.snapshot()["u"][0],0)
    np.testing.assert_array_equal(r.snapshot()["v_half"][0],0)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_large_global_probe_clock_uses_overflow_safe_chunk_offset(tmp_path,device):
    from simtalks.solid._hex27_observe import probe_row
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    r=make(tmp_path/"r",device)
    s,o=r._s,r._observer
    # Exercise a valid late global row directly, without 1.5 billion time steps.
    expected=r.snapshot()["stress_pa"]
    o.probes.zero_()
    step=1500000000
    s.accepted.assign(np.array([step],dtype=np.int32))
    o.base.assign(np.array([step-2],dtype=np.int32))
    wp.launch(probe_row,len(o.points),inputs=[s.u,s.c,o.ids,o.grads,s.lam,s.mu,
         s.accepted,s.failed,step,o.base,o.probes],device=s.device)
    assert int(s.failed.numpy()[0])==2147483647
    np.testing.assert_array_equal(o.probes.numpy()[0],expected)

def test_numeric_reader_budget_precedes_payload_allocation(tmp_path,monkeypatch):
    from simtalks.solid.hex27_history import checked_npz
    path=tmp_path/"array.npz"
    np.savez_compressed(path,a=np.zeros(1000,dtype=np.float64))
    monkeypatch.setattr(np,"load",lambda *a,**k:pytest.fail("payload allocation before budget"))
    with pytest.raises(MemoryError):
        checked_npz(path,{"a":((1000,),"float64")},max_payload_bytes=1024)

def test_scalar_reader_never_materializes_stress(tmp_path,monkeypatch):
    r=make(tmp_path/"r");r.run()
    original=np.lib.npyio.NpzFile.__getitem__
    def guarded(self,key):
        if key=="stress_pa":pytest.fail("stress decoded by scalars_only")
        return original(self,key)
    monkeypatch.setattr(np.lib.npyio.NpzFile,"__getitem__",guarded)
    chunks=list(iter_hex27_history(tmp_path/"r",scalars_only=True))
    assert sum(len(d["steps"]) for d in chunks)==14
    assert all("stress_pa" not in d for d in chunks)

def test_history_reader_caller_budget(tmp_path,monkeypatch):
    r=make(tmp_path/"r");r.run()
    monkeypatch.setattr(np,"load",lambda *a,**k:pytest.fail("payload decoded before reader budget"))
    with pytest.raises(MemoryError):
        list(iter_hex27_history(tmp_path/"r",memory_budget_bytes=1024))

def test_checkpoint_cannot_raise_callers_model_budget(tmp_path,monkeypatch):
    import simtalks.solid.hex27_explicit as module
    r=make(tmp_path/"r");r.save_checkpoint(tmp_path/"cp.npz")
    def mutate(m,d):
        m["config"]["counts"]=[400,400,400]
        m["config"]["model_budget_bytes"]=2**60
    rewrite_cp(tmp_path/"cp.npz",tmp_path/"huge.npz",mutate)
    monkeypatch.setattr(module,"Hex27Plane",lambda *a,**k:pytest.fail("GPU allocated from untrusted budget"))
    with pytest.raises(MemoryError):
        CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"huge.npz",stream_path=tmp_path/"bad")
    assert not (tmp_path/"bad").exists()

def test_checkpoint_caller_can_tighten_output_budget(tmp_path):
    r=make(tmp_path/"r");r.save_checkpoint(tmp_path/"cp.npz")
    with pytest.raises(MemoryError):
        CartesianHex27PlaneDrop.load_checkpoint(tmp_path/"cp.npz",stream_path=tmp_path/"bad",output_budget_bytes=1)
    assert not (tmp_path/"bad").exists()
