"""S11: physical startup, time layers and native restart on CPU/CUDA."""
from pathlib import Path
import json
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational import ResidentCorotationalStepper, ResidentCorotationalError
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop
from simtalks.solid.resident_surface_drop import ResidentSurfacePlaneDrop

@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param

def solid(device, fixed=None):
    return FemSolid(np.vstack([np.zeros(3), np.eye(3)]), [[0,1,2,3]],
                    E=1e3, nu=.25, rho=1000., device=device, fixed_nodes=fixed,
                    kinematics="corotational", mass_precision="float64")

def force(r, a):
    return wp.array(r.solid.m_node.numpy()[:,None]*np.asarray(a),
                    dtype=wp.vec3d, device=r.device)

def same(a, b):
    for name in ("x","u","v"):
        av,bv=getattr(a.solid,name).numpy(),getattr(b.solid,name).numpy()
        np.testing.assert_array_equal(av,bv)
        assert av.tobytes()==bv.tobytes()
    assert a.time_state() == b.time_state()

@pytest.mark.parametrize("dts", [[.001]*10, [.001,.003,.0002,.002,.00005]])
def test_constant_acceleration_and_labeled_velocity(device, dts):
    s=solid(device);s.set_velocity(np.tile([.2,-.1,.3],(4,1)))
    v0=s.v.numpy().astype(float);r=ResidentCorotationalStepper(s)
    a=np.array([10.,-2.,1.]);f=force(r,a);t=0.
    np.testing.assert_array_equal(r.synchronized_velocity(f),v0)
    assert r.time_state()["velocity_kind"]=="physical_initial"
    for h in dts:
        r.step(h,f);t+=h
        c=r.time_state()
        np.testing.assert_allclose(s.u.numpy(),v0*t+.5*a*t*t,rtol=0,atol=1e-14)
        np.testing.assert_allclose(s.v.numpy(),v0+a*(t-.5*h),rtol=0,atol=1e-14)
        np.testing.assert_allclose(r.synchronized_velocity(f),v0+a*t,rtol=0,atol=1e-14)
        assert c["position_time_s"]==t and c["velocity_time_s"]==t-.5*h

def test_first_acceleration_includes_internal_stress_and_masks(device):
    s=solid(device,fixed=[0]);u=np.zeros((4,3));u[1,0]=.001;s.set_displacement(u)
    s.set_driven_velocity([2],[0,.002,0])
    r=ResidentCorotationalStepper(s)
    # Axis-aligned positive stretch: corotational P=diag((lambda+2mu)e,lambda e,lambda e).
    eps=.001;lam=float(s.lam_elem.numpy()[0]);mu=float(s.mu_elem.numpy()[0])
    stress=np.diag([(lam+2*mu)*eps,lam*eps,lam*eps])
    grad=np.array([[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]],float)
    internal=(float(s.vol.numpy()[0])*(grad@stress.T)).astype(np.float32).astype(float)
    a=-internal*s.m_inv.numpy()[:,None]*s.free_mask.numpy()[:,None]
    v0=s.v.numpy().astype(float);h=1e-4
    r.step(h);r.check()
    np.testing.assert_allclose(s.u.numpy(),u+h*(v0+.5*h*a),atol=1e-16,rtol=0)
    np.testing.assert_array_equal(s.u.numpy()[0],u[0])
    np.testing.assert_allclose(s.u.numpy()[2],u[2]+h*v0[2],atol=1e-18)

def oscillator(device,h,T=2.):
    s=solid(device);s.set_lumped_mass(np.full(4,.5));u0=.03;v0=float(np.float32(.2));s.set_displacement(np.tile([u0,0,0],(4,1)))
    s.set_velocity(np.tile([v0,0,0],(4,1)));r=ResidentCorotationalStepper(s)
    us=[u0];vs=[v0]
    for _ in range(round(T/h)):
        f=force(r,[-4*s.u.numpy()[0,0],0,0]);r.step(h,f)
        us.append(s.u.numpy()[0,0]);vs.append(s.v.numpy()[0,0])
    r.check();return np.asarray(us),np.asarray(vs),v0

def test_sho_discrete_oracle_and_refinement(device):
    errors=[];energy=[]
    for h in [.02,.01,.005]:
        u,v,v0=oscillator(device,h);n=np.arange(len(u));t=n*h
        theta=2*np.arcsin(h)
        want=.03*np.cos(n*theta)+(h*v0/np.sin(theta))*np.sin(n*theta)
        wantv=-.06*np.sin((n[1:]-.5)*theta)+v0/np.sqrt(1-h*h)*np.cos((n[1:]-.5)*theta)
        np.testing.assert_allclose(u,want,atol=2e-13,rtol=0)
        np.testing.assert_allclose(v[1:],wantv,atol=2e-13,rtol=0)
        errors.append(np.max(abs(u-(.03*np.cos(2*t)+.5*v0*np.sin(2*t)))))
        sync=v.copy();sync[1:]-=2*h*u[1:]
        energy.append(np.ptp(sync**2+4*u**2))
        shadow=v[1:]**2+4*u[:-1]*u[1:]
        assert np.ptp(shadow)<1e-13
    for vals in [errors,energy]:
        assert all(3.8<a/b<4.2 for a,b in zip(vals,vals[1:]))

@pytest.mark.parametrize("precision", ["float32","float64"])
@pytest.mark.parametrize("scheme", ["central_difference","legacy_kick_drift"])
@pytest.mark.parametrize("split", [0,1,3])
def test_restart_exact_variable_step_repeated(device, tmp_path, precision, scheme, split):
    s=solid(device,fixed=[0]);u=np.zeros((4,3));u[1,0]=.0001;s.set_displacement(u)
    s.set_driven_velocity([2],[.002,0,0])
    s.set_lumped_mass(s.m_node.numpy()*np.array([1.,1.1,.9,1.]))
    a=ResidentCorotationalStepper(s,velocity_precision=precision,time_scheme=scheme)
    # A full precision value that must never pass through the FemSolid FP32 setter.
    if precision=="float64":
        v=s.v.numpy();v[3,0]=.123456789012345;s.v.assign(v)
    dts=[1e-4,2e-4,1e-5,3e-5,2e-5]
    for h in dts[:split]:a.step(h,force(a,[.1,-.2,.3]))
    p=tmp_path/"a.npz";a.save_checkpoint(p)
    b=ResidentCorotationalStepper.load_checkpoint(p,device=device);same(a,b)
    for h in dts[split:]:
        for r in [a,b]:r.step(h,force(r,[.1,-.2,.3]))
    same(a,b)
    p=tmp_path/"b.npz";b.save_checkpoint(p)
    c=ResidentCorotationalStepper.load_checkpoint(p,device=device);same(b,c)
    for r in [a,c]:r.step(7e-5,force(r,[.1,-.2,.3]))
    same(a,c)

def drop(device,surface,interval=2):
    s=solid(device);s.set_displacement(np.tile([0,-.001,0],(4,1)))
    s.set_velocity(np.tile([.013,-.2,.021],(4,1)))
    kw=dict(dt=1e-4,steps=8,frame_interval=interval,point=(0,0,0),normal=(.1,1,.2),
            gravity=(0,-9.81,0))
    if surface:
        return ResidentSurfacePlaneDrop(s,faces=[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],kappa=1e4,**kw)
    return ResidentCorotationalPlaneDrop(s,node_indices=[3,2,1,0],stiffness=[1e4,2e4,3e4,4e4],**kw)

@pytest.mark.parametrize("surface",[False,True])
@pytest.mark.parametrize("split",[0,1,4,8,9])
def test_drop_restart_history_frames_and_contact(device,tmp_path,surface,split):
    a=drop(device,surface)
    for i in range(min(split,8)):a.advance(i)
    if split==9:a.finish()
    a.save_checkpoint(tmp_path/"run.npz")
    b=type(a).load_checkpoint(tmp_path/"run.npz",device=device)
    if split<9:
        for r in [a,b]:
            for i in range(r._next_step,r.steps):r.advance(i)
            r.finish()
    same(a.stepper,b.stepper)
    x,y=a.extract(),b.extract()
    for group in ["history","frames"]:
        for k in x[group]:np.testing.assert_array_equal(x[group][k],y[group][k])
    assert np.max(x["history"]["max_penetration_m"])>0
    np.testing.assert_array_equal(x["frames"]["velocity_time_s"],x["history"]["velocity_time_s"][a.frame_steps])

@pytest.mark.parametrize("surface",[False,True])
def test_output_interval_cannot_change_dynamics(device,surface):
    a,b=drop(device,surface,1),drop(device,surface,7)
    a.run();b.run();same(a.stepper,b.stepper)

def test_failed_state_checkpoint_is_rejected(device,tmp_path):
    s=solid(device);s.set_driven_velocity([3],[0,0,-2])
    r=ResidentCorotationalStepper(s);r.step(1.)
    with pytest.raises(ResidentCorotationalError):r.save_checkpoint(tmp_path/"bad.npz")
    assert not (tmp_path/"bad.npz").exists()
    with pytest.raises(ResidentCorotationalError):r.time_state()

def test_checkpoint_rejects_corruption_source_and_duplicate(device,tmp_path,monkeypatch):
    from simtalks.solid import resident_checkpoint as cp
    r=ResidentCorotationalStepper(solid(device));p=tmp_path/"x.npz";r.save_checkpoint(p)
    with pytest.raises(FileExistsError):r.save_checkpoint(p)
    raw=p.read_bytes();bad=tmp_path/"truncated.npz";bad.write_bytes(raw[:len(raw)//2])
    with pytest.raises(Exception):ResidentCorotationalStepper.load_checkpoint(bad,device=device)
    with np.load(p,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    a["solid_u"][0,0]=.01
    np.savez(tmp_path/"corrupt.npz",**a)
    with pytest.raises(ValueError,match="checksum"):
        ResidentCorotationalStepper.load_checkpoint(tmp_path/"corrupt.npz",device=device)
    monkeypatch.setattr(cp,"_source",lambda: {})
    with pytest.raises(ValueError,match="source"):
        ResidentCorotationalStepper.load_checkpoint(p,device=device)

@pytest.mark.parametrize("field",["version","runtime","clock"])
def test_checkpoint_metadata_guard(device,tmp_path,field):
    import hashlib
    r=ResidentCorotationalStepper(solid(device));p=tmp_path/"source.npz";r.save_checkpoint(p)
    with np.load(p,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    m=json.loads(a["metadata"].tobytes())
    if field=="version":m["version"]=999
    elif field=="runtime":m["runtime"]["device_name"]="different processor"
    else:m["clock"]["previous_dt"]=.001
    encoded=json.dumps(m).encode()
    a["metadata"]=np.frombuffer(encoded,dtype=np.uint8)
    a["metadata_sha"]=np.frombuffer(hashlib.sha256(encoded).digest(),dtype=np.uint8)
    np.savez(tmp_path/"bad.npz",**a)
    with pytest.raises(ValueError):ResidentCorotationalStepper.load_checkpoint(tmp_path/"bad.npz",device=device)

def test_variable_grid_smooth_load_convergence(device):
    errors=[]
    for refinement in [1,2,4]:
        s=solid(device);r=ResidentCorotationalStepper(s);t=0.
        for h in np.tile(np.array([.007,.003,.002,.008])/refinement,5*refinement):
            r.step(h,force(r,[1+t*t,0,0]));t+=h
        r.check()
        exact=.5*t*t+t**4/12
        errors.append(abs(s.u.numpy()[0,0]-exact))
    assert all(3.8<a/b<4.2 for a,b in zip(errors,errors[1:]))

def test_hot_loop_no_readback_and_resume_export(device,tmp_path,monkeypatch):
    r=drop(device,True,1)
    original=wp.array.numpy
    def fail(*args,**kw):raise AssertionError("host readback in hot loop")
    with monkeypatch.context() as m:
        m.setattr(wp.array,"numpy",fail)
        r.advance(0);r.advance(1)
    r.save_checkpoint(tmp_path/"live.npz")
    b=type(r).load_checkpoint(tmp_path/"live.npz",device=device)
    out=b.resume()
    r.resume()
    same(r.stepper,b.stepper)
    from scripts.phase10_export import export_finished_gpu
    meta=export_finished_gpu(b,tmp_path/"trajectory.npz")
    assert b.stepper.time_state()["position_time_s"]==out["history"]["time_s"][-1]
    assert meta["time_scheme"]=="central_difference"
    with np.load(tmp_path/"trajectory.npz",allow_pickle=False) as z:
        assert str(z["time_scheme"])=="central_difference"
        np.testing.assert_array_equal(z["velocity_time_s"],out["history"]["velocity_time_s"])

def test_no_frames_restart(device,tmp_path):
    r=drop(device,False,0);r.advance(0);r.save_checkpoint(tmp_path/"r.npz")
    q=type(r).load_checkpoint(tmp_path/"r.npz",device=device)
    r.resume();q.resume();same(r.stepper,q.stepper)
    assert "frames" not in q.extract()
