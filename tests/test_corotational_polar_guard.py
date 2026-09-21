"""S18: actual-device polar qualification and transactional failure contracts."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid import CorotationalPolarError, COROTATIONAL_POLAR_TOLERANCE
from simtalks.solid.fem_explicit import (
    FemSolid, CorotationalJacobianError, _proper_polar_rotation64, _polar_residual64)
from simtalks.solid.resident_corotational import ResidentCorotationalStepper, ResidentCorotationalError
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop

@pytest.fixture(params=["cpu","cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable; GPU acceptance remains open")
    return request.param

@wp.kernel
def computed_polar(F:wp.array(dtype=wp.mat33d), R:wp.array(dtype=wp.mat33d),
                   residual:wp.array(dtype=wp.float64)):
    e=wp.tid()
    r=_proper_polar_rotation64(F[e])
    R[e]=r
    residual[e]=_polar_residual64(F[e],r)

@wp.kernel
def supplied_polar(F:wp.array(dtype=wp.mat33d), R:wp.array(dtype=wp.mat33d),
                   residual:wp.array(dtype=wp.float64)):
    e=wp.tid()
    residual[e]=_polar_residual64(F[e],R[e])

def probe(device,Fs,Rs=None):
    fs=wp.array(np.asarray(Fs),dtype=wp.mat33d,device=device)
    rs=wp.empty(len(Fs),dtype=wp.mat33d,device=device) if Rs is None else wp.array(np.asarray(Rs),dtype=wp.mat33d,device=device)
    errors=wp.empty(len(Fs),dtype=wp.float64,device=device)
    wp.launch(computed_polar if Rs is None else supplied_polar,len(Fs),inputs=[fs,rs,errors],device=device)
    return rs.numpy(),errors.numpy()

def rotation(rng):
    q,_=np.linalg.qr(rng.normal(size=(3,3)))
    q[:,0]*=np.linalg.det(q)
    return q

def test_independent_svd_oracle_rotations_and_repeated_stretches(device):
    rng=np.random.default_rng(180)
    fs=[np.eye(3),np.diag([-1.,-1.,1.]),np.diag([.95,1.,1.05])]
    for i in range(128):
        q,v=rotation(rng),rotation(rng)
        lam=rng.uniform(.95,1.05,3)
        if i%4==0:lam[1]=lam[0]
        if i%4==1:lam[:]=lam[0]
        fs.append(q@v@np.diag(lam)@v.T)
    rs,err=probe(device,fs)
    assert np.max(err)<=COROTATIONAL_POLAR_TOLERANCE
    for f,r in zip(fs,rs):
        left,_,right=np.linalg.svd(f)
        np.testing.assert_allclose(r,left@right,rtol=0,atol=1e-9)
        assert np.linalg.norm(r.T@r-np.eye(3))<=1e-10
        u=.5*(r.T@f+f.T@r)
        assert np.linalg.eigvalsh(u).min()>0
        assert np.linalg.norm(f-r@u)/np.linalg.norm(f)<=1e-10

def test_anisotropic_positive_volume_reproducer(device):
    fs=[np.diag([.1,1.,10.]),np.diag([.01,1.,100.])]
    rs,errors=probe(device,fs)
    np.testing.assert_allclose(np.linalg.det(fs),1.,atol=1e-14)
    np.testing.assert_allclose(errors,[1.496118662611061e-5,3.0172807938300514],rtol=1e-8)
    assert np.all(errors>COROTATIONAL_POLAR_TOLERANCE)

def test_factor_checks_catch_reflection_wrong_branch_and_wrong_rotation(device):
    f=np.eye(3)
    q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    _,err=probe(device,[f]*5,[np.diag([1.,1.,-1.]),np.diag([-1.,-1.,1.]),q,
                              np.eye(3)*1.001,np.full((3,3),np.nan)])
    assert np.all(err>COROTATIONAL_POLAR_TOLERANCE)
    # Check scaling independently of det(F) preconditions; no overflowing norm.
    _,err=probe(device,[np.eye(3)*1e200,np.eye(3)*1e-200],[np.eye(3)]*2)
    np.testing.assert_array_equal(err,[0.,0.])

def make(device,two=False):
    X=np.vstack([np.zeros(3),np.eye(3)])
    if two:X=np.vstack([X,X+[2.,0.,0.]])
    s=FemSolid(X,np.arange(len(X)).reshape(-1,4),E=1e7,nu=.25,rho=1000.,
        kinematics="corotational",mass_precision="float64",device=device,global_damping=0.)
    return s

def bad_u(s):
    u=np.zeros((s.n_node,3))
    u[:4]=s._X_host[:4]@(np.diag([.01,1.,100.])-np.eye(3)).T
    return u

def state(s):
    return tuple(getattr(s,n).numpy().tobytes() for n in ["x","u","v"])

@pytest.mark.parametrize("setter",["set_state","set_displacement"])
def test_manual_state_rejects_before_rebinding_or_velocity_change(device,setter):
    s=make(device);before=state(s)
    offset=s._position_offset.numpy().tobytes()
    ids=tuple(id(getattr(s,n)) for n in ["x","u","v"])
    with pytest.raises(CorotationalPolarError) as caught:
        if setter=="set_state":s.set_state(x=s._X_host+bad_u(s),v=np.ones((4,3)))
        else:s.set_displacement(bad_u(s))
    e=caught.value
    assert e.element_id==0 and e.stage==setter and e.jacobian==pytest.approx(1.)
    assert e.residual>e.threshold and e.reason=="polar"
    assert state(s)==before and s._position_offset.numpy().tobytes()==offset
    assert tuple(id(getattr(s,n)) for n in ["x","u","v"])==ids

@pytest.mark.parametrize("method",["step","internal_force","element_stresses","strain_energy","nodal_accelerations"])
def test_synchronous_entrypoints_reject_corrupted_positive_J_before_stress(device,method):
    s=make(device);s.u.assign(bad_u(s));before=state(s)
    s.fe.fill_(wp.vec3(float("nan"),float("nan"),float("nan")))
    with pytest.raises(CorotationalPolarError) as caught:
        getattr(s,method)(1e-7) if method=="step" else getattr(s,method)()
    assert caught.value.element_id==0 and caught.value.jacobian==pytest.approx(1.)
    assert caught.value.residual>1.
    assert state(s)==before
    if method in ["step","internal_force","nodal_accelerations"]:
        np.testing.assert_array_equal(s.fe.numpy(),0.)

@pytest.mark.parametrize("resident",[False,True])
def test_trial_polar_failure_not_committed(device,resident):
    s=make(device);s.set_velocity(bad_u(s))
    r=ResidentCorotationalStepper(s) if resident else None
    before=state(s)
    if resident:
        r.step(1.)
        with pytest.raises(ResidentCorotationalError) as caught:r.check()
    else:
        with pytest.raises(CorotationalPolarError) as caught:s.step(1.)
    assert caught.value.stage=="post_integrate"
    assert caught.value.element_id==0 and caught.value.residual>1.
    assert state(s)==before

@pytest.mark.parametrize("first_polar",[False,True])
@pytest.mark.parametrize("resident",[False,True])
def test_lowest_mixed_failure_is_deterministic_and_keeps_its_diagnostic(device,first_polar,resident):
    s=make(device,two=True);u=bad_u(s)
    if first_polar:u[7,2]=-1.5
    else:
        u[:4]=0.;u[3,2]=-1.5
        u[4:]=bad_u(make(device))
    s.u.assign(u)
    if resident:
        r=ResidentCorotationalStepper(s);r.step(1e-7)
        with pytest.raises(ResidentCorotationalError) as caught:r.check()
    else:
        with pytest.raises(CorotationalPolarError if first_polar else CorotationalJacobianError) as caught:s.step(1e-7)
    e=caught.value
    assert e.element_id==0 and e.jacobian==pytest.approx(1. if first_polar else -.5)
    if first_polar:assert e.residual>1.
    elif resident:assert e.reason=="jacobian" and e.residual==-1.

def test_resident_first_polar_failure_persists_and_blocks_exports(device,tmp_path):
    s=make(device);r=ResidentCorotationalStepper(s)
    r.step(1e-7);r.check()
    s.u.assign(bad_u(s));before=state(s)
    r.step(1e-7)
    with pytest.raises(ResidentCorotationalError) as caught:r.check()
    original=(caught.value.step_index,caught.value.stage,caught.value.element_id,caught.value.residual)
    assert original[:3]==(1,"pre_force",0)
    s._corotational_polar_residual.fill_(123.) # Prove saved residual is independent of scratch.
    for _ in range(3):
        r.step(1e-7)
        for action in [r.check,r.element_fields,r.time_state,lambda:r.save_checkpoint(tmp_path/"bad.npz")]:
            with pytest.raises(ResidentCorotationalError) as caught:action()
            e=caught.value
            assert (e.step_index,e.stage,e.element_id,e.residual)==original
            assert e.reason=="polar"
        assert state(s)==before
    assert not (tmp_path/"bad.npz").exists()

def test_positive_volume_polar_failure_blocks_history(device):
    s=make(device)
    run=ResidentCorotationalPlaneDrop(s,point=[0,-10,0],normal=[0,1,0],
        stiffness=1000.,dt=1e-7,steps=2,frame_interval=1)
    s.u.assign(bad_u(s))
    with pytest.raises(ResidentCorotationalError):run.run()
    with pytest.raises(ResidentCorotationalError) as caught:run.extract()
    assert caught.value.reason=="polar"


@pytest.mark.parametrize("entry",["element_fields","synchronized_velocity","checkpoint"])
def test_resident_read_entry_detects_bad_polar_without_prior_step(device,tmp_path,entry):
    s=make(device);r=ResidentCorotationalStepper(s);s.u.assign(bad_u(s))
    before=state(s)
    with pytest.raises(ResidentCorotationalError) as caught:
        if entry=="checkpoint":r.save_checkpoint(tmp_path/"bad.npz")
        else:getattr(r,entry)()
    assert caught.value.reason=="polar" and caught.value.stage=="pre_force"
    assert state(s)==before
    assert not (tmp_path/"bad.npz").exists()
