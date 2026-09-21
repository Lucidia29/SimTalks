"""S12 local stress, objectivity, native observation and continuation contracts."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid.resident_corotational import ResidentCorotationalStepper, ResidentCorotationalError
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop
from scripts.verify_resident_rotation_stress import (
    mesh,solid,Q,rotation,affine_checks,reference,
)

@pytest.fixture(params=["cpu","cuda:0"])
def device(request):
    if request.param=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param

def prepared(device,precision="float64",scheme="central_difference"):
    X,conn=mesh(1)
    s=solid(X,conn,device)
    F=Q@np.diag([1.001,.9995,1.0002])
    s.set_displacement(X@(F-np.eye(3)).T)
    s.set_velocity(np.tile([.01,-.02,.003],(len(X),1)))
    r=ResidentCorotationalStepper(s,velocity_precision=precision,time_scheme=scheme)
    return r

def dynamic_bytes(r):
    return tuple(getattr(r.solid,name).numpy().tobytes() for name in ["x","u","v"])

def test_affine_objectivity_force_and_work_oracles(device):
    affine_checks(device)

def test_local_heterogeneous_materials_and_no_spatial_averaging(device):
    X,conn=mesh(2)
    E=1e6*(1+np.arange(len(conn))/len(conn))
    nu=np.linspace(.1,.35,len(conn))
    s=solid(X,conn,device,E=E,nu=nu)
    u=np.zeros_like(X);u[:,0]=.001/.02*(X[:,0]-.01)**2
    s.set_displacement(u)
    legacy=s.element_stresses().astype(float)
    r=ResidentCorotationalStepper(s);out=r.element_fields()
    want=reference(X,conn,u,s.lam_elem.numpy().astype(float),s.mu_elem.numpy().astype(float),s.vol.numpy().astype(float))
    assert out["cauchy_stress_pa"].shape==(len(conn),3,3)
    np.testing.assert_allclose(out["cauchy_stress_pa"],want["cauchy_stress_pa"],rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(legacy,out["cauchy_stress_pa"],rtol=2e-7,atol=1e-8)
    assert np.min(out["cauchy_stress_pa"][:,0,0])<0<np.max(out["cauchy_stress_pa"][:,0,0])
    assert all(v.dtype==np.float64 for v in out.values() if isinstance(v,np.ndarray))
    assert out["stress_measure"]=="Cauchy" and out["stress_frame"]=="global_cartesian"
    np.testing.assert_allclose(out["current_volume_m3"],out["reference_volume_m3"]*out["jacobian"],atol=0,rtol=1e-15)

@pytest.mark.parametrize("precision",["float32","float64"])
@pytest.mark.parametrize("scheme",["central_difference","legacy_kick_drift"])
def test_observation_does_not_change_trajectory_or_clock(device,precision,scheme):
    a=prepared(device,precision,scheme);b=prepared(device,precision,scheme)
    a.element_fields()
    for dt in [1e-7,2e-7,1.3e-7]*3:
        fa=wp.array(np.tile([.002,-.003,.001],(a.solid.n_node,1)),dtype=wp.vec3d,device=device)
        fb=wp.array(fa.numpy(),dtype=wp.vec3d,device=device)
        a.step(dt,fa);b.step(dt,fb)
        state=dynamic_bytes(a);clock=a.time_state()
        out=a.element_fields()
        assert dynamic_bytes(a)==state
        assert a.time_state()==clock==b.time_state()
        assert out["time_s"]==clock["position_time_s"]
        assert dynamic_bytes(a)==dynamic_bytes(b)
    # Returned arrays are snapshots, not mutable aliases to the device.
    out["cauchy_stress_pa"].fill(0)
    assert np.linalg.norm(a.element_fields()["cauchy_stress_pa"])>0

def test_observation_survives_native_restart(device,tmp_path):
    r=prepared(device)
    for dt in [1e-7,2e-7,5e-8]:r.step(dt)
    before=r.element_fields()
    path=tmp_path/"fields.npz";r.save_checkpoint(path)
    restored=ResidentCorotationalStepper.load_checkpoint(path,device=device)
    after=restored.element_fields()
    for key,value in before.items():
        if isinstance(value,np.ndarray):assert value.tobytes()==after[key].tobytes()
        else:assert value==after[key]
    r.step(3e-7);restored.step(3e-7)
    assert dynamic_bytes(r)==dynamic_bytes(restored)

def test_pending_trial_rejected_then_valid_commit_observable(device):
    r=prepared(device);force=r._force_array(None)
    r._validate(force);r._trial(1e-7,force)
    with pytest.raises(RuntimeError,match="accepted step boundary"):r.element_fields()
    r._post_and_commit(force)
    assert r.element_fields()["step_index"]==1

def test_invalid_geometry_and_latched_failure_are_not_observable(device):
    r=prepared(device);u=r.solid.u.numpy();X=r.solid._X_host
    u[:,0]=-2*X[:,0]
    r.solid.u.assign(u)
    with pytest.raises(ResidentCorotationalError):r.element_fields()
    r.solid.u.zero_()
    with pytest.raises(ResidentCorotationalError):r.element_fields()

def test_changed_owner_rejected(device):
    r=prepared(device)
    r.solid._resident_corotational_owner=None
    with pytest.raises(RuntimeError,match="owner"):r.element_fields()

def test_rotated_observation_uses_current_position_not_previous_force_cache(device):
    r=prepared(device);r.step(3e-7)
    s=r.solid;out=r.element_fields()
    want=reference(s._X_host,s._conn_host,s.u.numpy(),s.lam_elem.numpy().astype(float),
                   s.mu_elem.numpy().astype(float),s.vol.numpy().astype(float))
    np.testing.assert_allclose(out["first_piola_pa"],want["first_piola_pa"],rtol=1e-9,atol=1e-7)
    np.testing.assert_allclose(out["cauchy_stress_pa"],want["cauchy_stress_pa"],rtol=1e-9,atol=1e-7)
    assert out["time_s"]==3e-7

def test_runner_local_fields_compatible_with_legacy_volume_average(device):
    X,conn=mesh(1);s=solid(X,conn,device)
    s.set_displacement(X@(Q@np.diag([1.001,.9995,1.0002])-np.eye(3)).T)
    r=ResidentCorotationalPlaneDrop(s,point=[0,-1,0],normal=[0,1,0],stiffness=1000.,dt=1e-7,steps=2,frame_interval=1)
    r.run();out=r.stepper.element_fields();legacy=r.extract()["history"]["cauchy_stress_pa"][-1]
    v=out["reference_volume_m3"]
    # Existing history quantizes each element stress before FP64 reduction.
    average=np.einsum("e,eij->ij",v,out["cauchy_stress_pa"].astype(np.float32).astype(float))/sum(v)
    np.testing.assert_allclose(legacy,average,rtol=2e-7,atol=1e-7)


def test_observation_rejects_changed_cuda_stream():
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    r=prepared("cuda:0")
    state=dynamic_bytes(r);clock=r.time_state()
    with wp.ScopedStream(wp.Stream("cuda:0")):
        with pytest.raises(RuntimeError,match="original ordered stream"):
            r.element_fields()
    assert dynamic_bytes(r)==state and r.time_state()==clock
    assert r.element_fields()["step_index"]==0
