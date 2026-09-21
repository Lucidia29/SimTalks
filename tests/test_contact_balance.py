"""S14: physically timed impulse/energy, geometric events and restart."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid import contact_balance as cb
from tests.test_resident_time_restart import drop

@pytest.mark.parametrize("device", ["cpu","cuda:0"])
@pytest.mark.parametrize("surface", [False,True])
def test_gpu_balance_matches_independent_nodal_sync_and_impulse(device,surface,tmp_path):
    if device.startswith("cuda") and not wp.is_cuda_available(): pytest.skip("no CUDA")
    a=drop(device,surface)
    a.run()
    data=a.extract(); h=data["history"]; b=data["balance"]
    a._prepare()
    v=a.stepper.synchronized_velocity(a.f_ext)
    x=a.absolute.numpy();m=a.solid.m_node.numpy()
    np.testing.assert_allclose(b["momentum_kg_m_s"][-1], (m[:,None]*v).sum(0),atol=2e-14)
    np.testing.assert_allclose(b["kinetic_energy_j"][-1],.5*np.sum(m[:,None]*v*v),atol=2e-14)
    np.testing.assert_allclose(b["angular_momentum_kg_m2_s"][-1],
                               np.cross(x,m[:,None]*v).sum(0),atol=2e-14)
    assert np.max(np.abs(b["arithmetic_momentum_residual_ns"])) < 1e-12
    assert np.max(np.abs(b["arithmetic_angular_residual_nms"])) < 1e-12
    # Checkpoint serializes diagnostics, including at the finished boundary.
    a.save_checkpoint(tmp_path/"done.npz")
    r=type(a).load_checkpoint(tmp_path/"done.npz",device=device)
    np.testing.assert_array_equal(a.balance.numpy(),r.balance.numpy())
    for name in ["momentum_kg_m_s","energy_error_j","contact_impulse_ns"]:
        np.testing.assert_array_equal(b[name],r.extract()["balance"][name])

@pytest.mark.parametrize("surface", [False,True])
@pytest.mark.parametrize("scheme",["central_difference","legacy_kick_drift"])
def test_no_frame_dependence_or_stepwise_readback(surface,scheme,monkeypatch):
    a=drop("cpu",surface,interval=1);c=drop("cpu",surface,interval=0)
    # Constructors take the scheme as binding; create same scheme through factory.
    if scheme=="legacy_kick_drift":
        # Do not mutate a claimed runner: use its checked initial checkpoint config builder below.
        from simtalks.solid.fem_explicit import FemSolid
        from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop
        def make(interval):
            s=FemSolid(np.vstack([np.zeros(3),np.eye(3)]),[[0,1,2,3]],E=1e3,nu=.25,
                       rho=1000,device="cpu",kinematics="corotational",mass_precision="float64")
            s.set_displacement(np.tile([0,-.001,0],(4,1)))
            s.set_velocity(np.tile([.013,-.2,.021],(4,1)))
            kw=dict(dt=1e-4,steps=8,frame_interval=interval,point=(0,0,0),
                    normal=(.1,1,.2),gravity=(0,-9.81,0),time_scheme=scheme)
            if surface:
                from simtalks.solid.resident_surface_drop import ResidentSurfacePlaneDrop
                return ResidentSurfacePlaneDrop(s,faces=[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],kappa=1e4,**kw)
            return ResidentCorotationalPlaneDrop(s,stiffness=1e4,**kw)
        a,c=make(1),make(0)
    original=wp.array.numpy
    def forbidden(*args,**kw): raise AssertionError("readback in hot loop")
    with monkeypatch.context() as m:
        m.setattr(wp.array,"numpy",forbidden)
        for r in (a,c):
            for i in range(r.steps):r.advance(i)
            r.finish()
    np.testing.assert_array_equal(a.balance.numpy(),c.balance.numpy())
    b=a.extract()["balance"]
    assert np.max(np.abs(b["arithmetic_momentum_residual_ns"]))<1e-12
    assert np.max(np.abs(b["arithmetic_angular_residual_nms"]))<1e-12

def test_point_collision_analytic_and_refinement():
    errors=[]
    for h in [.002,.001,.0005]:
        n=round(.5/h);y=np.empty(n+1);v=np.empty(n+1);f=np.empty(n+1)
        y[0]=0.;v[0]=-1.
        for i in range(n):
            f[i]=100*max(-y[i],0.)
            v[i+1]=v[i]+(.5*h if i==0 else h)*f[i]
            y[i+1]=y[i]+h*v[i+1]
        f[-1]=100*max(-y[-1],0.)
        vs=v.copy();vs[1:]+=.5*h*f[1:]
        j=cb.impulse(np.column_stack([f,0*f,0*f]),h,"central_difference")[:,0]
        assert np.max(abs(vs-vs[0]-j))<1e-13
        assert abs(vs[-1]-1)<.001
        t=np.arange(n+1)*h
        exact=np.where(t<=np.pi/10,-np.sin(10*t)/10,t-np.pi/10)
        errors.append(float(np.max(abs(y-exact))))
        assert abs(-y.min()-.1)<1e-5
        energy=.5*vs**2+.5*100*np.minimum(y,0)**2
        assert np.max(abs(energy-.5)) < 2*h*h*100
        events=cb.contact_events(t,f>0)
        assert events["interval_count"]==1 and not events["terminal_active"]
        lo,hi=events["intervals"][0]["end_bracket_s"]
        assert lo-h<=np.pi/10<=hi+h
    assert errors[0]>3*errors[1] and errors[1]>3*errors[2]

def test_events_multiple_initial_and_terminal_contact():
    e=cb.contact_events(np.arange(7.),[1,1,0,0,2,0,1])
    assert e["interval_count"]==3 and e["terminal_active"]
    assert e["intervals"][0]==dict(start_bracket_s=[0.,0.],initial_contact=True,
                                  end_bracket_s=[1.,2.],terminal_active=False)
    assert e["intervals"][-1]["end_bracket_s"] is None
    assert cb.contact_events([0.],[0.])["interval_count"]==0
    with pytest.raises(ValueError):cb.contact_events([0,0],[1,0])

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("h",[.002,.001,.0005])
def test_point_golden_through_production_contact_and_kick(device,h):
    from simtalks.solid.device_contact import DeviceRigidPlaneContact
    from simtalks.solid.resident_time import _trial_64
    if device.startswith("cuda") and not wp.is_cuda_available(): pytest.skip("no CUDA")
    c=DeviceRigidPlaneContact(1,point=(0,0,0),normal=(0,1,0),stiffness=100.,device=device)
    status=wp.array([-1],dtype=wp.int32,device=device)
    u=wp.zeros(1,dtype=wp.vec3d,device=device);un=wp.zeros_like(u)
    v=wp.array([[0,-1,0]],dtype=wp.vec3d,device=device);vn=wp.zeros_like(v)
    zero=wp.zeros(1,dtype=wp.vec3,device=device);xn=wp.zeros_like(zero)
    inv=wp.ones(1,dtype=wp.float64,device=device);free=wp.ones(1,dtype=float,device=device)
    y=0.;vr=-1.
    for i in range(round(.5/h)):
        c.evaluate(u)
        wp.launch(_trial_64,1,inputs=[status,c.forces,zero,inv,free,
             wp.float64(.5*h if i==0 else h),wp.float64(h),v,u,zero,zero,vn,un,xn],device=device)
        u,un=un,u;v,vn=vn,v
        # Independent scalar recurrence, compared to actual production kernels.
        vr+=(.5*h if i==0 else h)*100*max(-y,0.)
        y+=h*vr
    np.testing.assert_allclose(u.numpy()[0,1],y,rtol=0,atol=5e-15)
    np.testing.assert_allclose(v.numpy()[0,1],vr,rtol=0,atol=5e-15)
    assert abs(vr-1)<.001 and y>0

def test_empty_impulse_rejected():
    with pytest.raises(ValueError): cb.impulse(np.empty((0,3)),.1,"central_difference")
