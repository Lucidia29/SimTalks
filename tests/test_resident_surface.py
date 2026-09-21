"""Resident coupling, every native observation, and time-loop residency boundary."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_surface_drop import ResidentSurfacePlaneDrop
from scripts.weighted_contact_model import mesh,geometry,nominal_state
from scripts.phase6_surface_oracle import surface_response
from scripts.phase6_dynamics_oracle import simulate

def make(device):
    X,e=mesh(1);g=geometry(X,e);x,v=nominal_state(X)
    x[:,1]-=x[:,1].min()+.0005;v*=.1
    s=FemSolid(X,e,E=1e7,nu=.25,rho=1000.,device=device,
        global_damping=0.,kinematics="corotational",mass_precision="float64")
    s.set_state(x=x,v=v)
    decoded=X+s.u.numpy()+s._position_offset.numpy()[0].astype(float)
    spec=dict(reference=X.tolist(),elements=e.tolist(),initial_x=decoded.tolist(),
        initial_v=s.v.numpy().astype(float).tolist(),E=1e7,nu=.25,rho=1000.,kappa=8e8)
    return s,g,spec

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_coupled_blind_bulk_and_surface(device):
    s,g,spec=make(device)
    r=ResidentSurfacePlaneDrop(s,faces=g["boundary"],kappa=8e8,dt=.5e-6,steps=128,frame_interval=1,time_scheme="legacy_kick_drift")
    r.run();a=r.extract();h=a["history"];frames=a["frames"]
    b=simulate(spec,.5e-6,128)
    np.testing.assert_allclose(frames["positions"],b["x"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(frames["velocity"],b["v"],atol=2e-6,rtol=0)
    np.testing.assert_allclose(frames["contact_force"],b["contact_force"],atol=1e-7,rtol=1e-7)
    for i in (0,1,32,64,128):
        x=frames["positions"][i];v=frames["velocity"][i].astype(float)
        f,u=surface_response(spec["reference"],g["boundary"],x,8e8)
        m=g["mass"];p=m[:,None]*v
        expected=dict(contact_force_n=f.sum(axis=0),contact_torque_nm=np.cross(x,f).sum(axis=0),
            momentum_kg_m_s=p.sum(axis=0),angular_momentum_kg_m2_s=np.cross(x,p).sum(axis=0),
            kinetic_energy_j=.5*np.sum(p*v),contact_energy_j=u)
        for key,val in expected.items():np.testing.assert_allclose(h[key][i],val,atol=1e-12,rtol=1e-10)
        assert h["active_faces"][i]==np.sum(np.any(x[g["boundary"],1]<0,axis=1))
    assert "active_nodes" not in h
    with pytest.raises(RuntimeError):r.run()

def test_resident_64_steps_no_host_transfer(monkeypatch):
    s,g,spec=make("cuda:0")
    r=ResidentSurfacePlaneDrop(s,faces=g["boundary"],kappa=8e8,dt=.5e-6,steps=64,frame_interval=1)
    # Compile before audited region, using a separate runner.
    ws,wg,_=make("cuda:0")
    warm=ResidentSurfacePlaneDrop(ws,faces=wg["boundary"],kappa=8e8,dt=.5e-6,steps=1)
    warm.run()
    counts=dict(numpy=0,host_copy=0,sync=0)
    original_copy=wp.copy
    def banned_numpy(*a,**kw):
        counts["numpy"]+=1;raise AssertionError("host array read during loop")
    def banned_sync(*a,**kw):
        counts["sync"]+=1;raise AssertionError("explicit sync during loop")
    def checked_copy(dst,src,*a,**kw):
        if not (dst.device.is_cuda and src.device.is_cuda):
            counts["host_copy"]+=1;raise AssertionError("host/device transfer in loop")
        return original_copy(dst,src,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(wp.array,"numpy",banned_numpy)
        m.setattr(wp,"copy",checked_copy)
        m.setattr(wp,"synchronize",banned_sync)
        m.setattr(wp,"synchronize_device",banned_sync)
        m.setattr(wp,"synchronize_stream",banned_sync)
        for i in range(64):r.advance(i)
        r.finish()
    assert counts==dict(numpy=0,host_copy=0,sync=0)
    r.extract()
