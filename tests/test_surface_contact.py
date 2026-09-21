"""Blind sign-pattern oracle, exact rigid anchors and variational force checks."""
import itertools
import numpy as np
import pytest
import warp as wp
from simtalks.solid.device_surface_contact import DeviceSurfacePlaneContact
from scripts.phase6_surface_cpu import surface_response as worker
from scripts.phase6_surface_oracle import surface_response as blind
from scripts.weighted_contact_model import mesh,geometry
from scripts.phase5_contact_quadrature import rigid_y
from scripts.phase5_rigid_analytic_oracle import contact_flat,contact_tilted

def analytic(d,pose):return (contact_flat if pose=="flat" else contact_tilted)(d)

@pytest.fixture(params=["cpu","cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.fail("CUDA is required for Phase6 acceptance")
    return request.param

def gpu(X,faces,x,kappa,device,point=(0,0,0),normal=(0,1,0)):
    obj=DeviceSurfacePlaneContact(X,faces,kappa=kappa,device=device,point=point,normal=normal)
    obj.evaluate(wp.array(x,dtype=wp.vec3d,device=device))
    s=obj.snapshot()
    return s["forces"],s["contact_energy"]

@pytest.mark.parametrize("p",[
 [0,0,0],[-1,-2,-3],[1,1,1],[1,2,3],[1,-1,-1],[1,1,-1],
 [0,1,-1],[0,0,1],[0,1,1],[1e-10,-1,-2],[-1e-10,1,2]])
def test_sign_patterns_permutations_and_blind(device,p):
    X=np.array([[0.,0,0],[1,0,0],[0,0,1]])
    x=X.copy();x[:,1]=-np.array(p)
    f0,u0=blind(X,[[0,1,2]],x,12.)
    for perm in itertools.permutations(range(3)):
        for response in (worker,lambda X,faces,x,k:gpu(X,faces,x,k,device)):
            f,u=response(X,[perm],x,12.)
            np.testing.assert_allclose(f,f0,rtol=1e-10,atol=1e-12)
            assert u==pytest.approx(u0,rel=1e-10,abs=1e-16)
            assert u>=0
            assert np.all(f[:,1]>=-1e-15)

def test_exact_nodal_force_energy_and_torque(device):
    X=np.array([[0.,0,0],[1,0,0],[0,0,1]])
    x=X.copy();x[:,1]=[-1,1,1]
    f,u=gpu(X,[[0,1,2]],x,12.,device)
    np.testing.assert_allclose(f[:,1],[.375,.0625,.0625],rtol=1e-13,atol=1e-15)
    assert u==pytest.approx(.125,rel=1e-13)
    np.testing.assert_allclose(np.cross(x,f).sum(axis=0),[-.0625,0,.0625],atol=1e-14)
    # Stretch the current face in its plane: reference measure does not change.
    z=x.copy();z[:,0]*=3;z[:,2]*=2
    f2,u2=gpu(X,[[0,1,2]],z,12.,device)
    np.testing.assert_allclose(f,f2,atol=1e-14)
    assert u==u2

@pytest.mark.parametrize("n",[1,2,4])
@pytest.mark.parametrize("pose",["flat","tilted"])
def test_48_rigid_analytic_states(device,n,pose):
    X,e=mesh(n);faces=geometry(X,e)["boundary"]
    for d in (0,5e-6,1e-5,2.5e-5,5e-5,1e-4,2e-4,5e-4):
        x=X.copy();x[:,1]=rigid_y(X,pose,d)
        expected_f,expected_u=analytic(d,pose)
        f,u=gpu(X,faces,x,8e8,device)
        np.testing.assert_allclose(f.sum(axis=0),[0,expected_f,0],rtol=1e-10,atol=1e-11)
        assert u==pytest.approx(expected_u,rel=1e-10,abs=1e-16)
        fb,ub=blind(X,faces,x,8e8)
        np.testing.assert_allclose(f,fb,rtol=1e-10,atol=1e-12)
        assert u==pytest.approx(ub,rel=1e-10,abs=1e-16)

def test_random_gradients_covariance_and_torque(device):
    rng=np.random.default_rng(6042026)
    for i in range(64):
        X=rng.normal(size=(3,3));x=rng.normal(size=(3,3))
        n=rng.normal(size=3);n/=np.linalg.norm(n);point=rng.normal(size=3)
        k=17.
        f,u=gpu(X,[[0,1,2]],x,k,device,point,n)
        fb,ub=blind(X,[[0,1,2]],x,k,point,n)
        np.testing.assert_allclose(f,fb,rtol=1e-10,atol=1e-12)
        assert u==pytest.approx(ub,rel=1e-10,abs=1e-12)
        assert abs(np.dot(np.cross(x-point,f).sum(axis=0),n))<1e-10*max(np.linalg.norm(f),1)
        # Independent energy formula finite differences all nodal components.
        grad=np.zeros((3,3));h=1e-6
        for a in range(3):
            for b in range(3):
                xp=x.copy();xm=x.copy();xp[a,b]+=h;xm[a,b]-=h
                up=blind(X,[[0,1,2]],xp,k,point,n)[1]
                um=blind(X,[[0,1,2]],xm,k,point,n)[1]
                grad[a,b]=-(up-um)/(2*h)
        assert np.max(np.abs(f-grad))/max(np.max(np.abs(f)),1.)<=2e-6
        Q,_=np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(Q)<0:Q[:,0]*=-1
        shift=rng.normal(size=3)
        fr,ur=gpu(X@Q.T+shift,[[0,1,2]],x@Q.T+shift,k,device,point@Q.T+shift,n@Q.T)
        np.testing.assert_allclose(fr,f@Q.T,rtol=1e-10,atol=1e-10)
        assert ur==pytest.approx(u,rel=1e-10,abs=1e-10)

def test_transition_energy_direction_and_small_positive_patch(device):
    X=np.array([[0.,0,0],[1,0,0],[0,0,1]])
    for p in ([0,1,-1],[0,0,1],[0,0,0],[1e-10,1e-10,-1]):
        x=X.copy();x[:,1]=-np.asarray(p)
        f,u=gpu(X,[[0,1,2]],x,12.,device)
        assert u>=0 and np.all(f[:,1]>=-1e-25)
        fw,uw=worker(X,[[0,1,2]],x,12.)
        np.testing.assert_allclose(f,fw,atol=1e-25,rtol=1e-12)
        assert u==pytest.approx(uw,rel=1e-12,abs=1e-35)
        # One-sided directional derivative at exact contact transitions.
        for h in (1e-5,1e-6,1e-7):
            xp=x.copy();xp[:,1]-=h
            up=gpu(X,[[0,1,2]],xp,12.,device)[1]
            err=abs((up-u)/h-f[:,1].sum())
            assert err<=20*h

@pytest.mark.parametrize("bad",["duplicate","repeated","float_index","out_of_range","degenerate","nan_reference","zero_k","zero_n"])
def test_invalid_configuration(device,bad):
    X=np.array([[0.,0,0],[1,0,0],[0,0,1]])
    f=[[0,1,2]];k=12.;n=[0,1,0]
    if bad=="duplicate":f=[[0,1,2],[2,1,0]]
    elif bad=="repeated":f=[[0,1,1]]
    elif bad=="float_index":f=[[0.,1.,2.]]
    elif bad=="out_of_range":f=[[0,1,3]]
    elif bad=="degenerate":X[2]=X[1]
    elif bad=="nan_reference":X[0,0]=np.nan
    elif bad=="zero_k":k=0
    elif bad=="zero_n":n=[0,0,0]
    with pytest.raises(ValueError):DeviceSurfacePlaneContact(X,f,kappa=k,normal=n,device=device)

def test_dynamic_nonfinite_and_observation_boundary(device):
    X=np.array([[0.,0,0],[1,0,0],[0,0,1]])
    c=DeviceSurfacePlaneContact(X,[[0,1,2]],kappa=12.,device=device)
    with pytest.raises(RuntimeError):c.snapshot()
    bad=X.copy();bad[0,1]=np.nan
    c.evaluate(wp.array(bad,dtype=wp.vec3d,device=device))
    with pytest.raises(ValueError):c.snapshot()
    c.evaluate(wp.array(X,dtype=wp.vec3d,device=device))
    np.testing.assert_array_equal(c.snapshot()["forces"],np.zeros((3,3)))
