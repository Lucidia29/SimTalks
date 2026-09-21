"""S3: independently anchored FP64 initialization and cache/API regressions."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational import ResidentCorotationalStepper
from scripts.weighted_contact_model import mesh

@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable: CPU does not qualify GPU")
    return request.param

def setup(device, n=4, fixed=None):
    X, e = mesh(n)
    solid = FemSolid(X, e, E=1e9, nu=.25, rho=1000., device=device,
        kinematics="corotational", mass_precision="float64", fixed_nodes=fixed)
    return solid, X, e

def rotation():
    a,b=np.deg2rad([60.,20.])
    return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]]) @ np.array(
        [[1.,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])

def assign(s, X, target, method):
    if method == "positions":
        s.set_state(x=target)
    else:
        s.set_displacement(target-X)

@pytest.mark.parametrize("method", ["positions", "displacement"])
@pytest.mark.parametrize("strain", [0., 1e-4])
def test_rigid_and_true_strain_analytic_anchors(device, method, strain):
    s,X,e=setup(device)
    R=rotation()
    target=(X-X.mean(0)) @ (R @ np.diag([1+strain,1,1])).T + [.01,.02,-.003]
    assign(s,X,target,method)
    decoded=X+s.displacements()
    np.testing.assert_allclose(decoded,target,atol=1e-14,rtol=0)
    np.testing.assert_array_equal(s.x.numpy(),(target-s._origin).astype(np.float32))
    edges=(X[e[:,1:]]-X[e[:,0,None]]).transpose(0,2,1)
    grad=np.empty((len(e),4,3))
    grad[:,1:]=np.linalg.inv(edges)
    grad[:,0]=-grad[:,1:].sum(1)
    vol=np.linalg.det(edges)/6
    F=np.einsum("eai,eaj->eij",decoded[e]-decoded[e[:,0,None]],grad)
    u,_,vh=np.linalg.svd(F); polar=u@vh
    eps=.5*(polar.transpose(0,2,1)@F+F.transpose(0,2,1)@polar)-np.eye(3)
    force=s.internal_force().astype(float); energy=s.strain_energy()
    if strain == 0.:
        assert np.max(np.linalg.norm(eps,axis=(1,2))) <= 1e-11
        assert energy <= 1e-16
        assert np.max(np.linalg.norm(force,axis=1)) <= 1e-6
    else:
        expected_eps=np.diag([strain,0,0])
        assert np.max(np.linalg.norm(eps-expected_eps,axis=(1,2)))/strain <= 1e-7
        P=R @ np.diag([1.2e9*strain,4e8*strain,4e8*strain])
        expected=np.zeros_like(X)
        np.add.at(expected,e.ravel(),(vol[:,None,None]*np.einsum("ij,eaj->eai",P,grad)).reshape(-1,3))
        assert np.linalg.norm(force-expected)/np.linalg.norm(expected) <= 1e-5
        assert abs(energy/1.2e-5-1) <= 1e-5

@pytest.mark.parametrize("method", ["positions","displacement"])
def test_repeated_state_fixed_nodes_offsets_and_input_ownership(device,method):
    s,X,e=setup(device,n=1,fixed=[0])
    s._position_offset_host[:]=.5
    s._position_offset.fill_(wp.vec3(.5,.5,.5))
    d=np.zeros_like(X); d[:,0]=X[:,0]*1e-4; d[0]=[1e-5,0,0]
    original=d.copy()
    target=X+d; original_target=target.copy()
    if method=="positions": s.set_state(x=target)
    else: s.set_displacement(d)
    np.testing.assert_array_equal(d,original)
    np.testing.assert_array_equal(target,original_target)
    d[0]=0
    np.testing.assert_allclose(s.displacements(),d,atol=1e-14,rtol=0)
    assert np.all(s.u.numpy()[0]==0)
    assert not np.any(s._position_offset_host) and not np.any(s._position_offset.numpy())
    prior=s.u.numpy().copy()
    s.set_state(v=np.full_like(X,.03))
    np.testing.assert_array_equal(s.u.numpy(),prior)
    assert np.all(s.velocities()[0]==0)
    s.step(1e-8)
    assign(s,X,X,method)
    np.testing.assert_array_equal(s.displacements(),np.zeros_like(X))
    np.testing.assert_array_equal(s.x.numpy(),s.X.numpy())

@pytest.mark.parametrize("method", ["positions","displacement"])
@pytest.mark.parametrize("bad", ["nan","inverted","shape"])
def test_rejected_position_preserves_accepted_state(device,method,bad):
    s,X,e=setup(device,n=1)
    target=X.copy()
    if bad=="nan": target[0,0]=np.nan
    elif bad=="inverted": target[:,0]*=-1
    else: target=target[:-1]
    before=[a.numpy().copy() for a in (s.x,s.u,s.v)]
    with pytest.raises(ValueError):
        assign(s,X if bad!="shape" else X[:-1],target,method)
    for a,b in zip((s.x,s.u,s.v),before):
        np.testing.assert_array_equal(a.numpy(),b)

@pytest.mark.parametrize("method",["positions","displacement"])
def test_rigid_short_window_and_full_precision_restart(device,method):
    s,X,e=setup(device)
    target=(X-X.mean(0))@rotation().T+[.01,.02,-.003]
    assign(s,X,target,method)
    v=np.tile([.03,-.1,0.],(len(X),1))
    s.set_state(v=v.copy())
    v0=s.velocities().astype(float)
    runner=ResidentCorotationalStepper(s, velocity_precision="float32")
    h=.0625e-6
    for n in range(32):
        runner.step(h)
    runner.check()
    exact=target+32*h*v0
    np.testing.assert_allclose(X+s.displacements(),exact,atol=1e-10,rtol=0)
    np.testing.assert_allclose(s.velocities(),v0,atol=1e-7,rtol=0)
    np.testing.assert_allclose(s.positions(),X+s.displacements(),atol=5e-9,rtol=0)
    restart=s.displacements()
    s.set_displacement(restart)
    np.testing.assert_array_equal(s.displacements(),restart)
    with pytest.raises(RuntimeError,match="rebound"):
        runner.step(h)
