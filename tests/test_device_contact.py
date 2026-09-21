import numpy as np
import pytest
import warp as wp
from simtalks.solid.device_contact import DeviceRigidPlaneContact
from simtalks.solid.fem_explicit import rigid_plane_contact_response

X = np.array([[0.,0.,-.02],[0.,0.,0.],[0.,0.,.03],[0.,0.,-.01]])
CFG = dict(normal=(0.,0.,2.), node_indices=[3,0,2], stiffness=[2000.,1000.,3000.])

@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    return request.param

def sample(x, device, **kw):
    c = DeviceRigidPlaneContact(len(x), device=device, **kw)
    c.evaluate(wp.array(x, dtype=wp.vec3d, device=device))
    return c.snapshot()

def assert_ref(x, device, **kw):
    actual = sample(x, device, **kw)
    ref = rigid_plane_contact_response(x, np.zeros_like(x), **kw)
    for key, atol in [("forces",1e-10),("total_force",1e-10),
                      ("spring_energy",1e-12),("max_penetration",1e-12)]:
        np.testing.assert_allclose(actual[key], ref[key], rtol=1e-6, atol=atol)
    np.testing.assert_array_equal(actual["active_node_indices"],ref["active_node_indices"])
    assert actual["active_nodes"] == ref["active_nodes"]
    return actual

def test_blind_gemini_oracle(device):
    # Frozen before implementation: S0 Run loop-06f49f050d8c44f98f426f2a4c04e840.
    a = assert_ref(X, device, **CFG)
    np.testing.assert_allclose(a["forces"], [[0,0,20],[0,0,0],[0,0,0],[0,0,20]], atol=1e-10, rtol=1e-6)
    assert a["spring_energy"] == pytest.approx(.3, abs=1e-12, rel=1e-6)
    assert a["max_penetration"] == pytest.approx(.02, abs=1e-12, rel=1e-6)
    np.testing.assert_array_equal(a["active_node_indices"], [3,0])

@pytest.mark.parametrize("k",[1000., [1000.,5.,3000.,2000.], [2000.,1000.,3000.]])
def test_stiffness_forms_and_ignored_deep_node(device,k):
    x=X.copy();x[1,2]=-100.
    assert_ref(x,device,normal=(0,0,2),node_indices=[3,0,2],stiffness=k)

def test_all_nodes_reordered_stiffness_priority(device):
    assert_ref(X,device,node_indices=[3,0,2,1],stiffness=[1.,2.,3.,4.])

def test_separation_clears_previous_state(device):
    c=DeviceRigidPlaneContact(4,device=device,**CFG)
    f=c.evaluate(wp.array(X,dtype=wp.vec3d,device=device))
    c.snapshot()
    x=X.copy();x[:,2]=1.
    assert c.evaluate(wp.array(x,dtype=wp.vec3d,device=device)) is f
    a=c.snapshot()
    np.testing.assert_array_equal(a["forces"],np.zeros((4,3)))
    assert a["spring_energy"] == a["active_nodes"] == a["max_penetration"] == 0

def test_switch_sign_and_continuity(device):
    x=np.zeros((3,3));x[:,2]=[-1e-12,0.,1e-12]
    a=assert_ref(x,device,stiffness=1000.)
    np.testing.assert_array_equal(a["active_node_indices"],[0])
    assert a["forces"][0,2] == pytest.approx(1e-9,abs=1e-20)
    assert a["spring_energy"] == pytest.approx(5e-22,abs=1e-30)

def test_energy_negative_gradient(device):
    a=sample(X,device,**CFG)
    h=1e-7
    grad=np.zeros_like(X)
    for i in [0,2,3]:
        for j in range(3):
            xp=X.copy();xm=X.copy();xp[i,j]+=h;xm[i,j]-=h
            grad[i,j]=(sample(xp,device,**CFG)["spring_energy"]-sample(xm,device,**CFG)["spring_energy"])/(2*h)
    np.testing.assert_allclose(-grad,a["forces"],atol=1e-7,rtol=1e-6)

def test_rigid_coordinate_change(device):
    # Nontrivial proper orthogonal matrix; both body and plane transformed.
    axis=np.array([1.,2.,3.]);axis/=np.linalg.norm(axis)
    A=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    R=np.eye(3)+np.sin(.7)*A+(1-np.cos(.7))*(A@A)
    t=np.array([2.,-3.,4.])
    a=sample(X,device,**CFG)
    b=sample(X@R.T+t,device,node_indices=[3,0,2],stiffness=CFG["stiffness"],point=t,normal=R@np.array(CFG["normal"]))
    np.testing.assert_allclose(b["forces"],a["forces"]@R.T,rtol=1e-6,atol=1e-10)
    assert b["spring_energy"] == pytest.approx(a["spring_energy"],rel=1e-6,abs=1e-12)

@pytest.mark.parametrize("kw",[
    {"node_indices":[]},{"node_indices":[0,0]},{"node_indices":[-1]},
    {"node_indices":[4]},{"node_indices":[.5]},{"stiffness":0},
    {"stiffness":np.nan},{"normal":(0,0,0)},{"normal":(0,0,np.inf)},
    {"point":(0,0,np.nan)},{"damping":1},{"friction":.1}])
def test_invalid_static_input(device,kw):
    with pytest.raises(ValueError):DeviceRigidPlaneContact(4,device=device,**kw)

def test_dynamic_nonfinite_and_metadata(device):
    c=DeviceRigidPlaneContact(4,device=device,**CFG)
    with pytest.raises(RuntimeError):c.snapshot()
    with pytest.raises(TypeError):c.evaluate(wp.array(X,dtype=wp.vec3,device=device))
    with pytest.raises(ValueError):c.evaluate(wp.array(X[:2],dtype=wp.vec3d,device=device))
    other="cpu" if device=="cuda:0" else "cuda:0"
    with pytest.raises(ValueError):c.evaluate(wp.array(X,dtype=wp.vec3d,device=other))
    for bad in [np.nan,np.inf,-np.inf]:
        x=X.copy();x[1,0]=bad # also catches an unselected node
        c.evaluate(wp.array(x,dtype=wp.vec3d,device=device))
        with pytest.raises(ValueError,match="non-finite"):c.snapshot()
