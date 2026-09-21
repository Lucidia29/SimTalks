"""S13: independent mass integrals, refinement and diagonal-mass CFL contract."""
import itertools
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational import ResidentCorotationalStepper
from simtalks.solid.mass_discretization import (
    mass_properties, row_lumped_mass, consistent_kinetic_energy,
    refine_tet4_once, refine_for_mass_accuracy, MassResolutionError)
from scripts.verify_mass_inertia import quadrature_properties, stiffness, BARY
from scripts.verify_resident_rotation_stress import mesh, geometry, Q

X = np.array([[0.,0,0],[.014,.002,-.001],[.003,.011,.001],[-.001,.004,.009]])
C = np.array([[0,1,2,3]])

@pytest.fixture(params=["cpu","cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    return request.param

def solid(device,precision="float64",box=False):
    x,c=mesh(1) if box else (X,C)
    return FemSolid(x,c,E=1e6,nu=.25,rho=1000.,device=device,
        mass_precision=precision,kinematics="corotational")

@pytest.mark.parametrize("perm",list(itertools.permutations(range(4))))
def test_tet_quadrature_inertia_and_unique_vertex_mass(perm):
    c=np.array([perm]);rho=1273.
    p=mass_properties(X,c,rho);M,com,I=quadrature_properties(X,c,rho)
    np.testing.assert_allclose(p["continuum_inertia_kg_m2"],I,rtol=3e-11,atol=1e-22)
    np.testing.assert_allclose(p["nodal_inertia_kg_m2"],5*I,rtol=3e-11,atol=1e-22)
    assert p["directional_inertia_relative_error"]==pytest.approx(4.,rel=3e-11)
    # Zeroth and first moments uniquely fix all four vertex masses.
    weights=np.linalg.solve(np.vstack([np.ones(4),X.T]),np.r_[M,M*com])
    np.testing.assert_allclose(weights,np.full(4,M/4),rtol=3e-11)
    refined=refine_tet4_once(X,c,rho)
    canonical=refine_tet4_once(X,C,rho)
    np.testing.assert_array_equal(refined[1],canonical[1])

@pytest.mark.parametrize("offset",[np.zeros(3),np.array([10000.,-20000.,30000.])])
def test_translation_rotation_and_affine_energy(offset):
    p=mass_properties(X,C,1273.)
    x=X@Q.T+offset
    q=mass_properties(x,C,1273.)
    tol=1e-7 if np.any(offset) else 3e-11
    np.testing.assert_allclose(q["continuum_inertia_kg_m2"],Q@p["continuum_inertia_kg_m2"]@Q.T,rtol=tol,atol=1e-21)
    np.testing.assert_allclose(q["nodal_com_m"],p["nodal_com_m"]@Q.T+offset,atol=1e-10,rtol=0)
    rng=np.random.default_rng(103);v=X@rng.normal(size=(3,3))+rng.normal(size=3)
    _,vol=geometry(X,C)
    qv=np.einsum("qa,eai->eqi",BARY,v[C])
    exact=.5*1273*vol[0]*np.mean(np.sum(qv*qv,axis=-1))
    assert consistent_kinetic_energy(X,C,1273,v)==pytest.approx(exact,rel=3e-11)

def test_actual_hole_and_heterogeneous_domain():
    x,c=mesh(2);c=c[:-1];rho=np.linspace(700.,1900.,len(c))
    p=mass_properties(x,c,rho);M,com,I=quadrature_properties(x,c,rho)
    assert p["continuum_mass_kg"]==pytest.approx(M,rel=3e-11)
    np.testing.assert_allclose(p["continuum_com_m"],com,rtol=3e-11)
    np.testing.assert_allclose(p["continuum_inertia_kg_m2"],I,rtol=3e-11)
    assert mass_properties(x,c,1000.)["continuum_mass_kg"]==pytest.approx(.0026*47/48,rel=3e-11)
    assert np.linalg.eigvalsh(p["nodal_inertia_kg_m2"]-I).min()>0

def test_refinement_preserves_cells_material_and_conforming_boundary():
    x,c=mesh(2);rho=np.linspace(700.,1900.,len(c))
    xn,cn,rn,parent,edges=refine_tet4_once(x,c,rho)
    _,v=geometry(x,c);_,vn=geometry(xn,cn)
    np.testing.assert_allclose(vn,v[parent]/8,rtol=3e-12)
    assert np.linalg.det(xn[cn[:,1:]]-xn[cn[:,:1]]).min()>0
    np.testing.assert_array_equal(rn,rho[parent])
    np.testing.assert_array_equal(xn[:len(x)],x)
    np.testing.assert_array_equal(xn[len(x):],x[edges].mean(axis=1))
    assert len(np.unique(edges,axis=0))==len(edges)
    faces=np.sort(cn[:,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3),axis=1)
    unique,counts=np.unique(faces,axis=0,return_counts=True)
    assert counts.max()==2
    boundary=xn[unique[counts==1]]
    # Every exterior child face lies on an original box boundary.
    lo=x.min(axis=0);hi=x.max(axis=0)
    on_surface=np.any(np.all(np.isclose(boundary,lo,atol=1e-14),axis=1)|
                      np.all(np.isclose(boundary,hi,atol=1e-14),axis=1),axis=1)
    assert on_surface.all()
    a,b=mass_properties(x,c,rho),mass_properties(xn,cn,rn)
    np.testing.assert_allclose(a["continuum_inertia_kg_m2"],b["continuum_inertia_kg_m2"],rtol=3e-11)
    assert b["directional_inertia_relative_error"]<a["directional_inertia_relative_error"]

def test_resolution_all_axes_budget_and_field_inheritance():
    x,c=mesh(2);rho=np.linspace(700.,1900.,len(c))
    r=refine_for_mass_accuracy(x,c,rho,inertia_rtol=.05,max_levels=2)
    assert r.history[-1]["directional_inertia_relative_error"]<=.05
    field=x@np.array([[1.,2.],[3.,-2.],[.5,.1]])+np.array([5.,-2.])
    want=r.nodes@np.array([[1.,2.],[3.,-2.],[.5,.1]])+np.array([5.,-2.])
    np.testing.assert_allclose(r.prolongate(field),want,rtol=3e-11)
    np.testing.assert_array_equal(r.inherit_element_values(rho),r.density)
    np.testing.assert_array_equal(r.inherit_element_values(np.arange(len(c))),r.element_parent)
    assert np.all(r.inherit_element_values(.25)==.25)
    for budget in [dict(max_levels=0),dict(max_elements=48)]:
        with pytest.raises(MassResolutionError) as exc:
            refine_for_mass_accuracy(x,c,rho,**budget)
        assert len(exc.value.history)==1 and exc.value.history[-1]["directional_inertia_relative_error"]>.01
    with pytest.raises(ValueError):r.prolongate(field[:-1])
    with pytest.raises(ValueError):r.inherit_element_values(rho[:-1])

@pytest.mark.parametrize("kind",["duplicate","orphan","repeated","zero_volume","bad_density","bad_index","float_index"])
def test_invalid_mesh_rejected(kind):
    x=X.copy();c=C.copy();rho=1000.
    if kind=="duplicate":c=np.vstack([c,c])
    elif kind=="orphan":x=np.vstack([x,[2.,2.,2.]])
    elif kind=="repeated":c[0,3]=2
    elif kind=="zero_volume":x[3]=x[2]
    elif kind=="bad_density":rho=[-1.]
    elif kind=="bad_index":c[0,3]=4
    elif kind=="float_index":c=c.astype(float)
    with pytest.raises(ValueError):mass_properties(x,c,rho)

@pytest.mark.parametrize("kwargs",[dict(inertia_rtol=0),dict(inertia_rtol=np.nan),
    dict(inertia_rtol=1),dict(max_levels=True),dict(max_levels=11),
    dict(max_elements=0),dict(max_elements=2.5)])
def test_invalid_resolution_budget(kwargs):
    with pytest.raises(ValueError):refine_for_mass_accuracy(X,C,1000.,**kwargs)

def test_nonmanifold_faces_rejected():
    x=np.vstack([X,X[3]+[0,0,.02],X[3]-[0,0,.02]])
    c=np.array([[0,1,2,3],[0,1,2,4],[0,1,2,5]])
    with pytest.raises(ValueError,match="nonmanifold"):refine_tet4_once(x,c,1000.)
    with pytest.raises(ValueError,match="nonmanifold"):refine_for_mass_accuracy(x,c,1000.)

@pytest.mark.parametrize("precision",["float32","float64"])
def test_custom_mass_cfl_actual_reciprocal_spectrum_and_repeated_updates(device,precision):
    s=solid(device,precision,box=True)
    ref=s._reference_lumped_mass_host.copy();dt0=s._reference_dt_crit
    K=stiffness(s._X_host,s._conn_host,1e6,.25)
    rng=np.random.default_rng(441)
    factors=[np.full(len(ref),v) for v in [1.,.01,4.,.25,1.]]
    factors += [10**rng.uniform(-2,2,len(ref)) for _ in range(8)]
    for factor in factors:
        s.set_lumped_mass(ref*factor)
        actual=s.m_inv.numpy().astype(float)
        want=dt0*np.sqrt(np.min((1/actual)/ref))
        assert s.stable_dt(1.)==pytest.approx(want,rel=3e-12)
        d=np.sqrt(np.repeat(actual,3))
        critical=2/np.sqrt(np.linalg.eigvalsh(d[:,None]*K*d[None,:])[-1])
        assert s.stable_dt(1.)<=critical*(1+1e-10)
        if precision=="float64" and np.all(factor==factor[0]):
            assert s.stable_dt(1.)==pytest.approx(dt0*np.sqrt(factor[0]),rel=3e-12)

@pytest.mark.parametrize("precision,bad",[("float32",1e-50),("float32",1e50),
    ("float64",1e-320),("float64",np.inf),("float64",-1.)])
def test_mass_encoding_failure_is_transactional(device,precision,bad):
    s=solid(device,precision)
    m,inv,dt=s.m_node,s.m_inv,s.stable_dt()
    m0,inv0=m.numpy(),inv.numpy()
    with pytest.raises(ValueError):s.set_lumped_mass(np.full(s.n_node,bad))
    assert s.m_node is m and s.m_inv is inv and s.stable_dt()==dt
    np.testing.assert_array_equal(m.numpy(),m0)
    np.testing.assert_array_equal(inv.numpy(),inv0)

@pytest.mark.parametrize("precision",["float32","float64"])
def test_resident_ownership_forbids_mass_rebinding(device,precision):
    s=solid(device);m=s.m_node.numpy().copy()
    r=ResidentCorotationalStepper(s,velocity_precision=precision)
    with pytest.raises(RuntimeError,match="ownership|consumed"):s.set_lumped_mass(m)
    # Reference-domain audit remains a read-only supported operation.
    before=r.mass_properties()
    r.step(1e-8)
    after=r.mass_properties()
    np.testing.assert_array_equal(before["nodal_inertia_kg_m2"],after["nodal_inertia_kg_m2"])

def test_custom_mass_restart_restores_cfl_and_exact_future(device,tmp_path):
    s=solid(device);s.set_lumped_mass(s.m_node.numpy()*np.array([.01,.03,.07,.02]))
    expected=s.stable_dt(.8)
    u=np.zeros_like(X);u[1,0]=1e-7;s.set_displacement(u)
    a=ResidentCorotationalStepper(s);a.step(expected*.1)
    path=tmp_path/"custom.npz";a.save_checkpoint(path)
    b=ResidentCorotationalStepper.load_checkpoint(path,device=device)
    assert b.solid._dt_crit==a.solid._dt_crit
    assert b.solid._dt_crit*.8==expected
    np.testing.assert_array_equal(a.solid.m_inv.numpy(),b.solid.m_inv.numpy())
    for h in [expected*.1,expected*.07,expected*.13]:
        a.step(h);b.step(h)
    for name in ["u","x","v"]:
        np.testing.assert_array_equal(getattr(a.solid,name).numpy(),getattr(b.solid,name).numpy())
    assert a.time_state()==b.time_state()

def test_repaired_cfl_prevents_reproduced_linear_instability(device):
    x=np.array([[0.,0,0],[.02,0,0],[0,.013,0],[0,0,.01]])
    s=FemSolid(x,C,E=1e6,nu=.25,rho=1000.,device=device,mass_precision="float64")
    old=s.stable_dt(.8);s.set_lumped_mass(s.m_node.numpy()*.01)
    new=s.stable_dt(.8)
    assert old/new==pytest.approx(10.,rel=3e-12)
    d=np.sqrt(np.repeat(s.m_inv.numpy(),3))
    eigen,vectors=np.linalg.eigh(d[:,None]*stiffness(x,C,1e6,.25)*d[None,:])
    critical=2/np.sqrt(eigen[-1])
    assert old/critical==pytest.approx(8.,rel=1e-10)
    shape=(d*vectors[:,-1]).reshape(-1,3);shape*=1e-9/np.max(abs(shape))
    s.set_displacement(shape)
    amplitudes=[float(np.linalg.norm(shape))]
    for _ in range(100):
        s.step(new);amplitudes.append(float(np.linalg.norm(s.u.numpy())))
    assert max(amplitudes)<2*np.linalg.norm(shape)
