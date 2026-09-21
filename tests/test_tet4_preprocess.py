"""S24 reference preprocessing: physical spectrum and preserved numerical contract."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from tet4_preprocess_oracle import tet4_linear_elastic_reference as oracle
from simtalks.solid.tet4_preprocess import tet4_geometry,element_critical_dt,prepare_tet4_reference
from simtalks.solid.fem_explicit import _tet_grad_volume,_element_critical_dt
from verify_smooth_3d_stress import mesh


@pytest.mark.parametrize("nu",[-.7,0.,.25,.3,.49])
@pytest.mark.parametrize("scale",[.001,1.,1000.])
def test_independent_affine_BCB_and_legacy(nu,scale):
    rng=np.random.default_rng(24001)
    shapes=[]
    for i in range(8):
        A=np.eye(3)+rng.normal(0,.16,(3,3))
        X=np.vstack([np.zeros(3),A])*scale
        X=X@Rotation.from_rotvec([.2,-.8,1.1]).as_matrix().T+scale*np.array([2.,-3.,4.])
        if i%2:X[[0,1]]=X[[1,0]]
        shapes.append(X)
    shapes=np.array(shapes);g,v=tet4_geometry(shapes)
    E=1e7;rho=1000.;mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    dt=element_critical_dt(g,v,lam,mu,rho)
    for i,X in enumerate(shapes):
        ref=oracle(X,E,nu,rho);old_g,old_v=_tet_grad_volume(X)
        np.testing.assert_allclose(g[i],ref["grad_N"],rtol=1e-11,atol=1e-12/scale)
        np.testing.assert_allclose(g[i],old_g,rtol=1e-13,atol=1e-14/scale)
        np.testing.assert_allclose(v[i],ref["volume"],rtol=1e-11,atol=0)
        np.testing.assert_allclose(dt[i],ref["dt"],rtol=1e-11,atol=0)
        np.testing.assert_allclose(dt[i],_element_critical_dt(old_g,old_v,lam,mu,rho),rtol=1e-11,atol=0)
        assert np.count_nonzero(ref["eigvals"]>1e-10*ref["eigvals"][-1])==6


@pytest.mark.parametrize("height",[1e-2,1e-5,1e-8])
def test_resolved_thin_elements(height):
    X=np.array([[0.,0,0],[1.,0,0],[.3,1.,0],[.2,.4,height]])
    g,v=tet4_geometry(X[None]);ref=oracle(X,1e7,.3,1000.)
    dt=element_critical_dt(g,v,1e7*.3/(1.3*.4),1e7/2.6,1000.)
    np.testing.assert_allclose(dt[0],ref["dt"],rtol=1e-11)


@pytest.mark.parametrize("case",["duplicate","coplanar","near_degenerate","nan","inf"])
def test_invalid_geometry_matches_original(case):
    X=np.vstack([np.zeros(3),np.eye(3)])
    if case=="duplicate":X[3]=X[2]
    if case=="coplanar":X[3]=[.2,.3,0]
    if case=="near_degenerate":X[3,2]=.5e-12
    if case=="nan":X[3,2]=np.nan
    if case=="inf":X[3,2]=np.inf
    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError):_tet_grad_volume(X)
        with pytest.raises(ValueError):tet4_geometry(X[None])


@pytest.mark.parametrize("block",[1,127,4096])
def test_block_partition_variable_materials_and_readonly(block):
    X,c,_=mesh(9,True) # 4374 Tets crosses production block boundary
    rng=np.random.default_rng(24002)
    E=rng.uniform(1e6,2e7,len(c));nu=rng.uniform(-.4,.45,len(c));rho=rng.uniform(500,3000,len(c))
    lam=E*nu/((1+nu)*(1-2*nu));mu=E/(2*(1+nu))
    inputs=[a.copy() for a in [X,c,lam,mu,rho]]
    g,v,dt=prepare_tet4_reference(X,c,lam,mu,rho,block_size=block)
    g0,v0=tet4_geometry(X[c])
    np.testing.assert_array_equal(g,g0);np.testing.assert_array_equal(v,v0)
    ds=element_critical_dt(g0,v0,lam,mu,rho)
    np.testing.assert_allclose(dt,ds.min(),rtol=1e-13)
    for a,b in zip([X,c,lam,mu,rho],inputs):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("block",[0,-1,True,1.5])
def test_invalid_block(block):
    X,c,_=mesh(1,False);n=len(c)
    with pytest.raises(ValueError):
        prepare_tet4_reference(X,c,np.ones(n),np.ones(n),np.ones(n),block_size=block)


@pytest.mark.parametrize("nu",[-.4,.3])
def test_assembled_mass_spectral_bound(nu):
    X,c,_=mesh(2,True);nd=3*len(X);K=np.zeros((nd,nd));mass=np.zeros(len(X));dts=[]
    rng=np.random.default_rng(24003)
    for cell in c:
        E=float(rng.uniform(1e6,1e7));rho=float(rng.uniform(500,2000))
        ref=oracle(X[cell],E,nu,rho)
        ix=(3*cell[:,None]+np.arange(3)).ravel();K[np.ix_(ix,ix)]+=ref["K"]
        mass[cell]+=rho*ref["volume"]/4;dts.append(ref["dt"])
    top=eigh(K,np.diag(np.repeat(mass,3)),eigvals_only=True)[-1]
    assert min(dts)<=2/np.sqrt(top)*(1+1e-12)
