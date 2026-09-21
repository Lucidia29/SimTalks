"""S34 spectral admission regression, independently defined affine states."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid._hex27_gll import Hex27,stretch_certified

@pytest.fixture(params=['cpu','cuda:0'])
def device(request):
    if request.param.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    return request.param

@wp.kernel
def classify(stretch:wp.array(dtype=wp.mat33d),result:wp.array(dtype=wp.int32)):
    i=wp.tid();result[i]=0
    if stretch_certified(stretch[i]):result[i]=1

def test_rotated_spectra_match_independent_eigen_oracle(device):
    rng=np.random.default_rng(3418)
    values=rng.uniform(.85,1.15,(4000,3))
    values[:2000]=rng.uniform(.900001,1.099999,(2000,3))
    Q,_=np.linalg.qr(rng.normal(size=(len(values),3,3)))
    U=np.einsum('nij,nj,nkj->nik',Q,values,Q)
    eig=np.linalg.eigvalsh(U)
    expected=(eig.min(axis=1)>.9)&(eig.max(axis=1)<1.1)
    out=wp.zeros(len(U),dtype=wp.int32,device=device)
    wp.launch(classify,len(U),inputs=[wp.array(U,dtype=wp.mat33d,device=device),out],device=device)
    np.testing.assert_array_equal(out.numpy().astype(bool),expected)

@pytest.mark.parametrize('angle',[0.,.43,1.72])
def test_admissible_oblique_stretch_has_correct_energy_and_stress(device,angle):
    # Independently supplied Gemini blind example: eigenvalues .91,1,1.09,
    # but the legacy third Gershgorin interval starts at .85.
    U=np.array([[1.015,.015,.060],[.015,1.015,.060],[.060,.060,.970]])
    R=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    F=R@U;s=Hex27([1,1,1],lengths=[1,1,1],device=device)
    s.initialize(s.nodes@(F-np.eye(3)).T,np.zeros_like(s.nodes),1e-6)
    eps=U-np.eye(3)
    energy=s.mu*np.sum(eps*eps)+s.lam/2*np.trace(eps)**2
    np.testing.assert_allclose(s.energy_q.numpy().sum(),energy,rtol=3e-13)
    oracle=R@(2*s.mu*eps+s.lam*np.trace(eps)*np.eye(3))@F.T/np.linalg.det(F)
    actual,J=s.sample(s.make_sampler([0],[[.21,-.34,.57]]))
    np.testing.assert_allclose(actual[0],oracle,rtol=2e-12,atol=1e-8)
    np.testing.assert_allclose(J[0],np.linalg.det(F),rtol=2e-14)

@pytest.mark.parametrize('stretch',[.89999,1.10001,.9,1.1,0.,-1.])
def test_real_violation_and_ambiguous_boundary_remain_rejected(device,stretch):
    s=Hex27([1,1,1],lengths=[1,1,1],device=device)
    F=np.diag([stretch,1.,1.])
    with pytest.raises(RuntimeError,match='rejected constitutive'):
        s.initialize(s.nodes@(F-np.eye(3)).T,np.zeros_like(s.nodes),1e-6)

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_stretch_never_certifies(device,bad):
    U=np.eye(3);U[1,2]=U[2,1]=bad
    out=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(classify,1,inputs=[wp.array(U[None],dtype=wp.mat33d,device=device),out],device=device)
    assert out.numpy()[0]==0
