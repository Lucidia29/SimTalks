"""Regression gates for the optional consistent-mass no-contact path."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import warp as wp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from verify_consistent_gpu_dynamics import make,mesh,mass_reference,initial,rel,rejection_cases
from simtalks.solid import ConsistentTetSolid
from consistent_dynamics_oracle import exact_mass

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("order",[4,10])
@pytest.mark.parametrize("constraint",["none","face","all"])
def test_projected_mass_matches_independent_dense(device,order,constraint):
    X,c=mesh(order,n=2,jitter=True)
    ids=None if constraint=="none" else (np.arange(len(X)) if constraint=="all" else np.flatnonzero(X[:,0]==0))
    s=ConsistentTetSolid(X,c,E=1e5,nu=.3,rho=1000,device=device,fixed_nodes=ids)
    b=np.random.default_rng(22).normal(size=X.shape);M=mass_reference(s);a=s.solve_mass(b)
    f=~s._fixed_host
    expected=np.zeros_like(b)
    expected[f]=np.linalg.solve(M[np.ix_(f,f)],b[f])
    assert np.linalg.norm(a-expected)<=2e-10*max(np.linalg.norm(expected),1.)
    assert np.all(a[~f]==0)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("order",[4,10])
def test_external_force_observes_both_full_time_states(device,order):
    s=make(order,device);M=mass_reference(s);g=np.tile([0.,0.,-9.81],(s.n_node,1))
    dt=s.stable_dt(.05);seen=[]
    def force(u,t):
        seen.append((t,u.numpy()))
        return M@g
    s.step(dt,force)
    assert len(seen)==2 and [a[0] for a in seen]==[0.,dt]
    np.testing.assert_allclose(seen[1][1],.5*g*dt**2,rtol=1e-11,atol=1e-16)
    np.testing.assert_allclose(s.velocities(),g*dt,rtol=1e-10,atol=1e-13)

@pytest.mark.parametrize("order",[4,10])
def test_restart_portable_cpu_cuda_integer_velocity(order,tmp_path):
    cpu=make(order,"cpu");u,v=initial(cpu);cpu.set_state(u,v)
    h=cpu.stable_dt(.04)
    for scale in [.8,1.,.5]:cpu.step(scale*h)
    checkpoint=tmp_path/"state.npz";cpu.save_checkpoint(checkpoint)
    gpu=make(order,"cuda:0");gpu.load_checkpoint(checkpoint)
    for scale in [1.,.7,.9]:cpu.step(scale*h);gpu.step(scale*h)
    assert cpu.time==gpu.time and cpu.step_count==gpu.step_count
    assert rel(cpu.displacements(),gpu.displacements())<2e-9
    assert rel(cpu.velocities(),gpu.velocities())<2e-9
    with pytest.raises(FileExistsError):cpu.save_checkpoint(checkpoint)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_rejected_steps_and_files_preserve_public_state(device,tmp_path):
    assert len(rejection_cases(device,tmp_path))>=18

@pytest.mark.parametrize("order",[4,10])
def test_reference_mass_integrates_rigid_affine_moments(order):
    X,c=mesh(order);s=make(order);M=mass_reference(s)
    assert np.linalg.eigvalsh(M)[0]>0
    x=X-.5
    np.testing.assert_allclose(x.T@M@x,np.eye(3)*1000/12,rtol=2e-13,atol=1e-12)
    if order==10:
        elemental=exact_mass(1.,1.,2)
        np.testing.assert_allclose(elemental.sum(1),np.r_[np.full(4,-.05),np.full(6,.2)],rtol=1e-13)
        assert np.min(elemental.sum(1))<0

@pytest.mark.parametrize("nu",[0.,.3,.45])
def test_nuclear_norm_second_variation_and_tangent_upper_bound(nu):
    # Independent principal-basis analytic derivative: only skew entries occur.
    rng=np.random.default_rng(210)
    mu=1e5/(2*(1+nu));lam=1e5*nu/((1+nu)*(1-2*nu))
    C=2*mu+3*lam+max(.3*lam-2*mu,0)/.9
    for k in range(12):
        stretch=rng.uniform(.92,1.08,3)
        F=np.diag(stretch);H=rng.normal(size=(3,3));H/=np.linalg.norm(H)
        ds=np.trace(H)
        d2s=sum((H[i,j]-H[j,i])**2/(stretch[i]+stretch[j]) for i in range(3) for j in range(i+1,3))
        tangent=2*mu+lam*ds**2+(lam*(sum(stretch)-3)-2*mu)*d2s
        assert tangent<=C*(1+1e-14)
        def P(A):
            left,values,right=np.linalg.svd(A)
            return 2*mu*A+(lam*(sum(values)-3)-2*mu)*(left@right)
        # Central difference of the analytic first derivative avoids the
        # catastrophic h^-2 cancellation seen in the archived energy FD.
        eps=2e-5
        numeric=np.sum((P(F+eps*H)-P(F-eps*H))*H)/(2*eps)
        assert abs(numeric-tangent)<.05

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_polar_guard_does_not_commit(device):
    s=make(4,device);u,v=initial(s);s.set_state(u,v)
    from simtalks.solid import ConsistentSolveError
    before=(s.displacements().tobytes(),s.velocities().tobytes(),s.time)
    with pytest.raises(ConsistentSolveError,match="polar"):
        s.set_state((s._X_host-.5)*[-.999999,0,0],v)
    assert before==(s.displacements().tobytes(),s.velocities().tobytes(),s.time)

@pytest.mark.parametrize("change",["rho","fixed"])
def test_valid_checksummed_checkpoint_rejects_other_model(change,tmp_path):
    s=make(10);u,v=initial(s);s.set_state(u,v)
    path=tmp_path/"valid.npz";s.save_checkpoint(path)
    other=ConsistentTetSolid(s._X_host,s._conn_host,E=s.E,nu=s.nu,
        rho=s.rho*2 if change=="rho" else s.rho,device="cpu",
        fixed_nodes=[0] if change=="fixed" else None)
    with pytest.raises(ValueError,match="incompatible"):
        other.load_checkpoint(path)
    assert np.all(other.displacements()==0) and other.time==0
