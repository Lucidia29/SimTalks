"""S21 reproducible qualification of the optional GPU consistent-mass solver.

Uses an unchanged Gemini blind oracle (order adapter only) and independent
dense mass/SVD evolution. Reports bounded short transients, not impact/contact
or large-model performance qualification.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import warp as wp
from scipy.integrate import solve_ivp

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from simtalks.solid import ConsistentTetSolid,ConsistentSolveError,straight_tet10
from verify_tet4_bending_mechanisms import rect_mesh
import consistent_dynamics_oracle as oracle

def mesh(order,n=1,jitter=False):
    X,c=rect_mesh((n,n,n),jitter=jitter)
    if order==10:X,c=straight_tet10(X,c)
    return X,c

def make(order,device="cpu",n=1,jitter=False,nu=.3,fixed=False,**kwargs):
    X,c=mesh(order,n,jitter)
    ids=np.flatnonzero(X[:,0]==0) if fixed else None
    return ConsistentTetSolid(X,c,E=1e5,nu=nu,rho=1000.,device=device,fixed_nodes=ids,**kwargs)

def mass_reference(s):
    # Independent barycentric moments, not the worker's quadrature matrix.
    M=np.zeros((s.n_node,s.n_node))
    for e,c in enumerate(s._conn_host):
        verts=s._X_host[c[:4]]
        vol=np.linalg.det((verts[1:]-verts[0]).T)/6
        M[np.ix_(c,c)]+=oracle.exact_mass(vol,s.rho,1 if s.order==4 else 2)
    return M

def response_reference(s,u):
    return oracle.response(u,s._conn_host,s._grad_host,s._weights_host,s.lam,s.mu)

def rel(a,b,floor=1e-25):
    return float(np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b),floor))

def state_error(a,b):
    return max(rel(a[0],b[0]),rel(a[1],b[1]))

def rotation():
    axis=np.array([1.,-2.,1.]);axis/=np.linalg.norm(axis)
    x,y,z=axis
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(2.3)*K+(1-np.cos(2.3))*(K@K)

def initial(s):
    x=s._X_host-.5
    # Nonuniform strain plus free rotation and translation.
    u=.001*np.column_stack((x[:,0]+.3*x[:,1]*x[:,2],
          -.4*x[:,1]+.2*x[:,0]**2,.5*x[:,2]+.2*x[:,0]*x[:,1]))
    v=np.cross(np.array([.04,-.03,.05]),x)+np.array([.03,-.02,.01])
    u[s._fixed_host]=0;v[s._fixed_host]=0
    return u,v

def check_static(s):
    M=mass_reference(s);rng=np.random.default_rng(21021)
    z=rng.normal(size=(s.n_node,3));action=s.mass_action(z).numpy()
    ma=rel(action,M@z);assert ma<=2e-12,ma
    acceleration=s.solve_mass(z);free=~s._fixed_host
    golden=np.zeros_like(z);golden[free]=np.linalg.solve(M[np.ix_(free,free)],z[free])
    ae=rel(acceleration,golden)
    residual=rel((M@acceleration)[free],z[free])
    assert ae<=2e-10,ae
    assert residual<=1e-11,residual

    # An arbitrary rigid velocity on the exact unit cube: M=1000,I=M/6*I3.
    omega=np.array([.4,-.3,.5]);translation=np.array([.7,-.2,.1])
    v=np.cross(omega,s._X_host-.5)+translation
    s.set_state(np.zeros_like(v),v)
    obs=s.observe(about=np.full(3,.5));invariants=oracle.invariants(s._X_host-.5,np.zeros_like(v),v,M)
    T=500*np.dot(translation,translation)+(1000/12)*np.dot(omega,omega)
    te=abs(obs["kinetic_energy"]-T)/T
    le=rel(obs["angular_momentum"],(1000/6)*omega)
    pe=rel(obs["linear_momentum"],1000*translation)
    assert max(te,le,pe)<=2e-11,(te,le,pe)
    assert rel(obs["angular_momentum"],invariants["angular_momentum"])<=2e-11
    # Left rigid rotation of a genuinely strained affine map.
    H=np.array([[.01,.004,-.002],[.004,-.007,.001],[-.002,.001,.005]])
    F=rotation()@(np.eye(3)+H)
    u=(s._X_host-.5)@(F-np.eye(3)).T
    s.set_state(u,np.zeros_like(u))
    ref=response_reference(s,u)
    stress=rel(s.element_stresses(),ref["sigma"])
    force=rel(s.internal_force(),ref["internal_force"])
    energy=abs(s.observe()["strain_energy"]-ref["energy"])/ref["energy"]
    assert max(stress,force,energy)<=2e-9,(stress,force,energy)
    assert np.max(abs(ref["F"]-F))<1e-13
    # Nonaffine virtual work: independent finite difference of SVD energy.
    u0,v0=initial(s);s.set_state(u0,v0)
    direction=rng.normal(size=u0.shape);direction/=np.linalg.norm(direction)
    eps=1e-6
    numerical=(response_reference(s,u0+eps*direction)["energy"]-response_reference(s,u0-eps*direction)["energy"])/(2*eps)
    virtual=float(np.sum(s.internal_force()*direction))
    virtual_error=abs(numerical-virtual)/max(abs(virtual),1.)
    assert virtual_error<2e-7,virtual_error
    return dict(mass_action=ma,acceleration=ae,true_residual=residual,
        rigid_kinetic=te,rigid_angular=le,rigid_linear=pe,
        stress=stress,force=force,strain_energy=energy,virtual_work=virtual_error,
        pcg=s.last_mass_solve,dtcrit=s.stable_dt(1.))

def trajectory(s,steps=80,fixed=False,checkpoint_dir=None):
    M=mass_reference(s);u,v=initial(s);s.set_state(u,v)
    ug,vg=u.copy(),v.copy();tg=0.
    # Predetermined nonuniform sequence independent of state.
    hs=s.stable_dt(.075)*np.resize([.6,1.,.8,.7,1.,.9],steps)
    initial_obs=s.observe(about=np.zeros(3));max_energy=maxP=maxL=0.
    residual=0.;max_orbit=0.;resumed=None
    for k,h in enumerate(hs):
        s.step(h)
        ug,vg,tg=oracle.velocity_verlet(ug,vg,tg,h,M,
            lambda a,t:-response_reference(s,a)["internal_force"],s._fixed_host)
        max_orbit=max(max_orbit,state_error((s.displacements(),s.velocities()),(ug,vg)))
        residual=max(residual,*[x["true_relative_residual"] for x in s.last_step_solves])
        obs=s.observe(about=np.zeros(3))
        max_energy=max(max_energy,abs(obs["total_energy"]-initial_obs["total_energy"])/initial_obs["total_energy"])
        maxP=max(maxP,rel(obs["linear_momentum"],initial_obs["linear_momentum"]))
        maxL=max(maxL,rel(obs["angular_momentum"],initial_obs["angular_momentum"]))
        if checkpoint_dir is not None and k==steps//2-1:
            path=Path(checkpoint_dir)/"restart.npz";s.save_checkpoint(path)
            resumed=ConsistentTetSolid(s._X_host,s._conn_host,E=s.E,nu=s.nu,rho=s.rho,
                device=s.device,fixed_nodes=np.flatnonzero(s._fixed_host))
            resumed.load_checkpoint(path)
        elif resumed is not None:
            resumed.step(h)
    restart=0.
    if resumed is not None:
        restart=state_error((resumed.displacements(),resumed.velocities()),(s.displacements(),s.velocities()))
        assert resumed.time==s.time and resumed.step_count==s.step_count
        assert restart<=2e-10,restart
    assert max_orbit<=2e-8,max_orbit
    assert residual<=1e-11,residual
    assert max_energy<=.002,max_energy
    if not fixed:
        assert max(maxP,maxL)<=2e-8,(maxP,maxL)
    return dict(steps=steps,time=s.time,energy_max_drift=max_energy,
        linear_momentum_max_drift=maxP,angular_momentum_max_drift=maxL,
        momenta_gate=not fixed,orbit_max_error=max_orbit,true_residual=residual,
        restart_error=restart,checkpoint_tested=resumed is not None,
        state=(s.displacements(),s.velocities()))

def gravity(s,path):
    M=mass_reference(s);g=np.tile([.3,-.5,-9.81],(s.n_node,1))
    force=M@g;v0=np.tile([.05,-.02,.01],(s.n_node,1));u0=np.zeros_like(v0)
    s.set_state(u0,v0);hs=s.stable_dt(.1)*np.resize([1.,.5,.7,.9],20)
    for h in hs[:8]:s.step(h,force)
    s.save_checkpoint(path)
    other=ConsistentTetSolid(s._X_host,s._conn_host,E=s.E,nu=s.nu,rho=s.rho,device=s.device)
    other.load_checkpoint(path)
    for h in hs[8:]:s.step(h,force);other.step(h,force)
    exactu=v0*s.time+.5*g*s.time**2;exactv=v0+g*s.time
    err=state_error((s.displacements(),s.velocities()),(exactu,exactv))
    restart=state_error((s.displacements(),s.velocities()),(other.displacements(),other.velocities()))
    assert err<=2e-9,err
    assert restart<=2e-10,restart
    return dict(analytic_error=err,restart_error=restart,time=s.time)

def convergence(s):
    M=mass_reference(s);u,v=initial(s);N=s.n_node
    total=2*s.stable_dt(1.)
    def rhs(t,y):
        uu=y[:3*N].reshape(N,3);vv=y[3*N:].reshape(N,3)
        f=-response_reference(s,uu)["internal_force"]
        aa=np.linalg.solve(M,f)
        return np.r_[vv.ravel(),aa.ravel()]
    ref=solve_ivp(rhs,(0,total),np.r_[u.ravel(),v.ravel()],
        method="DOP853",rtol=2e-12,atol=1e-14)
    assert ref.success
    target=(ref.y[:3*N,-1].reshape(N,3),ref.y[3*N:,-1].reshape(N,3))
    errors=[]
    for n in [24,48,96]:
        s.set_state(u,v)
        for _ in range(n):s.step(total/n)
        errors.append(state_error((s.displacements(),s.velocities()),target))
    rates=np.log2(np.asarray(errors[:-1])/errors[1:])
    assert min(rates)>=1.8,(errors,rates)
    return dict(steps=[24,48,96],state_errors=errors,orders=rates.tolist(),reference_nfev=ref.nfev,time=total)

def rejection_cases(device,path):
    # Every rejected state/step/checkpoint is checked for byte-identical public state.
    results=[]
    def reject(name,s,fn):
        before=(s.displacements().tobytes(),s.velocities().tobytes(),s.time,s.step_count)
        try:fn()
        except (ValueError,ConsistentSolveError,KeyError):pass
        else:raise AssertionError("not rejected: "+name)
        after=(s.displacements().tobytes(),s.velocities().tobytes(),s.time,s.step_count)
        assert before==after,name
        results.append(name)
    s=make(10,device,n=2,jitter=True);u,v=initial(s);s.set_state(u,v)
    reject("dt_above_bound",s,lambda:s.step(s.stable_dt(1.)*1.01))
    reject("nonfinite_dt",s,lambda:s.step(float("nan")))
    reject("stretch_envelope",s,lambda:s.set_state(.12*(s._X_host-.5),v))
    reject("negative_jacobian",s,lambda:s.set_state((s._X_host-.5)*[-2,0,0],v))
    reject("nonfinite_velocity",s,lambda:s.set_state(u,v*np.nan))
    reject("force_at_end",s,lambda:s.step(s.stable_dt(.05),
        lambda uu,t: np.full_like(u,np.nan) if t>0 else np.zeros_like(u)))
    # Huge finite trial translation still leaves F benign; explicit finite state check matters.
    reject("trial_stretch_rollback",s,lambda:s.step(s.stable_dt(.05),1e16*(s._X_host-.5)))
    difficult=make(10,device,n=2,jitter=True,pcg_maxiter=1)
    difficult.set_state(u,v)
    reject("pcg_nonconvergence",difficult,lambda:difficult.step(difficult.stable_dt(.05)))
    constrained=make(10,device,n=2,jitter=True,fixed=True)
    reject("nonzero_fixed_state",constrained,lambda:constrained.set_state(u,v))
    file=Path(path)/"valid.npz";s.save_checkpoint(file)
    with np.load(file,allow_pickle=False) as data:
        savedu=data["u"];savedv=data["v"];meta=json.loads(str(data["metadata"].item()))
    cases=[("wrong_layer",{"velocity_layer":"half"}),("wrong_model",{"signature":"wrong"}),
           ("wrong_version",{"version":99}),("negative_time",{"time":-1}),
           ("bad_checksum",{"state_sha256":"broken"}),
           ("tampered_positive_time",{"time":1.}),("tampered_step_count",{"step_count":5})]
    for name,changes in cases:
        target=Path(path)/(name+".npz")
        np.savez_compressed(target,u=savedu,v=savedv,metadata=json.dumps(dict(meta,**changes)))
        reject(name,s,lambda:s.load_checkpoint(target))
    # Constructor-only invalid geometry is not allowed to produce any solver.
    X,c=mesh(10,1)
    geometries=[]
    curved=X.copy();curved[-1]+=[.01,0,0];geometries.append(("curved_reference",curved,c))
    flipped=c.copy();flipped[:,[0,1]]=flipped[:,[1,0]];geometries.append(("inverted_reference",X,flipped))
    repeat=c.copy();repeat[0,1]=repeat[0,0];geometries.append(("repeated_node",X,repeat))
    geometries.append(("duplicate_element",X,np.r_[c,c[:1]]))
    for name,xx,cc in geometries:
        try:ConsistentTetSolid(xx,cc,E=1e5,nu=.3,rho=1000,device=device)
        except ValueError:results.append(name)
        else:raise AssertionError(name)
    return results

def memory_probe(device,n):
    t0=time.perf_counter();s=make(10,device,n=n,jitter=True)
    seconds=time.perf_counter()-t0
    arrays={key:int(value.size*wp.types.type_size_in_bytes(value.dtype))
        for key,value in vars(s).items() if isinstance(value,wp.array)}
    stored=sum(arrays.values())
    rng=np.random.default_rng(213);rhs=rng.normal(size=(s.n_node,3))
    a=s.solve_mass(rhs);stats=s.last_mass_solve.copy()
    returned=s.mass_action(a).numpy();res=rel(returned,rhs)
    assert res<=1e-11,res
    before=sum(int(v.size*wp.types.type_size_in_bytes(v.dtype)) for v in vars(s).values() if isinstance(v,wp.array))
    s.step(s.stable_dt(.05))
    after=sum(int(v.size*wp.types.type_size_in_bytes(v.dtype)) for v in vars(s).values() if isinstance(v,wp.array))
    assert before==after
    return dict(nodes=s.n_node,elements=s.n_elem,stored_device_array_bytes=stored,
        dense_scalar_mass_bytes=8*s.n_node**2,preprocess_seconds=seconds,
        stored_array_bytes_unchanged_after_step=before==after,true_residual=res,pcg=stats)

def jsonable(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj).__name__)

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rows=[];states={};start=time.perf_counter()
    def record(category,metrics,**label):
        row=dict(category=category,**label,**metrics);rows.append(row)
        with (out/"rows.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,default=jsonable)+"\n")
        print(category,label,"PASS",flush=True)
    for device in ["cpu","cuda:0"]:
        for order in [4,10]:
            for jitter in [False,True]:
                for nu in [0.,.3,.45]:
                    record("mass_stress",check_static(make(order,device,n=2,jitter=jitter,nu=nu)),
                        device=device,order=order,jitter=jitter,nu=nu)
            path=out/(device.replace(":","")+f"_tet{order}");path.mkdir()
            record("gravity",gravity(make(order,device,n=2,jitter=True),path/"gravity.npz"),device=device,order=order)
            for fixed in [False,True]:
                s=make(order,device,n=2,jitter=True,fixed=fixed)
                folder=path/("fixed" if fixed else "free");folder.mkdir()
                result=trajectory(s,steps=80,fixed=fixed,checkpoint_dir=folder)
                state=result.pop("state")
                record("dynamics",result,device=device,order=order,fixed=fixed)
                if device=="cpu":states[(order,fixed)]=state
                else:
                    error=state_error(state,states[(order,fixed)])
                    assert error<=2e-9,error
                    record("cpu_cuda",dict(state_error=error),order=order,fixed=fixed)
                np.savez_compressed(folder/"final_state.npz",u=state[0],v=state[1])
            record("time_refinement",convergence(make(order,device)),device=device,order=order)
        folder=out/(device.replace(":","")+"_rejections");folder.mkdir()
        record("rejection",dict(passed=rejection_cases(device,folder)),device=device)
    for n in [2,4,8]:record("memory",memory_probe("cuda:0",n),device="cuda:0",cells=n)
    result=dict(gate="PASS_S21_BOUNDED_NO_CONTACT",rows=len(rows),seconds=time.perf_counter()-start,
        scope="FP64 Tet4/Tet10 homogeneous straight mesh, no contact, short transients",
        metrics=rows)
    (out/"summary.json").write_text(json.dumps(result,indent=2,default=jsonable),encoding="utf-8")
    print(result["gate"],result["seconds"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",required=True)
    run(parser.parse_args().output)
