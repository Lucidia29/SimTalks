"""S12 independent synthetic oracles and bounded validation experiments.

No commercial binary/source input. The reference uses NumPy SVD and face
tractions, independently of the resident Newton polar and nodal force gather.
Run with --out pointing to a NEW evidence directory.
"""
from pathlib import Path
import argparse,json,math,sys,time
import numpy as np
import warp as wp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational import ResidentCorotationalStepper

LENGTHS=np.array([.02,.013,.01])
AMPLITUDES=np.array([1.e-6,-.7e-6,.5e-6])

def rotation(axis,angle):
    a=np.asarray(axis,float);a=a/np.linalg.norm(a)
    K=np.array([[0.,-a[2],a[1]],[a[2],0.,-a[0]],[-a[1],a[0],0.]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)

Q=rotation([1.,2.,-1.],1.23)@rotation([-.5,1.,2.],.83)

def mesh(n,lengths=LENGTHS):
    iz,iy,ix=np.indices((n+1,n+1,n+1))
    X=np.column_stack((ix.ravel(),iy.ravel(),iz.ravel()))*(np.asarray(lengths)/n)
    iz,iy,ix=np.indices((n,n,n))
    corner=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    grid=np.column_stack((ix.ravel(),iy.ravel(),iz.ravel()))[:,None,:]+corner
    ids=grid[:,:,0]+(n+1)*grid[:,:,1]+(n+1)**2*grid[:,:,2]
    split=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    return X,ids[:,split].reshape(-1,4)

def geometry(X,conn):
    xe=np.asarray(X)[conn]
    matrix=np.concatenate([np.ones((len(conn),4,1)),xe],axis=2)
    gradients=np.linalg.inv(matrix)[:,1:,:].transpose(0,2,1)
    volumes=abs(np.linalg.det(xe[:,1:]-xe[:,:1]))/6
    return gradients,volumes

def reference(X,conn,u,lam,mu,volumes=None):
    grad,vol=geometry(X,conn)
    if volumes is not None:vol=np.asarray(volumes)
    # Differences suppress irrelevant absolute translation.
    du=u[conn]-u[conn[:,0]][:,None,:]
    F=np.eye(3)+np.einsum("eai,eaj->eij",du,grad)
    left,d,right=np.linalg.svd(F)
    R=left@right
    U=right.transpose(0,2,1)@(d[:,:,None]*right)
    eps=U-np.eye(3)
    T=np.asarray(lam)[:,None,None]*np.trace(eps,axis1=1,axis2=2)[:,None,None]*np.eye(3)+2*np.asarray(mu)[:,None,None]*eps
    P=R@T;J=np.linalg.det(F)
    sigma=P@F.transpose(0,2,1)/J[:,None,None]
    energy=.5*vol*np.einsum("eij,eij->e",T,eps)
    # Integrate constant PK1 traction over each reference triangle, share
    # equally among its three nodes. This is independent of V*P*grad_N gather.
    force=np.zeros_like(X,dtype=float)
    for e,c in enumerate(conn):
        xe=X[c]
        for opposite in range(4):
            local=[j for j in range(4) if j!=opposite]
            face=xe[local]
            area=.5*np.cross(face[1]-face[0],face[2]-face[0])
            if np.dot(area,xe[opposite]-face[0])>0:area=-area
            np.add.at(force,c[local],(P[e]@area)/3)
    return dict(deformation_gradient=F,rotation=R,corotated_strain=eps,
                first_piola_pa=P,cauchy_stress_pa=sigma,jacobian=J,
                strain_energy_j=energy,force=force,reference_volume_m3=vol)

def solid(X,conn,device,E=1e7,nu=.25,rho=1000.):
    return FemSolid(X,conn,E=E,nu=nu,rho=rho,kinematics="corotational",
                    mass_precision="float64",global_damping=0.,device=device)

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))

def affine_checks(device):
    X,conn=mesh(2);X=X@np.array([[1,.11,.03],[0,1,.08],[0,0,1.]]).T
    V=rotation([2,1,-3],.71)
    U=V@np.diag([1.001,.9993,1.0002])@V.T
    rotations=[np.eye(3),Q,rotation([1,2,3],np.pi),rotation([-2,1,.1],np.pi-1e-8),
               rotation([1,0,0],2.2)@rotation([0,1,0],-1.9)@rotation([0,0,1],.7)]
    rows=[];base=None
    for kind,stretch in [("pure",np.eye(3)),("strained",U)]:
        for k,R in enumerate(rotations):
            F=R@stretch;s=solid(X,conn,device)
            u=X@(F-np.eye(3)).T+np.array([.03,-.02,.04])
            s.set_displacement(u)
            f=s.internal_force().astype(float);old=s.element_stresses().astype(float)
            r=ResidentCorotationalStepper(s);fields=r.element_fields()
            want=reference(X,conn,u,s.lam_elem.numpy().astype(float),s.mu_elem.numpy().astype(float),s.vol.numpy().astype(float))
            scale=1e7*sum(want["reference_volume_m3"]);fscale=scale/max(LENGTHS)
            row=dict(device=device,case=kind,rotation=k,
                stress_over_E=float(np.max(np.linalg.norm(fields["cauchy_stress_pa"],axis=(1,2)))/1e7),
                force_over_E_L2=float(np.linalg.norm(f)/(1e7*max(LENGTHS)**2)),
                energy_over_E_V=float(sum(fields["strain_energy_j"])/scale),
                J_error=float(max(abs(fields["jacobian"]-1))),
                stress_relative=rel(fields["cauchy_stress_pa"],want["cauchy_stress_pa"]),
                first_piola_relative=rel(fields["first_piola_pa"],want["first_piola_pa"]),
                force_relative=rel(f,want["force"]),energy_relative=rel(fields["strain_energy_j"],want["strain_energy_j"]),
                old_stress_relative=rel(old,fields["cauchy_stress_pa"]),
                force_balance=float(np.linalg.norm(f.sum(axis=0))/max(np.linalg.norm(f),fscale*1e-12)),
                torque_balance=float(np.linalg.norm(np.cross(X+u,f).sum(axis=0))/max(max(LENGTHS)*np.linalg.norm(f),scale*1e-12)))
            if kind=="pure":
                assert row["stress_over_E"]<1e-11 and row["force_over_E_L2"]<1e-11
                assert row["energy_over_E_V"]<1e-22 and row["J_error"]<1e-11
            else:
                for key in ["stress_relative","first_piola_relative","energy_relative"]:assert row[key]<1e-9,(key,row)
                assert row["force_relative"]<5e-7 and row["old_stress_relative"]<2e-7
                assert row["force_balance"]<5e-7 and row["torque_balance"]<5e-7
                if k==0:base=(fields,f)
                else:
                    row["stress_covariance"]=rel(fields["cauchy_stress_pa"],R@base[0]["cauchy_stress_pa"]@R.T)
                    row["force_covariance"]=rel(f,base[1]@R.T)
                    assert row["stress_covariance"]<1e-9 and row["force_covariance"]<5e-7
            rows.append(row)
    # Nonaffine local stress plus independent work-energy derivative.
    s=solid(X,conn,device)
    u=np.column_stack([.002/max(LENGTHS)*(X[:,0]-.01)**2,
                       .0003*X[:,0]*X[:,2]/.02,.0002*X[:,1]*X[:,2]/.013])
    s.set_displacement(u);f=s.internal_force().astype(float)
    r=ResidentCorotationalStepper(s);fields=r.element_fields()
    lam=s.lam_elem.numpy().astype(float);mu=s.mu_elem.numpy().astype(float);vol=s.vol.numpy().astype(float)
    rng=np.random.default_rng(1212);direction=rng.normal(size=X.shape)*.01
    h=1e-6
    ep=sum(reference(X,conn,u+h*direction,lam,mu,vol)["strain_energy_j"])
    em=sum(reference(X,conn,u-h*direction,lam,mu,vol)["strain_energy_j"])
    derivative=(ep-em)/(2*h);work=float(np.sum(f*direction))
    error=abs(derivative-work)/max(abs(derivative),abs(work))
    assert error<2e-5,error
    avg=np.einsum("e,eij->ij",vol,fields["cauchy_stress_pa"])/sum(vol)
    rows.append(dict(device=device,case="nonaffine_work",work_relative=error,
                     local_peak_stress_pa=float(np.max(np.linalg.norm(fields["cauchy_stress_pa"],axis=(1,2)))),
                     averaged_stress_norm_pa=float(np.linalg.norm(avg))))
    return rows

def exact_wave(material_points,t):
    k=np.pi/LENGTHS;omega=k*np.sqrt(1e6/1000.)
    phase=material_points*k
    u=AMPLITUDES*np.cos(phase)*np.cos(omega*t)
    v=-AMPLITUDES*omega*np.cos(phase)*np.sin(omega*t)
    d=-AMPLITUDES*k*np.sin(phase)*np.cos(omega*t)
    stretch=1+d;J=np.prod(stretch,axis=-1)
    sigma=np.zeros((*material_points.shape[:-1],3,3))
    for i in range(3):sigma[...,i,i]=1e6*d[...,i]*stretch[...,i]/J
    return u@Q.T,v@Q.T,Q@sigma@Q.T

def wave_run(n,device,dt,T=.0004):
    material,conn=mesh(n);X=material@Q.T
    s=solid(X,conn,device,E=1e6,nu=0.)
    u0,_,_=exact_wave(material,0.);s.set_displacement(u0)
    r=ResidentCorotationalStepper(s)
    steps=round(T/dt);dt=T/steps
    for _ in range(steps):r.step(dt)
    r.check();fields=r.element_fields();u=s.u.numpy()
    u_exact,_,_=exact_wave(material,T)
    mass=s.m_node.numpy()
    displacement=np.sqrt(np.sum(mass[:,None]*(u-u_exact)**2)/sum(mass))
    amplitude=np.sqrt(np.sum(AMPLITUDES**2)/2)
    # Degree-two tetrahedral quadrature estimates spatial L2 error of the
    # piecewise-constant element stress, not a nodal recovered stress.
    a=(5+3*np.sqrt(5))/20;b=(5-np.sqrt(5))/20
    bary=np.full((4,4),b);np.fill_diagonal(bary,a)
    points=np.einsum("qa,eai->eqi",bary,material[conn])
    _,_,sigma=exact_wave(points,T)
    diff=fields["cauchy_stress_pa"][:,None,:,:]-sigma
    _,vol=geometry(X,conn)
    stress_error=np.sqrt(np.sum(vol*np.mean(np.sum(diff*diff,axis=(-1,-2)),axis=1))/sum(vol))
    stress_scale=1e6*np.sqrt(np.sum((AMPLITUDES*np.pi/LENGTHS)**2)/2)
    return dict(device=device,n=n,nodes=len(X),elements=len(conn),dt=dt,steps=steps,
                displacement_L2_m=float(displacement),displacement_normalized=float(displacement/amplitude),
                stress_L2_pa=float(stress_error),stress_normalized=float(stress_error/stress_scale),
                min_J=float(min(fields["jacobian"]))),u,fields["cauchy_stress_pa"]

def spin_run(device,dt,n=2,T=.002):
    material,conn=mesh(n);X=material.copy()
    s=solid(X,conn,device)
    mass=s.m_node.numpy();M=sum(mass)
    center=np.einsum("n,ni->i",mass,X)/M
    initial=(X-center)@Q.T+center
    omega=np.array([180.,260.,-130.])
    s.set_state(x=initial,v=np.cross(omega,initial-center))
    r=ResidentCorotationalStepper(s)
    velocity0=s.v.numpy().astype(float);position0=s._X_host+s.u.numpy()
    com0=np.einsum("n,ni->i",mass,position0)/M
    rho=position0-com0
    inertia=sum((m*(np.dot(x,x)*np.eye(3)-np.outer(x,x)) for m,x in zip(mass,rho)),np.zeros((3,3)))
    continuum=Q@np.diag(M*(sum(LENGTHS**2)-LENGTHS**2)/12)@Q.T
    L0=np.sum(np.cross(rho,mass[:,None]*velocity0),axis=0)
    energy0=.5*np.sum(mass[:,None]*velocity0**2)+sum(r.element_fields()["strain_energy_j"])
    steps=round(T/dt);dt=T/steps;stride=max(1,steps//20);history=[]
    for k in range(steps):
        r.step(dt)
        if (k+1)%stride==0 or k==steps-1:
            fields=r.element_fields();velocity=r.synchronized_velocity()
            x=s._X_host+s.u.numpy();center_now=np.einsum("n,ni->i",mass,x)/M
            momentum=mass[:,None]*velocity
            L=np.sum(np.cross(x-center_now,momentum),axis=0)
            energy=.5*np.sum(mass[:,None]*velocity**2)+sum(fields["strain_energy_j"])
            history.append(dict(time_s=(k+1)*dt,L_relative=float(np.linalg.norm(L-L0)/np.linalg.norm(L0)),
                                energy_relative=float((energy-energy0)/energy0),
                                stress_peak_pa=float(np.max(np.linalg.norm(fields["cauchy_stress_pa"],axis=(1,2)))),
                                minimum_J=float(min(fields["jacobian"]))))
    record=dict(device=device,n=n,dt=dt,steps=steps,nodes=s.n_node,elements=s.n_elem,
                nonprincipal_measure=float(np.linalg.norm(np.cross(omega,inertia@omega))/(np.linalg.norm(omega)*np.linalg.norm(inertia@omega))),
                inertia_relative_to_continuum=rel(inertia,continuum),
                maximum_relative_L_drift=max(v["L_relative"] for v in history),
                maximum_relative_energy_error=max(abs(v["energy_relative"]) for v in history),
                history=history)
    return record,s.u.numpy(),fields["cauchy_stress_pa"]

def run_suite(mode,out,devices):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    wp.init();records={}
    def dump():
        (out/"results.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    if mode in ("affine","all"):
        for device in devices:
            records["affine_"+device]=affine_checks(device);dump()
            print("affine PASS",device,flush=True)
    if mode in ("wave","all"):
        for device in devices:
            rows=[]
            for n in [2,4,8]:
                row,_,_=wave_run(n,device,2e-7);rows.append(row)
                records["wave_space_"+device]=rows;dump()
                print("wave",device,n,row["displacement_normalized"],row["stress_normalized"],flush=True)
            for field in ["displacement_L2_m","stress_L2_pa"]:
                orders=[float(np.log2(rows[k][field]/rows[k+1][field])) for k in range(2)]
                records["wave_"+field+"_orders_"+device]=orders
            states=[];stress=[];times=[]
            for dt in [2e-6,1e-6,5e-7]:
                row,u,sigma=wave_run(4,device,dt);times.append(row);states.append(u);stress.append(sigma)
            records["wave_time_"+device]=times
            records["wave_time_order_"+device]=float(np.log2(np.linalg.norm(states[0]-states[1])/np.linalg.norm(states[1]-states[2])))
            records["wave_stress_time_order_"+device]=float(np.log2(np.linalg.norm(stress[0]-stress[1])/np.linalg.norm(stress[1]-stress[2])))
            dump()
            assert records["wave_displacement_L2_m_orders_"+device][-1]>=1.5
            assert records["wave_stress_L2_pa_orders_"+device][-1]>=.8
            assert records["wave_time_order_"+device]>=1.7
            assert records["wave_stress_time_order_"+device]>=1.7
            print("wave convergence PASS",device,flush=True)
    if mode in ("spin","all"):
        for device in devices:
            states=[];stress=[];rows=[]
            for dt in [2e-6,1e-6,5e-7]:
                row,u,sigma=spin_run(device,dt);rows.append(row);states.append(u);stress.append(sigma)
                records["spin_"+device]=rows;dump()
                print("spin",device,dt,row["maximum_relative_L_drift"],row["maximum_relative_energy_error"],flush=True)
            records["spin_time_order_"+device]=float(np.log2(np.linalg.norm(states[0]-states[1])/np.linalg.norm(states[1]-states[2])))
            records["spin_stress_time_order_"+device]=float(np.log2(np.linalg.norm(stress[0]-stress[1])/np.linalg.norm(stress[1]-stress[2])))
            dump()
            assert all(row["maximum_relative_L_drift"]<2e-6 for row in rows)
            assert all(row["maximum_relative_energy_error"]<.002 for row in rows)
            assert records["spin_time_order_"+device]>=1.7
            assert records["spin_stress_time_order_"+device]>=1.7
            assert all(row["nonprincipal_measure"]>.01 for row in rows)
            print("spin convergence PASS",device,flush=True)
    records["gate"]="PASS_WITH_NOTES";dump()
    return records

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--mode",choices=["affine","wave","spin","all"],default="all")
    ap.add_argument("--device",action="append",dest="devices")
    args=ap.parse_args()
    run_suite(args.mode,args.out,args.devices or ["cpu","cuda:0"])
