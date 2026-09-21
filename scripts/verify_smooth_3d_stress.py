"""S19 independent smooth 3D continuum qualification of the resident Tet4 path.

Personal manufactured all-Neumann problems. No commercial solver internals.
Closed-form loading is independent of production polar/stress implementation.
"""
import argparse
import sys
import json
import time
from pathlib import Path
import numpy as np
import warp as wp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational import ResidentCorotationalStepper

N=np.array([1.,2.,3.])/np.sqrt(14.)
S=np.array([2.,-1.,0.])/np.sqrt(5.)
K=np.pi
A=.002/K
RHO=1000.
E=1e7
axis=np.array([1.,-2.,1.]);axis/=np.linalg.norm(axis)
cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
Q=np.eye(3)+np.sin(2.3)*cross+(1-np.cos(2.3))*(cross@cross)
BARY4=np.full((4,4),(5-np.sqrt(5))/20)
np.fill_diagonal(BARY4,(5+3*np.sqrt(5))/20)
BARY3=np.full((3,3),1/6);np.fill_diagonal(BARY3,2/3)

def exact(points,t,kind,lam,mu,rotation=Q):
    """Closed-form rank-one P/S family; no SVD or production routine."""
    points=np.asarray(points,dtype=float)
    p=N if kind=="P" else S
    omega=K*np.sqrt((lam+2*mu if kind=="P" else mu)/RHO)
    phase=K*(points@N)-omega*t
    sn,cs=np.sin(phase),np.cos(phase)
    gamma=A*K*cs
    F0=np.eye(3)+gamma[...,None,None]*np.outer(p,N)
    if kind=="P":
        R=np.broadcast_to(np.eye(3),F0.shape)
        U=F0
        P=gamma[...,None,None]*(lam*np.eye(3)+2*mu*np.outer(N,N))
        body=np.zeros_like(points)
    else:
        s=np.sqrt(4+gamma**2);d=gamma**2/(s+2)
        plane=np.outer(S,S)+np.outer(N,N)
        skew=np.outer(S,N)-np.outer(N,S)
        R=np.eye(3)-(d/s)[...,None,None]*plane+(gamma/s)[...,None,None]*skew
        U=np.swapaxes(R,-1,-2)@F0
        # Avoid subtracting large nearly equal 2mu*F and 2mu*R.
        P=2*mu*((d/s)[...,None,None]*plane
            +gamma[...,None,None]*np.outer(S,N)-(gamma/s)[...,None,None]*skew)+lam*d[...,None,None]*R
        c=lam*d-2*mu
        dp=(2*mu+lam*gamma**2/s**2+c*4/s**3)[...,None]*S
        dp+=(2*lam*gamma/s**2-2*c*gamma/s**3)[...,None]*N
        body=A*K**2*sn[...,None]*(dp-mu*S)
    F=rotation@F0;P=rotation@P
    eps=U-np.eye(3)
    W=.5*lam*np.trace(eps,axis1=-2,axis2=-1)**2+mu*np.sum(eps**2,axis=(-1,-2))
    jac=np.linalg.det(F)
    sigma=P@np.swapaxes(F,-1,-2)/jac[...,None,None]
    motion=A*sn[...,None]*p
    return dict(x=(points+motion)@rotation.T,
        u=(points+motion)@rotation.T-points,
        v=(-A*omega*cs[...,None]*p)@rotation.T,
        acc=(-A*omega**2*sn[...,None]*p)@rotation.T,
        F=F,P=P,sigma=sigma,W=W,J=jac,body=body@rotation.T,
        omega=float(omega),dynamic_u=motion@rotation.T)

def mesh(n,distorted=False):
    values=np.linspace(0.,1.,n+1)
    X=np.stack(np.meshgrid(values,values,values,indexing="ij"),axis=-1).reshape(-1,3)
    if distorted:
        interior=np.all((X>0)&(X<1),axis=1)
        rng=np.random.default_rng(19019)
        X[interior]+=rng.uniform(-.12,.12,size=(interior.sum(),3))/n
    i,j,k=np.meshgrid(np.arange(n),np.arange(n),np.arange(n),indexing="ij")
    base=((i*(n+1)+j)*(n+1)+k).ravel()
    offsets=np.array([0,(n+1)**2,(n+1)**2+n+1,n+1,1,(n+1)**2+1,(n+1)**2+n+2,n+2])
    cube=base[:,None]+offsets
    pattern=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6],[0,5,1,6]])
    conn=cube[:,pattern].reshape(-1,4).astype(np.int32)
    vertices=X[conn]
    det=np.linalg.det(vertices[:,1:]-vertices[:,:1])
    assert np.min(det)>0
    return X,conn,det/6

def boundary(X,conn):
    local=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    all_faces=conn[:,local].reshape(-1,3)
    _,index,count=np.unique(np.sort(all_faces,axis=1),axis=0,return_index=True,return_counts=True)
    index=index[count==1];faces=all_faces[index]
    opposite=conn.ravel()[index]
    v=X[faces]
    area=.5*np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    inward=np.sum(area*(X[opposite]-v[:,0]),axis=1)>0
    area[inward]*=-1
    return faces,area

def adjacency(conn,nnode):
    nodes=conn.ravel();order=np.argsort(nodes,kind="stable")
    ptr=np.r_[0,np.cumsum(np.bincount(nodes,minlength=nnode))].astype(np.int32)
    element=(order//conn.shape[1]).astype(np.int32)
    local=(order%conn.shape[1]).astype(np.int32)
    return ptr,element,local

@wp.func
def _traction(g:wp.float64,normal:wp.vec3d,kind:int,lam:wp.float64,mu:wp.float64,
              n:wp.vec3d,p:wp.vec3d):
    nv=wp.dot(n,normal)
    if kind==0:
        return g*(lam*normal+wp.float64(2.)*mu*nv*n)
    pv=wp.dot(p,normal)
    s=wp.sqrt(wp.float64(4.)+g*g)
    d=g*g/(s+wp.float64(2.))
    plane=pv*p+nv*n
    skew=nv*p-pv*n
    rv=normal-(d/s)*plane+(g/s)*skew
    return wp.float64(2.)*mu*((d/s)*plane+g*nv*p-(g/s)*skew)+lam*d*rv

@wp.func
def _body(phase:wp.float64,kind:int,lam:wp.float64,mu:wp.float64,
          n:wp.vec3d,p:wp.vec3d,k:wp.float64,a:wp.float64):
    if kind==0:
        return wp.vec3d(wp.float64(0.))
    g=a*k*wp.cos(phase)
    s=wp.sqrt(wp.float64(4.)+g*g)
    d=g*g/(s+wp.float64(2.))
    c=lam*d-wp.float64(2.)*mu
    dp=(wp.float64(2.)*mu+lam*g*g/(s*s)+wp.float64(4.)*c/(s*s*s))*p
    dp=dp+(wp.float64(2.)*lam*g/(s*s)-wp.float64(2.)*c*g/(s*s*s))*n
    return a*k*k*wp.sin(phase)*(dp-mu*p)

@wp.kernel
def _body_load(phase0:wp.array2d(dtype=wp.float64),volume:wp.array(dtype=wp.float64),
               bary:wp.array2d(dtype=wp.float64),out:wp.array2d(dtype=wp.vec3d),
               omega_t:wp.float64,kind:int,lam:wp.float64,mu:wp.float64,
               n:wp.vec3d,p:wp.vec3d,k:wp.float64,a:wp.float64,rotation:wp.mat33d):
    e=wp.tid()
    for j in range(4):
        value=wp.vec3d(wp.float64(0.))
        for q in range(4):
            b=rotation*_body(phase0[e,q]-omega_t,kind,lam,mu,n,p,k,a)
            value=value+wp.float64(.25)*volume[e]*bary[q,j]*b
        out[e,j]=value

@wp.kernel
def _surface_load(phase0:wp.array2d(dtype=wp.float64),area:wp.array(dtype=wp.vec3d),
                  bary:wp.array2d(dtype=wp.float64),out:wp.array2d(dtype=wp.vec3d),
                  omega_t:wp.float64,kind:int,lam:wp.float64,mu:wp.float64,
                  n:wp.vec3d,p:wp.vec3d,k:wp.float64,a:wp.float64,rotation:wp.mat33d):
    e=wp.tid()
    for j in range(3):
        value=wp.vec3d(wp.float64(0.))
        for q in range(3):
            g=a*k*wp.cos(phase0[e,q]-omega_t)
            traction=rotation*_traction(g,area[e],kind,lam,mu,n,p)
            value=value+(wp.float64(1.)/wp.float64(3.))*bary[q,j]*traction
        out[e,j]=value

@wp.kernel
def _gather_load(bp:wp.array(dtype=wp.int32),be:wp.array(dtype=wp.int32),bl:wp.array(dtype=wp.int32),
                 sp:wp.array(dtype=wp.int32),se:wp.array(dtype=wp.int32),sl:wp.array(dtype=wp.int32),
                 bf:wp.array2d(dtype=wp.vec3d),sf:wp.array2d(dtype=wp.vec3d),
                 out:wp.array(dtype=wp.vec3d)):
    i=wp.tid()
    f=wp.vec3d(wp.float64(0.))
    for j in range(bp[i],bp[i+1]):f=f+bf[be[j],bl[j]]
    for j in range(sp[i],sp[i+1]):f=f+sf[se[j],sl[j]]
    out[i]=f

@wp.kernel
def _work(f0:wp.array(dtype=wp.vec3d),f1:wp.array(dtype=wp.vec3d),
          u0:wp.array(dtype=wp.vec3d),u1:wp.array(dtype=wp.vec3d),
          total:wp.array(dtype=wp.float64)):
    i=wp.tid()
    value=wp.float64(.5)*wp.dot(f0[i]+f1[i],u1[i]-u0[i])
    wp.atomic_add(total,0,value)

class Loads:
    """All-Neumann reference body/traction quadrature, deterministic nodal gather."""
    def __init__(self,s,X,conn,volume,kind,lam,mu,quadrature=1):
        self.s=s;self.kind=0 if kind=="P" else 1
        self.omega=exact(X[:1],0.,kind,lam,mu)["omega"]
        dev=s.device
        def arr(v,dtype):return wp.array(np.ascontiguousarray(v),dtype=dtype,device=dev)
        faces,area=boundary(X,conn)
        b4=BARY4;b3=BARY3
        assert quadrature==1
        self.b4=arr(b4,wp.float64);self.b3=arr(b3,wp.float64)
        self.v=arr(volume,wp.float64);self.area=arr(area,wp.vec3d)
        self.bphase=arr(K*np.einsum("qa,eai,i->eq",b4,X[conn],N),wp.float64)
        self.sphase=arr(K*np.einsum("qa,eai,i->eq",b3,X[faces],N),wp.float64)
        self.bforce=wp.empty((len(conn),4),dtype=wp.vec3d,device=dev)
        self.sforce=wp.empty((len(faces),3),dtype=wp.vec3d,device=dev)
        self.sa=[arr(v,wp.int32) for v in adjacency(faces,len(X))]
        self.args=[self.kind,wp.float64(lam),wp.float64(mu),wp.vec3d(N),
                   wp.vec3d(N if kind=="P" else S),wp.float64(K),wp.float64(A),wp.mat33d(Q)]
        self.faces=faces;self.area_host=area
    def update(self,t,f):
        dev=self.s.device;phase=wp.float64(self.omega*t)
        wp.launch(_body_load,len(self.v),inputs=[self.bphase,self.v,self.b4,self.bforce,phase]+self.args,device=dev)
        wp.launch(_surface_load,len(self.area),inputs=[self.sphase,self.area,self.b3,self.sforce,phase]+self.args,device=dev)
        wp.launch(_gather_load,self.s.n_node,inputs=[self.s.ne_ptr,self.s.ne_elem,self.s.ne_local]+self.sa+[self.bforce,self.sforce,f],device=dev)

def make_solid(n,device,nu,distorted=False):
    X,conn,volume=mesh(n,distorted)
    s=FemSolid(X,conn,E=E,nu=nu,rho=RHO,kinematics="corotational",
        mass_precision="float64",global_damping=0.,device=device)
    return s,X,conn,volume

def run_case(n,device,kind,nu,distorted=False,dt_factor=.2,steps=None,save=None):
    start=time.perf_counter()
    s,X,conn,volume=make_solid(n,device,nu,distorted)
    lam=float(s.lam_elem.numpy()[0]);mu=float(s.mu_elem.numpy()[0])
    initial=exact(X,0.,kind,lam,mu)
    s.set_displacement(initial["u"]);s.set_velocity(initial["v"])
    dt_crit=s.stable_dt(safety=1.)
    r=ResidentCorotationalStepper(s)
    load=Loads(s,X,conn,volume,kind,lam,mu)
    T=1/load.omega
    if steps is None:steps=int(np.ceil(T/(dt_factor*dt_crit)))
    dt=T/steps
    assert dt<=.9*dt_crit
    f0=wp.empty(s.n_node,dtype=wp.vec3d,device=device)
    f1=wp.empty_like(f0);old_u=wp.empty_like(s.u)
    work=wp.zeros(1,dtype=wp.float64,device=device)
    load.update(0.,f0)
    fields0=r.element_fields()
    mass=s.m_node.numpy()
    energy0=sum(fields0["strain_energy_j"])+.5*np.sum(mass[:,None]*s.v.numpy()**2)
    for step in range(steps):
        wp.copy(old_u,s.u)
        r.step(dt,f0)
        load.update((step+1)*dt,f1)
        wp.launch(_work,s.n_node,inputs=[f0,f1,old_u,s.u,work],device=device)
        f0,f1=f1,f0
    r.check()
    fields=r.element_fields()
    velocity=r.synchronized_velocity(f0)
    numerical=s.u.numpy()
    want=exact(X,T,kind,lam,mu)
    energy1=sum(fields["strain_energy_j"])+.5*np.sum(mass[:,None]*velocity**2)
    done_work=float(work.numpy()[0])
    eq=np.einsum("qa,eai->eqi",BARY4,X[conn])
    ref=exact(eq,T,kind,lam,mu)
    sigma=fields["cauchy_stress_pa"]
    diff=sigma[:,None]-ref["sigma"]
    weights=volume[:,None]*ref["J"]/4
    numerator=np.sum(weights*np.sum(diff**2,axis=(-1,-2)))
    denominator=np.sum(weights*np.sum(ref["sigma"]**2,axis=(-1,-2)))
    spatial=float(np.sqrt(numerator/denominator))
    per_element=np.sqrt(np.mean(np.sum(diff**2,axis=(-1,-2)),axis=1))
    worst=int(np.argmax(per_element))
    du=numerical-want["u"]
    disp=float(np.sqrt(np.sum(mass[:,None]*du**2)/np.sum(mass[:,None]*want["dynamic_u"]**2)))
    vel=float(np.sqrt(np.sum(mass[:,None]*(velocity-want["v"])**2)/np.sum(mass[:,None]*want["v"]**2)))
    record=dict(n=n,device=device,kind=kind,nu=nu,distorted=distorted,nodes=len(X),elements=len(conn),
        lam=lam,mu=mu,time_s=T,steps=steps,dt=dt,dt_crit=dt_crit,dt_factor=dt/dt_crit,
        stress_relative_L2=spatial,displacement_relative=disp,velocity_relative=vel,
        min_J=float(fields["jacobian"].min()),min_reference_det_over_h3=float(6*volume.min()*n**3),
        max_reference_det_over_h3=float(6*volume.max()*n**3),
        maximum_element_rms_error_pa=float(per_element[worst]),worst_element=worst,
        worst_reference_center=X[conn[worst]].mean(axis=0).tolist(),
        initial_energy_j=float(energy0),final_energy_j=float(energy1),external_work_j=done_work,
        energy_work_residual_relative=float((energy1-energy0-done_work)/max(abs(energy0),abs(done_work),1e-30)),
        elapsed_seconds=time.perf_counter()-start)
    if save is not None:
        save=Path(save);save.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(save,u=numerical,v=velocity,sigma=sigma,volume=volume,reference_points=X,conn=conn)
    return record,numerical,sigma

def relative_field_difference(sigma0,sigma1,vol):
    return float(np.sqrt(np.sum(vol*np.sum((sigma0-sigma1)**2,axis=(-1,-2)))/np.sum(vol*np.sum(sigma1**2,axis=(-1,-2)))))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",required=True);ap.add_argument("--n",type=int,default=4)
    ap.add_argument("--device",default="cuda:0");ap.add_argument("--kind",choices=["P","S"],default="P")
    ap.add_argument("--nu",type=float,default=.25);ap.add_argument("--distorted",action="store_true")
    ap.add_argument("--dt-factor",type=float,default=.2);ap.add_argument("--steps",type=int)
    args=ap.parse_args();out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    row,_,_=run_case(args.n,args.device,args.kind,args.nu,args.distorted,args.dt_factor,args.steps,out/"fields.npz")
    (out/"result.json").write_text(json.dumps(row,indent=2))
    print(json.dumps(row,indent=2))
