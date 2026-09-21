"""Experimental S31 Cartesian Hex27 GLL explicit finite-Biot solver.
Research backend only: affine Cartesian reference cells, homogeneous isotropic
material, small elastic stretch in [0.9,1.1], with an inward 1e-10 numerical margin.
Gershgorin fast acceptance plus shifted-LDL certification of spectral bounds.
The guard applies at GLL integration points and discrete trial states; it is
not a continuous-space or between-timestep stretch certificate.
Positive nodal quadrature diagonal mass; no global mass solve or damping.
Element-sided Piola data; point stress is evaluated from the actual Q2 gradient.
"""
from pathlib import Path
import time,math
import numpy as np
import warp as wp
from simtalks.solid.fem_explicit import _identity33d,_proper_polar_rotation64,_polar_residual64
@wp.func
def dshape(q:int,a:int):
    z=wp.float64(q-1)
    value=-wp.float64(2.0)*z
    if a==0:value=z-wp.float64(.5)
    if a==2:value=z+wp.float64(.5)
    return value
@wp.func
def gllw(q:int):
    value=(wp.float64(1.0)/wp.float64(3.0))
    if q==1:value=(wp.float64(4.0)/wp.float64(3.0))
    return value
@wp.func
def deformation(u:wp.array(dtype=wp.vec3d),conn:wp.array2d(dtype=wp.int32),
                e:int,q:int,scale:wp.vec3d):
    ix=q//9;iy=(q//3)%3;iz=q%3
    H=wp.mat33d(wp.float64(0.0))
    origin=u[conn[e,q]]
    for a in range(3):
        dx=u[conn[e,9*a+3*iy+iz]]-origin
        dy=u[conn[e,9*ix+3*a+iz]]-origin
        dz=u[conn[e,9*ix+3*iy+a]]-origin
        H=H+wp.outer(dx,wp.vec3d(dshape(ix,a)*scale[0],wp.float64(0.0),wp.float64(0.0)))
        H=H+wp.outer(dy,wp.vec3d(wp.float64(0.0),dshape(iy,a)*scale[1],wp.float64(0.0)))
        H=H+wp.outer(dz,wp.vec3d(wp.float64(0.0),wp.float64(0.0),dshape(iz,a)*scale[2]))
    return _identity33d()+H
@wp.func
def positive_definite_shift(A:wp.mat33d):
    # Internal contract: A is symmetric, formed from the symmetrized stretch.
    # LDL^T uses scale-aware positive pivots; ambiguous boundaries reject.
    scale=wp.float64(0.0)
    for i in range(3):
        for j in range(3):
            if not wp.isfinite(A[i,j]):return False
            scale=wp.max(scale,wp.abs(A[i,j]))
    if scale<=wp.float64(0.0):return False
    B=A/scale
    tol=wp.float64(1.e-12)
    d0=B[0,0]
    if d0<=tol:return False
    l10=B[1,0]/d0;l20=B[2,0]/d0
    d1=B[1,1]-l10*B[1,0]
    if d1<=tol:return False
    n21=B[2,1]-l20*B[1,0]
    d2=B[2,2]-l20*B[2,0]-n21*n21/d1
    return wp.isfinite(d2) and d2>tol

@wp.func
def stretch_certified(U:wp.mat33d):
    lower=wp.float64(.9000000001);upper=wp.float64(1.0999999999)
    lo=wp.float64(1.e100);hi=wp.float64(-1.e100)
    for a in range(3):
        radius=wp.float64(0.0)
        for b in range(3):
            if not wp.isfinite(U[a,b]):return False
            if a!=b:radius=radius+wp.abs(U[a,b])
        lo=wp.min(lo,U[a,a]-radius);hi=wp.max(hi,U[a,a]+radius)
    if lo>=lower and hi<=upper:return True
    return positive_definite_shift(U-lower*_identity33d()) and positive_definite_shift(upper*_identity33d()-U)


@wp.kernel
def constitutive(u:wp.array(dtype=wp.vec3d),conn:wp.array2d(dtype=wp.int32),
                 scale:wp.vec3d,lam:wp.float64,mu:wp.float64,vol:wp.float64,
                 failed:wp.array(dtype=wp.int32),P:wp.array2d(dtype=wp.mat33d),
                 energy:wp.array2d(dtype=wp.float64),jac:wp.array2d(dtype=wp.float64)):
    e,q=wp.tid()
    if failed[0]!=2147483647:return
    F=deformation(u,conn,e,q,scale)
    J=wp.determinant(F)
    jac[e,q]=J
    if not wp.isfinite(J) or J<=wp.float64(0.0):
        wp.atomic_min(failed,0,e);return
    R=_proper_polar_rotation64(F)
    residual=_polar_residual64(F,R)
    U=wp.float64(.5)*(wp.transpose(R)*F+wp.transpose(F)*R)
    if not wp.isfinite(residual) or residual>wp.float64(1.e-10) or not stretch_certified(U):
        wp.atomic_min(failed,0,e);return
    eps=U-_identity33d()
    tr=wp.trace(eps)
    S=wp.float64(2.0)*mu*eps+lam*tr*_identity33d()
    P[e,q]=R*S
    w=gllw(q//9)*gllw((q//3)%3)*gllw(q%3)*vol/wp.float64(8.0)
    energy[e,q]=w*(mu*wp.ddot(eps,eps)+wp.float64(.5)*lam*tr*tr)
@wp.kernel
def local_forces(P:wp.array2d(dtype=wp.mat33d),scale:wp.vec3d,vol:wp.float64,
                 failed:wp.array(dtype=wp.int32),fe:wp.array2d(dtype=wp.vec3d)):
    e,a=wp.tid()
    if failed[0]!=2147483647:return
    ix=a//9;iy=(a//3)%3;iz=a%3
    f=wp.vec3d(wp.float64(0.0))
    for q in range(3):
        wx=gllw(q)*gllw(iy)*gllw(iz)*vol/wp.float64(8.0)
        wy=gllw(ix)*gllw(q)*gllw(iz)*vol/wp.float64(8.0)
        wz=gllw(ix)*gllw(iy)*gllw(q)*vol/wp.float64(8.0)
        f=f+wx*(P[e,q*9+iy*3+iz]*wp.vec3d(dshape(q,ix)*scale[0],wp.float64(0.0),wp.float64(0.0)))
        f=f+wy*(P[e,ix*9+q*3+iz]*wp.vec3d(wp.float64(0.0),dshape(q,iy)*scale[1],wp.float64(0.0)))
        f=f+wz*(P[e,ix*9+iy*3+q]*wp.vec3d(wp.float64(0.0),wp.float64(0.0),dshape(q,iz)*scale[2]))
    fe[e,a]=f
@wp.kernel
def gather(fe:wp.array2d(dtype=wp.vec3d),offsets:wp.array(dtype=wp.int32),
           indices:wp.array(dtype=wp.int32),failed:wp.array(dtype=wp.int32),
           force:wp.array(dtype=wp.vec3d)):
    n=wp.tid()
    if failed[0]!=2147483647:return
    f=wp.vec3d(wp.float64(0.0))
    for j in range(offsets[n],offsets[n+1]):
        i=indices[j];f=f+fe[i//27,i%27]
    force[n]=f
@wp.kernel
def initial_half(v0:wp.array(dtype=wp.vec3d),force:wp.array(dtype=wp.vec3d),
                 invmass:wp.array(dtype=wp.float64),fixed:wp.array(dtype=wp.int32),
                 dt:wp.float64,v:wp.array(dtype=wp.vec3d)):
    i=wp.tid()
    v[i]=v0[i]+wp.float64(.5)*dt*invmass[i]*force[i]
    if fixed[i]!=0:v[i]=wp.vec3d(wp.float64(0.0))
@wp.kernel
def trial(u:wp.array(dtype=wp.vec3d),v:wp.array(dtype=wp.vec3d),
          force:wp.array(dtype=wp.vec3d),inv:wp.array(dtype=wp.float64),
          fixed:wp.array(dtype=wp.int32),dt:wp.float64,failed:wp.array(dtype=wp.int32),
          ut:wp.array(dtype=wp.vec3d),vt:wp.array(dtype=wp.vec3d)):
    i=wp.tid()
    if failed[0]!=2147483647:return
    vv=v[i]-dt*inv[i]*force[i]
    uu=u[i]+dt*vv
    if fixed[i]!=0:vv=wp.vec3d(wp.float64(0.0));uu=wp.vec3d(wp.float64(0.0))
    for a in range(3):
        if not wp.isfinite(vv[a]) or not wp.isfinite(uu[a]):
            wp.atomic_min(failed,0,-1)
    ut[i]=uu;vt[i]=vv
@wp.kernel
def commit(ut:wp.array(dtype=wp.vec3d),vt:wp.array(dtype=wp.vec3d),
           failed:wp.array(dtype=wp.int32),u:wp.array(dtype=wp.vec3d),
           v:wp.array(dtype=wp.vec3d),accepted:wp.array(dtype=wp.int32)):
    i=wp.tid()
    if failed[0]!=2147483647:return
    u[i]=ut[i];v[i]=vt[i]
    if i==0:accepted[0]=accepted[0]+1
@wp.kernel
def sample_stress(u:wp.array(dtype=wp.vec3d),conn:wp.array2d(dtype=wp.int32),
                  elem:wp.array(dtype=wp.int32),grads:wp.array2d(dtype=wp.vec3d),
                  lam:wp.float64,mu:wp.float64,out:wp.array(dtype=wp.mat33d),
                  determinants:wp.array(dtype=wp.float64)):
    q=wp.tid();e=elem[q]
    H=wp.mat33d(wp.float64(0.0));origin=u[conn[e,0]]
    for a in range(27):H=H+wp.outer(u[conn[e,a]]-origin,grads[q,a])
    F=_identity33d()+H;J=wp.determinant(F);determinants[q]=J
    if not wp.isfinite(J) or J<=wp.float64(0.0):
        out[q]=wp.mat33d(wp.float64(wp.nan));return
    R=_proper_polar_rotation64(F)
    U=wp.float64(.5)*(wp.transpose(R)*F+wp.transpose(F)*R)
    eps=U-_identity33d()
    P=R*(wp.float64(2.0)*mu*eps+lam*wp.trace(eps)*_identity33d())
    out[q]=(P*wp.transpose(F))/J
def shape_grad(z,h):
    z=np.atleast_2d(z)
    n=np.stack([.5*z*(z-1),1-z*z,.5*z*(z+1)],axis=-1)
    d=np.stack([z-.5,-2*z,z+.5],axis=-1)*2/np.asarray(h)[None,:,None]
    g=np.empty((len(z),27,3))
    for i in range(3):
      for j in range(3):
       for k in range(3):
        g[:,i*9+j*3+k]=np.column_stack([d[:,0,i]*n[:,1,j]*n[:,2,k],
         n[:,0,i]*d[:,1,j]*n[:,2,k],n[:,0,i]*n[:,1,j]*d[:,2,k]])
    return g
def grid(counts,lengths):
    counts=np.array(counts,dtype=int);lengths=np.array(lengths,dtype=float)
    if counts.shape!=(3,) or np.any(counts<1):raise ValueError("three positive integer counts")
    if lengths.shape!=(3,) or np.any(lengths<=0) or not np.isfinite(lengths).all():raise ValueError("positive lengths")
    ijk=np.indices(tuple(2*counts+1)).reshape(3,-1).T
    nodes=ijk*lengths/(2*counts)
    cells=np.indices(tuple(counts)).reshape(3,-1).T
    local=np.indices((3,3,3)).reshape(3,-1).T
    idx=2*cells[:,None,:]+local
    conn=np.ravel_multi_index(idx.reshape(-1,3).T,tuple(2*counts+1)).reshape(-1,27)
    return nodes,conn,cells
def material(E,nu):
    if not (np.isfinite(E) and E>0 and np.isfinite(nu) and 0<=nu<.5):
        raise ValueError("E>0, 0<=nu<0.5 supported")
    return E*nu/((1+nu)*(1-2*nu)),E/(2*(1+nu))
class Hex27:
    def __init__(self,counts,lengths=(.02,.01,.01),E=1e6,nu=.25,rho=1000.,device="cuda:0",fixed=None):
        start=time.perf_counter()
        self.device=wp.get_device(device)
        self.nodes,self.conn,self.cells=grid(counts,lengths)
        self.counts=np.array(counts);self.lengths=np.array(lengths);self.h=self.lengths/self.counts
        self.lam,self.mu=material(E,nu);self.E=E;self.nu=nu;self.rho=float(rho)
        if not np.isfinite(rho) or rho<=0:raise ValueError("rho>0")
        self.ne=len(self.conn);self.nn=len(self.nodes);self.vol=float(np.prod(self.h))
        self._arrays=[]
        def arr(a,dtype):
            v=wp.array(a,dtype=dtype,device=self.device);self._arrays.append(v);return v
        def zeros(shape,dtype):
            v=wp.zeros(shape,dtype=dtype,device=self.device);self._arrays.append(v);return v
        self._arr=arr;self._zeros=zeros
        weights=np.einsum("i,j,k->ijk",[1/3,4/3,1/3],[1/3,4/3,1/3],[1/3,4/3,1/3]).ravel()
        me=self.rho*self.vol/8*weights
        self.mass=np.bincount(self.conn.ravel(),weights=np.tile(me,self.ne),minlength=self.nn)
        self.invmass=arr(1/self.mass,wp.float64)
        self.c=arr(self.conn,wp.int32)
        counts_inc=np.bincount(self.conn.ravel(),minlength=self.nn)
        offsets=np.r_[0,counts_inc.cumsum()].astype(np.int32)
        indices=np.argsort(self.conn.ravel(),kind="stable").astype(np.int32)
        self.offsets=arr(offsets,wp.int32);self.indices=arr(indices,wp.int32)
        self.fixed=np.zeros(self.nn,dtype=np.int32) if fixed is None else np.asarray(fixed,dtype=np.int32)
        if self.fixed.shape!=(self.nn,):raise ValueError("fixed node mask")
        self.fix=arr(self.fixed,wp.int32)
        self.u=zeros(self.nn,wp.vec3d);self.v=zeros(self.nn,wp.vec3d)
        self.ut=zeros(self.nn,wp.vec3d);self.vt=zeros(self.nn,wp.vec3d)
        self.P=zeros((self.ne,27),wp.mat33d);self.energy_q=zeros((self.ne,27),wp.float64)
        self.jac=zeros((self.ne,27),wp.float64);self.fe=zeros((self.ne,27),wp.vec3d)
        self.force=zeros(self.nn,wp.vec3d)
        self.failed=arr([2147483647],wp.int32);self.accepted=zeros(1,wp.int32)
        self.scale=wp.vec3d(*(2/self.h));self.dt=None;self.graphs={}
        # Local mass-dominated Laplacian bound, no assembled global matrix.
        z=np.indices((3,3,3)).reshape(3,-1).T-1
        grad=shape_grad(z,self.h)
        scalar=np.einsum("qai,q,qbi->ab",grad,weights*self.vol/8,grad)
        vm=weights*self.vol/8
        eig=np.linalg.eigvalsh(scalar/np.sqrt(vm[:,None]*vm[None,:]))[-1]
        tangent_bound=2*self.mu+3*self.lam+max(.3*self.lam-2*self.mu,0)/.9
        self.lambda_bound=float(tangent_bound/self.rho*eig)
        self.dtcrit=2/math.sqrt(self.lambda_bound)
        self.preprocess_s=time.perf_counter()-start
    @property
    def owned_bytes(self):return sum(a.size*a.dtype._type_size_ if hasattr(a.dtype,"_type_size_") else a.numpy().nbytes for a in self._arrays)
    def _stress(self,u):
        wp.launch(constitutive,dim=(self.ne,27),inputs=[u,self.c,self.scale,self.lam,self.mu,self.vol,self.failed,
         self.P,self.energy_q,self.jac],device=self.device)
    def _forces(self):
        wp.launch(local_forces,dim=(self.ne,27),inputs=[self.P,self.scale,self.vol,self.failed,self.fe],device=self.device)
        wp.launch(gather,dim=self.nn,inputs=[self.fe,self.offsets,self.indices,self.failed,self.force],device=self.device)
    def initialize(self,u,v,dt):
        u=np.asarray(u,dtype=np.float64);v=np.asarray(v,dtype=np.float64)
        if u.shape!=(self.nn,3) or v.shape!=u.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("finite nodal u,v required")
        if np.any(u[self.fixed!=0]!=0) or np.any(v[self.fixed!=0]!=0):raise ValueError("fixed states must be zero")
        if not np.isfinite(dt) or dt<=0 or dt>self.dtcrit:raise ValueError("dt outside certified elastic bound")
        self.failed.fill_(2147483647);self.accepted.zero_();self.u.assign(u);self.vt.assign(v)
        self.dt=float(dt);self.graphs={}
        self._stress(self.u);self._forces();self.check()
        wp.launch(initial_half,dim=self.nn,inputs=[self.vt,self.force,self.invmass,self.fix,self.dt,self.v],device=self.device)
        wp.synchronize_device(self.device)
    def check(self):
        f=int(self.failed.numpy()[0])
        if f!=2147483647:
            reason={-1:"non-finite nodal trial",-2:"non-finite contact force/energy",-3:"observer capacity exceeded"}.get(f,f"rejected constitutive state in element {f}")
            raise RuntimeError("Hex27: "+reason)
    def step(self):
        if self.dt is None:raise RuntimeError("initialize first")
        wp.launch(trial,dim=self.nn,inputs=[self.u,self.v,self.force,self.invmass,self.fix,self.dt,self.failed,self.ut,self.vt],device=self.device)
        self._stress(self.ut)
        wp.launch(commit,dim=self.nn,inputs=[self.ut,self.vt,self.failed,self.u,self.v,self.accepted],device=self.device)
        self._forces()
    def advance(self,n):
        if not isinstance(n,int) or n<1:raise ValueError("positive step count")
        if self.device.is_cuda:
            if n not in self.graphs:
                with wp.ScopedCapture(device=self.device) as cap:
                    for _ in range(n):self.step()
                self.graphs[n]=cap.graph
            wp.capture_launch(self.graphs[n])
        else:
            for _ in range(n):self.step()
        self.check()
    def diagnostics(self):
        self.check()
        u=self.u.numpy();vh=self.v.numpy();force=self.force.numpy()
        velocity=vh-.5*self.dt*force/self.mass[:,None]
        velocity[self.fixed!=0]=0
        return dict(strain_energy=float(self.energy_q.numpy().sum()),
         kinetic_energy=float(.5*np.einsum("n,ni,ni",self.mass,velocity,velocity)),
         minimum_gll_J=float(self.jac.numpy().min()),accepted_steps=int(self.accepted.numpy()[0]))
    def make_sampler(self,element_ids,local_points):
        ids=np.asarray(element_ids,dtype=np.int32);z=np.asarray(local_points,dtype=np.float64)
        if z.shape!=(len(ids),3) or np.any(abs(z)>1+1e-12) or np.any(ids<0) or np.any(ids>=self.ne):
            raise ValueError("valid element-local points required")
        return (self._arr(ids,wp.int32),self._arr(shape_grad(z,self.h),wp.vec3d),
                self._zeros(len(ids),wp.mat33d),self._zeros(len(ids),wp.float64))
    def sample(self,sampler):
        ids,g,out,jac=sampler
        wp.launch(sample_stress,dim=len(ids),inputs=[self.u,self.c,ids,g,self.lam,self.mu,out,jac],device=self.device)
        result=out.numpy();J=jac.numpy()
        if not np.isfinite(result).all() or np.any(J<=0):raise RuntimeError("invalid sample deformation")
        return result,J
