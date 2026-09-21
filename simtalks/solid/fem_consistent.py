"""Opt-in consistent-mass Tet4/Tet10 FP64 no-contact dynamics.

The existing FemSolid/drop APIs retain their lumped-mass behavior.
This solver uses integer-time velocity Verlet and matrix-free Jacobi PCG.
Only homogeneous elastic material, straight reference edges, zero fixed nodes,
and displacement/time-dependent external forces are supported. The certified
stretch envelope is [0.9, 1.1]; arbitrary rigid rotation is permitted.
"""
from __future__ import annotations
import hashlib
import json
import pathlib
import numpy as np
import warp as wp
from scipy.linalg import eigh
from .fem_explicit import (
    _identity33d, _proper_polar_rotation64, _polar_residual64,
    COROTATIONAL_POLAR_TOLERANCE,
)
_EDGES = np.array([(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)])
_STRETCH_LO = .9
_STRETCH_HI = 1.1

class ConsistentSolveError(RuntimeError):
    """Mass solve or state qualification failed; no step was committed."""

@wp.kernel
def _mass_apply(x: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32),
    ptr: wp.array(dtype=wp.int32), elem: wp.array(dtype=wp.int32),
    local: wp.array(dtype=wp.int32), emass: wp.array(dtype=wp.float64),
    base: wp.array2d(dtype=wp.float64), fixed: wp.array(dtype=wp.int32),
    projected: int, out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    value = wp.vec3d(wp.float64(0.0))
    if projected == 0 or fixed[i] == 0:
        for k in range(ptr[i], ptr[i+1]):
            e = elem[k]
            a = local[k]
            term = wp.vec3d(wp.float64(0.0))
            for b in range(conn.shape[1]):
                j = conn[e,b]
                if projected == 0 or fixed[j] == 0:
                    term = term + base[a,b]*x[j]
            value = value + emass[e]*term
    out[i] = value

@wp.kernel
def _finite_check(x: wp.array(dtype=wp.vec3d), bad: wp.array(dtype=wp.int32)):
    i = wp.tid()
    for d in range(3):
        if not wp.isfinite(x[i][d]):
            wp.atomic_max(bad,0,1)

@wp.kernel
def _project_rhs(rhs: wp.array(dtype=wp.vec3d), fixed: wp.array(dtype=wp.int32),
                 out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = rhs[i]
    if fixed[i] != 0:
        out[i] = wp.vec3d(wp.float64(0.0))

@wp.kernel
def _precondition(r: wp.array(dtype=wp.vec3d), diag: wp.array(dtype=wp.float64),
                  z: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    z[i] = r[i]/diag[i]

@wp.kernel
def _axpy(a: wp.array(dtype=wp.vec3d), b: wp.array(dtype=wp.vec3d),
          alpha: wp.float64, out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = a[i] + alpha*b[i]

@wp.kernel
def _rhs(external: wp.array(dtype=wp.vec3d), internal: wp.array(dtype=wp.vec3d),
         fixed: wp.array(dtype=wp.int32), result: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    result[i] = external[i]-internal[i]
    if fixed[i] != 0:
        result[i] = wp.vec3d(wp.float64(0.0))

@wp.kernel
def _constitutive(u: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32),
    grad: wp.array3d(dtype=wp.vec3d), weights: wp.array2d(dtype=wp.float64),
    lam: wp.float64, mu: wp.float64, tolerance: wp.float64,
    bad: wp.array(dtype=wp.int32), piola: wp.array2d(dtype=wp.mat33d),
    sigma: wp.array2d(dtype=wp.mat33d), energy: wp.array2d(dtype=wp.float64)):
    e,q = wp.tid()
    F = _identity33d()
    origin = u[conn[e,0]]
    for a in range(conn.shape[1]):
        F = F + wp.outer(u[conn[e,a]]-origin,grad[e,q,a])
    jac = wp.determinant(F)
    if not wp.isfinite(jac) or jac <= wp.float64(0.0):
        wp.atomic_max(bad,0,1)
        return
    R = _proper_polar_rotation64(F)
    residual = _polar_residual64(F,R)
    if not wp.isfinite(residual) or residual > tolerance:
        wp.atomic_max(bad,0,2)
        return
    U = wp.float64(.5)*(wp.transpose(R)*F+wp.transpose(F)*R)
    lo = wp.float64(1.0e300)
    hi = wp.float64(-1.0e300)
    for i in range(3):
        radius = wp.float64(0.0)
        for j in range(3):
            if i != j:
                radius = radius + wp.abs(U[i,j])
        lo = wp.min(lo,U[i,i]-radius)
        hi = wp.max(hi,U[i,i]+radius)
    if lo < wp.float64(.9) or hi > wp.float64(1.1):
        wp.atomic_max(bad,0,3)
        return
    strain = U-_identity33d()
    tr = strain[0,0]+strain[1,1]+strain[2,2]
    P = R*(lam*tr*_identity33d()+wp.float64(2.0)*mu*strain)
    piola[e,q] = P
    sigma[e,q] = P*wp.transpose(F)/jac
    energy[e,q] = weights[e,q]*(wp.float64(.5)*lam*tr*tr+mu*wp.ddot(strain,strain))

@wp.kernel
def _element_forces(P: wp.array2d(dtype=wp.mat33d),
                    grad: wp.array3d(dtype=wp.vec3d),
                    weights: wp.array2d(dtype=wp.float64),
                    out: wp.array2d(dtype=wp.vec3d)):
    e,a = wp.tid()
    f = wp.vec3d(wp.float64(0.0))
    for q in range(weights.shape[1]):
        f = f + weights[e,q]*(P[e,q]*grad[e,q,a])
    out[e,a] = f

@wp.kernel
def _gather_force(fe: wp.array2d(dtype=wp.vec3d), ptr: wp.array(dtype=wp.int32),
                  elem: wp.array(dtype=wp.int32), local: wp.array(dtype=wp.int32),
                  out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    f = wp.vec3d(wp.float64(0.0))
    for k in range(ptr[i],ptr[i+1]):
        f = f + fe[elem[k],local[k]]
    out[i] = f

@wp.kernel
def _drift(u: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
           a: wp.array(dtype=wp.vec3d), dt: wp.float64,
           fixed: wp.array(dtype=wp.int32),
           un: wp.array(dtype=wp.vec3d), vh: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    half = v[i]+wp.float64(.5)*dt*a[i]
    trial = u[i]+dt*half
    if fixed[i] != 0:
        half = wp.vec3d(wp.float64(0.0))
        trial = wp.vec3d(wp.float64(0.0))
    un[i] = trial
    vh[i] = half

@wp.kernel
def _momenta(Xc: wp.array(dtype=wp.vec3d), u: wp.array(dtype=wp.vec3d),
             mv: wp.array(dtype=wp.vec3d), about: wp.vec3d,
             L: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    L[i] = wp.cross(Xc[i]+u[i]-about,mv[i])

def _quadrature():
    z,w = np.polynomial.legendre.leggauss(4)
    z=(z+1)/2;w=w/2
    a,b,c=np.meshgrid(z,z,z,indexing="ij")
    wa,wb,wc=np.meshgrid(w,w,w,indexing="ij")
    L=np.stack([(1-a)*(1-b)*(1-c),a,(1-a)*b,(1-a)*(1-b)*c],axis=-1).reshape(-1,4)
    weights=(6*wa*wb*wc*(1-a)**2*(1-b)).ravel()
    return L,weights

def _shape(L,order):
    if order==4:return L
    return np.concatenate([L*(2*L-1),4*L[:,_EDGES[:,0]]*L[:,_EDGES[:,1]]],axis=1)

def straight_tet10(nodes,elements):
    """Add globally shared straight edge midpoint DOFs; input is Tet4."""
    X=np.asarray(nodes,dtype=np.float64);c=np.asarray(elements)
    if (X.ndim!=2 or X.shape[1]!=3 or c.ndim!=2 or c.shape[1]!=4
            or c.dtype.kind not in "iu" or c.size==0 or c.min()<0 or c.max()>=len(X)):
        raise ValueError("valid nodes and integer Tet4 connectivity required")
    edges,inv=np.unique(np.sort(c[:,_EDGES].reshape(-1,2),axis=1),
                        axis=0,return_inverse=True)
    return np.concatenate([X,X[edges].mean(axis=1)]),np.concatenate([c,len(X)+inv.reshape(-1,6)],axis=1)

def _prepare(nodes,elements,E,nu,rho):
    X=np.array(nodes,dtype=np.float64,copy=True);raw=np.asarray(elements)
    if (X.ndim!=2 or X.shape[1]!=3 or len(X)==0 or not np.isfinite(X).all()
            or raw.ndim!=2 or raw.shape[1] not in (4,10) or raw.size==0
            or raw.dtype.kind not in "iu"):
        raise ValueError("finite nodes and integer Tet4/Tet10 connectivity required")
    if raw.max()>np.iinfo(np.int32).max or raw.min()<0 or raw.max()>=len(X):
        raise ValueError("connectivity out of range")
    c=np.array(raw,dtype=np.int32,copy=True)
    if np.any(np.diff(np.sort(c,axis=1),axis=1)==0):
        raise ValueError("repeated element node")
    if len(np.unique(np.sort(c[:,:4],axis=1),axis=0))!=len(c):
        raise ValueError("duplicate reference tetrahedron")
    if len(np.unique(c))!=len(X):raise ValueError("orphan node")
    material=np.asarray([E,nu,rho],dtype=float)
    if material.shape!=(3,) or not np.isfinite(material).all() or E<=0 or rho<=0 or not 0<=nu<=.45:
        raise ValueError("finite homogeneous E,rho>0 and 0<=nu<=.45 required")
    D=(X[c[:,1:4]]-X[c[:,0,None]]).transpose(0,2,1)
    det=np.linalg.det(D);scale=np.max(np.linalg.norm(D,axis=1),axis=1)
    if np.any(det<=64*np.finfo(float).eps*scale**3):
        raise ValueError("positive nondegenerate reference tetrahedra required")
    if c.shape[1]==10:
        mid=X[c[:,4:]];target=X[c[:,:4]][:,_EDGES].mean(axis=2)
        if np.any(np.linalg.norm(mid-target,axis=2)>1e-11*scale[:,None]):
            raise ValueError("curved reference Tet10 unsupported; edge midpoints required")
        edge_pairs=np.sort(c[:,:4][:,_EDGES].reshape(-1,2),axis=1)
        order=np.lexsort((edge_pairs[:,1],edge_pairs[:,0]))
        same=np.all(np.diff(edge_pairs[order],axis=0)==0,axis=1)
        if np.any(np.diff(c[:,4:].ravel()[order])[same]!=0):
            raise ValueError("nonconforming Tet10 edge midpoint DOFs")
    faces=np.sort(c[:,:4][:,np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])].reshape(-1,3),axis=1)
    if np.max(np.unique(faces,axis=0,return_counts=True)[1])>2:
        raise ValueError("nonmanifold reference mesh")
    g=np.empty((len(c),4,3));g[:,1:]=np.linalg.inv(D);g[:,0]=-g[:,1:].sum(axis=1)
    L,w=_quadrature();N=_shape(L,c.shape[1])
    mass=np.einsum("q,qa,qb->ab",w,N,N)
    if c.shape[1]==4:
        L=np.full((1,4),.25);w=np.ones(1);gradients=g[:,None]
    else:
        gradients=np.concatenate([(4*L[None,:,:,None]-1)*g[:,None],
            4*(L[None,:,_EDGES[:,0],None]*g[:,None,_EDGES[:,1]]
               +L[None,:,_EDGES[:,1],None]*g[:,None,_EDGES[:,0]])],axis=2)
    volume=det/6;weights=volume[:,None]*w;emass=rho*volume
    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    C=2*mu+3*lam+max(lam*(3*_STRETCH_HI-3)-2*mu,0)/_STRETCH_LO
    rates=[]
    for e in range(len(c)):
        laplace=np.einsum("q,qai,qbi->ab",weights[e],gradients[e],gradients[e])
        rates.append(C*eigh(laplace,emass[e]*mass,eigvals_only=True)[-1])
    omega2=float(max(rates))
    if not np.isfinite(omega2) or omega2<=0:raise ValueError("invalid spectral bound")
    counts=np.bincount(c.ravel(),minlength=len(X));ptr=np.r_[0,np.cumsum(counts)].astype(np.int32)
    order=np.argsort(c.ravel(),kind="stable")
    elem=(order//c.shape[1]).astype(np.int32);local=(order%c.shape[1]).astype(np.int32)
    diag=np.zeros(len(X));np.add.at(diag,c.ravel(),(emass[:,None]*np.diag(mass)).ravel())
    return X,c,gradients,weights,mass,emass,diag,ptr,elem,local,lam,mu,2/np.sqrt(omega2)


class ConsistentTetSolid:
    """Choose explicitly instead of FemSolid; all dynamic arrays stay on-device.

    Forces are nodal forces, not accelerations. step() accepts a constant array
    or a read-only callable f_ext(u_device, full_time). Velocity-dependent
    forces, contact and driven constraints are unsupported. Callbacks must not
    mutate solver arrays; supply forcing again after loading a checkpoint.
    Scalar PCG reductions synchronize to host; this is not CUDA graph captured.
    """
    checkpoint_version=1

    def __init__(self,nodes,elements,*,E,nu,rho,device=None,fixed_nodes=None,
                 pcg_rtol=1e-11,pcg_maxiter=200):
        if not np.isfinite(pcg_rtol) or not 0<pcg_rtol<=1e-8:
            raise ValueError("pcg_rtol must be finite in (0,1e-8]")
        if isinstance(pcg_maxiter,bool) or not isinstance(pcg_maxiter,(int,np.integer)) or pcg_maxiter<1:
            raise ValueError("pcg_maxiter must be a positive integer")
        values=_prepare(nodes,elements,E,nu,rho)
        (X,c,grad,weights,base,emass,diag,ptr,elem,local,self.lam,self.mu,self._dtcrit)=values
        self.device=wp.get_device(device)
        self.n_node=len(X);self.n_elem=len(c);self.order=c.shape[1]
        self.n_quadrature=weights.shape[1]
        self.pcg_rtol=float(pcg_rtol);self.pcg_maxiter=int(pcg_maxiter)
        fixed=np.zeros(len(X),dtype=np.int32)
        if fixed_nodes is not None:
            ids=np.asarray(list(fixed_nodes))
            if ids.size:
                if ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=len(X):
                    raise ValueError("invalid fixed node indices")
                fixed[ids]=1
        self._fixed_host=fixed.astype(bool)
        self._X_host=X;self._conn_host=c
        self._grad_host=grad;self._weights_host=weights
        self._base_mass_host=base;self._element_mass_host=emass
        self._origin=X.mean(axis=0)
        self.E=float(E);self.nu=float(nu);self.rho=float(rho)
        def upload(x,dtype):return wp.array(x,dtype=dtype,device=self.device)
        self._Xc=upload(X-self._origin,wp.vec3d)
        self._conn=upload(c,wp.int32);self._grad=upload(grad,wp.vec3d)
        self._weights=upload(weights,wp.float64)
        self._mass_base=upload(base,wp.float64);self._emass=upload(emass,wp.float64)
        self._diag=upload(diag,wp.float64);self._fixed=upload(fixed,wp.int32)
        self._ptr=upload(ptr,wp.int32);self._elem=upload(elem,wp.int32);self._local=upload(local,wp.int32)
        def vec():return wp.zeros(len(X),dtype=wp.vec3d,device=self.device)
        self.u=vec();self.v=vec()
        self._trial_u=vec();self._trial_v=vec();self._vh=vec()
        self._fint=vec();self._rhs_buffer=vec();self._external_zero=vec()
        self._sol=vec();self._r=vec();self._z=vec();self._p=vec();self._ap=vec();self._b=vec()
        self._mv=vec();self._angular=vec()
        self._bad=wp.zeros(1,dtype=wp.int32,device=self.device)
        self._P=wp.zeros(weights.shape,dtype=wp.mat33d,device=self.device)
        self._sigma=wp.zeros(weights.shape,dtype=wp.mat33d,device=self.device)
        self._energy=wp.zeros(weights.shape,dtype=wp.float64,device=self.device)
        self._fe=wp.zeros((len(c),self.order),dtype=wp.vec3d,device=self.device)
        self.time=0.;self.step_count=0
        self.last_mass_solve={};self.last_step_solves=()
        digest=hashlib.sha256()
        for data in [X,c,fixed]:
            digest.update(str(data.shape).encode());digest.update(data.tobytes())
        options=json.dumps(dict(E=self.E,nu=self.nu,rho=self.rho,order=self.order,
            pcg_rtol=self.pcg_rtol,pcg_maxiter=self.pcg_maxiter,stretch=[.9,1.1],
            quadrature=self.n_quadrature,velocity_layer="integer",integrator="velocity_verlet_v1"),sort_keys=True)
        digest.update(options.encode());self._signature=digest.hexdigest()
        for host in [self._X_host,self._conn_host,self._grad_host,self._weights_host,self._base_mass_host,self._element_mass_host,self._fixed_host]:
            host.setflags(write=False)

    def _launch(self,kernel,dim,args):
        wp.launch(kernel,dim=dim,inputs=args,device=self.device)

    def _check_finite(self,x):
        self._bad.zero_()
        self._launch(_finite_check,self.n_node,[x,self._bad])
        if int(self._bad.numpy()[0]):raise ValueError("nonfinite vector field")

    def _field(self,x):
        if isinstance(x,wp.array):
            if x.device!=self.device or x.dtype!=wp.vec3d or x.shape!=(self.n_node,) or not x.is_contiguous:
                raise ValueError("device field must be contiguous vec3d on the solver device")
            self._check_finite(x)
            return x
        h=np.asarray(x,dtype=np.float64)
        if h.shape!=(self.n_node,3) or not np.isfinite(h).all():
            raise ValueError("finite (n_node,3) vector field required")
        return wp.array(h,dtype=wp.vec3d,device=self.device)

    def _mass(self,x,out,projected=False):
        self._launch(_mass_apply,self.n_node,[x,self._conn,self._ptr,self._elem,self._local,
            self._emass,self._mass_base,self._fixed,int(projected),out])

    def mass_action(self,field):
        """Return M*field on-device, including constrained rows."""
        x=self._field(field)
        out=wp.empty(self.n_node,dtype=wp.vec3d,device=self.device)
        self._mass(x,out)
        return out

    def _solve(self,rhs):
        self._launch(_project_rhs,self.n_node,[rhs,self._fixed,self._b])
        wp.copy(self._r,self._b);self._sol.zero_()
        b2=float(wp.utils.array_inner(self._b,self._b))
        if not np.isfinite(b2):raise ConsistentSolveError("nonfinite RHS norm")
        if b2==0:
            self.last_mass_solve=dict(iterations=0,true_relative_residual=0.)
            return self._sol
        target=self.pcg_rtol**2*b2
        self._launch(_precondition,self.n_node,[self._r,self._diag,self._z])
        wp.copy(self._p,self._z);rz=float(wp.utils.array_inner(self._r,self._z))
        for iteration in range(1,self.pcg_maxiter+1):
            self._mass(self._p,self._ap,True)
            pap=float(wp.utils.array_inner(self._p,self._ap))
            if not np.isfinite(pap) or pap<=0 or not np.isfinite(rz) or rz<=0:
                raise ConsistentSolveError("PCG lost positive-definite arithmetic")
            alpha=rz/pap
            self._launch(_axpy,self.n_node,[self._sol,self._p,alpha,self._sol])
            self._launch(_axpy,self.n_node,[self._r,self._ap,-alpha,self._r])
            r2=float(wp.utils.array_inner(self._r,self._r))
            restart=False
            if r2<=target or iteration%30==0 or iteration==self.pcg_maxiter:
                self._mass(self._sol,self._ap,True)
                self._launch(_axpy,self.n_node,[self._b,self._ap,-1.,self._r])
                r2=float(wp.utils.array_inner(self._r,self._r))
                if np.isfinite(r2) and r2<=target:
                    self.last_mass_solve=dict(iterations=iteration,true_relative_residual=float(np.sqrt(r2/b2)))
                    return self._sol
                restart=True
            self._launch(_precondition,self.n_node,[self._r,self._diag,self._z])
            next_rz=float(wp.utils.array_inner(self._r,self._z))
            if restart:wp.copy(self._p,self._z)
            else:self._launch(_axpy,self.n_node,[self._z,self._p,next_rz/rz,self._p])
            rz=next_rz
        raise ConsistentSolveError(f"PCG failed after {self.pcg_maxiter} iterations, true relative residual {np.sqrt(r2/b2):.3g}")

    def solve_mass(self,force):
        """Solve projected M_ff*a_f=f_f; returns a host snapshot."""
        rhs=self._field(force)
        return self._solve(rhs).numpy()

    def _response(self,u):
        self._bad.zero_()
        self._launch(_constitutive,(self.n_elem,self.n_quadrature),
            [u,self._conn,self._grad,self._weights,self.lam,self.mu,
             float(COROTATIONAL_POLAR_TOLERANCE),self._bad,self._P,self._sigma,self._energy])
        code=int(self._bad.numpy()[0])
        if code:
            raise ConsistentSolveError({1:"nonpositive/nonfinite deformation Jacobian",
                2:"unqualified polar decomposition",3:"stretch outside certified Gershgorin envelope [.9,1.1]"}[code])
        self._launch(_element_forces,(self.n_elem,self.order),[self._P,self._grad,self._weights,self._fe])
        self._launch(_gather_force,self.n_node,[self._fe,self._ptr,self._elem,self._local,self._fint])

    def internal_force(self):
        self._response(self.u)
        return self._fint.numpy()

    def element_stresses(self):
        """Raw Cauchy stress at actual integration points: (element,q,3,3)."""
        self._response(self.u)
        return self._sigma.numpy()

    def stable_dt(self,safety=.8):
        if not np.isfinite(safety) or not 0<safety<=1:
            raise ValueError("safety must be finite in (0,1]")
        return float(safety*self._dtcrit)

    def _external(self,f,u,t):
        if f is None:return self._external_zero
        return self._field(f(u,t) if callable(f) else f)

    def step(self,dt,f_ext=None):
        """Commit one full-velocity Verlet step or raise without state advance."""
        h=float(dt)
        if not np.isfinite(h) or h<=0 or h>self._dtcrit*(1+1e-14):
            raise ValueError("dt outside positive certified tangent CFL bound")
        next_time=self.time+h
        if not np.isfinite(next_time) or next_time<=self.time:raise ValueError("unrepresentable next time")
        self._response(self.u)
        f0=self._external(f_ext,self.u,self.time)
        self._launch(_rhs,self.n_node,[f0,self._fint,self._fixed,self._rhs_buffer])
        a0=self._solve(self._rhs_buffer);first=self.last_mass_solve.copy()
        self._launch(_drift,self.n_node,[self.u,self.v,a0,h,self._fixed,self._trial_u,self._vh])
        self._response(self._trial_u)
        f1=self._external(f_ext,self._trial_u,next_time)
        self._launch(_rhs,self.n_node,[f1,self._fint,self._fixed,self._rhs_buffer])
        a1=self._solve(self._rhs_buffer);second=self.last_mass_solve.copy()
        self._launch(_axpy,self.n_node,[self._vh,a1,.5*h,self._trial_v])
        self._check_finite(self._trial_v)
        wp.copy(self.u,self._trial_u);wp.copy(self.v,self._trial_v)
        self.time=next_time;self.step_count+=1
        self.last_step_solves=(first,second)

    def set_state(self,displacement,velocity,*,time=0.,step_count=0):
        u=np.asarray(displacement,dtype=np.float64);v=np.asarray(velocity,dtype=np.float64)
        if (u.shape!=(self.n_node,3) or v.shape!=u.shape or not np.isfinite(u).all()
                or not np.isfinite(v).all() or not np.isfinite(time) or time<0
                or isinstance(step_count,bool) or not isinstance(step_count,(int,np.integer)) or step_count<0):
            raise ValueError("invalid complete integer-layer state")
        if np.any(u[self._fixed_host]!=0) or np.any(v[self._fixed_host]!=0):
            raise ValueError("fixed nodes require zero displacement and velocity")
        trial=self._field(u);vv=self._field(v)
        self._response(trial)
        wp.copy(self.u,trial);wp.copy(self.v,vv)
        self.time=float(time);self.step_count=int(step_count)
        self.last_step_solves=()

    def positions(self):return self._X_host+self.u.numpy()
    def displacements(self):return self.u.numpy()
    def velocities(self):return self.v.numpy()

    def observe(self,*,about=None):
        """Energy and momenta use the same consistent M as acceleration."""
        point=self._origin if about is None else np.asarray(about,dtype=float)
        if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError("finite angular origin required")
        self._response(self.u);self._mass(self.v,self._mv)
        kinetic=.5*float(wp.utils.array_inner(self.v,self._mv))
        strain=float(wp.utils.array_sum(self._energy))
        self._launch(_momenta,self.n_node,[self._Xc,self.u,self._mv,wp.vec3d(*(point-self._origin)),self._angular])
        return dict(time=self.time,step_count=self.step_count,velocity_layer="integer",
            kinetic_energy=kinetic,strain_energy=strain,total_energy=kinetic+strain,
            linear_momentum=np.asarray(wp.utils.array_sum(self._mv)),
            angular_momentum=np.asarray(wp.utils.array_sum(self._angular)),
            angular_momentum_about=point.copy())

    def save_checkpoint(self,path):
        """Create checkpoint without overwriting an existing file."""
        u=self.u.numpy();v=self.v.numpy()
        metadata=dict(version=self.checkpoint_version,signature=self._signature,
            time=self.time,step_count=self.step_count,velocity_layer="integer",
            integrator="velocity_verlet_v1",state_sha256=hashlib.sha256(u.tobytes()+v.tobytes()).hexdigest())
        metadata["payload_sha256"]=hashlib.sha256(
            json.dumps(metadata,sort_keys=True,separators=(",",":")).encode()
            +u.tobytes()+v.tobytes()).hexdigest()
        with pathlib.Path(path).open("xb") as stream:
            np.savez_compressed(stream,u=u,v=v,metadata=json.dumps(metadata,sort_keys=True))

    def load_checkpoint(self,path):
        """Validate fully before commit; forcing remains the caller's input."""
        with np.load(path,allow_pickle=False) as data:
            if set(data.files)!={"u","v","metadata"}:raise ValueError("invalid checkpoint fields")
            u=data["u"];v=data["v"];metadata=json.loads(str(data["metadata"].item()))
        required={"version","signature","time","step_count","velocity_layer",
                  "integrator","state_sha256","payload_sha256"}
        if not isinstance(metadata,dict) or set(metadata)!=required:
            raise ValueError("invalid checkpoint metadata fields")
        claimed=metadata.pop("payload_sha256")
        payload=hashlib.sha256(
            json.dumps(metadata,sort_keys=True,separators=(",",":")).encode()
            +u.tobytes()+v.tobytes()).hexdigest()
        if claimed!=payload:raise ValueError("checkpoint metadata/state checksum mismatch")
        if (metadata.get("version")!=self.checkpoint_version or metadata.get("signature")!=self._signature
                or metadata.get("velocity_layer")!="integer"
                or metadata.get("integrator")!="velocity_verlet_v1"
                or u.dtype!=np.float64 or v.dtype!=np.float64):
            raise ValueError("incompatible checkpoint model, options or time convention")
        checksum=hashlib.sha256(u.tobytes()+v.tobytes()).hexdigest()
        if metadata.get("state_sha256")!=checksum:raise ValueError("checkpoint state checksum mismatch")
        self.set_state(u,v,time=metadata["time"],step_count=metadata["step_count"])
