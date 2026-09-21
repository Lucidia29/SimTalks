"""Exact conservative reference-triangle penalty contact, FP64 on device.

Uc = kappa/2 * integral p_+^2 dA0. Nodal forces integrate N_i*p_+.
The plane normal is global; reference areas are fixed. One thread per face,
at most two positively integrated subtriangles, atomic nodal force assembly.
"""
import numpy as np
import warp as wp
from .device_contact import _clear_and_validate


@wp.func
def _fragment(b0: wp.vec3d, b1: wp.vec3d, b2: wp.vec3d,
              q: wp.vec3d, area_k: wp.float64):
    # Original barycentric coordinates at fragment vertices. The determinant
    # gives reference area ratio, independent of deformed face area.
    d1 = b1-b0
    d2 = b2-b0
    ak = area_k * wp.abs(d1[1]*d2[2]-d1[2]*d2[1])
    qs = q[0]+q[1]+q[2]
    load = ak/wp.float64(12.) * ((b0+b1+b2)*qs + b0*q[0]+b1*q[1]+b2*q[2])
    energy = ak/wp.float64(24.) * (qs*qs+wp.dot(q,q))
    return wp.vec4d(load[0],load[1],load[2],energy)


@wp.kernel
def _surface(x: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32),
             area: wp.array(dtype=wp.float64), kappa: wp.float64,
             point: wp.vec3d, normal: wp.vec3d,
             force: wp.array(dtype=wp.vec3d), energy: wp.array(dtype=wp.float64),
             penetration: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32)):
    e=wp.tid()
    p=wp.vec3d(wp.float64(0.))
    count=int(0)
    positive=int(0)
    negative=int(0)
    for j in range(3):
        p[j]=-wp.dot(x[faces[e,j]]-point,normal)
        if p[j]>wp.float64(0.):
            count+=1
            positive=j
        else:
            negative=j
    result=wp.vec4d(wp.float64(0.))
    basis=wp.mat33d(wp.float64(1.),wp.float64(0.),wp.float64(0.),
                    wp.float64(0.),wp.float64(1.),wp.float64(0.),
                    wp.float64(0.),wp.float64(0.),wp.float64(1.))
    if count==3:
        result=_fragment(basis[0],basis[1],basis[2],p,kappa*area[e])
    elif count==1:
        i=positive
        j=(i+1)%3
        k=(i+2)%3
        bj=basis[i]+(p[i]/(p[i]-p[j]))*(basis[j]-basis[i])
        bk=basis[i]+(p[i]/(p[i]-p[k]))*(basis[k]-basis[i])
        result=_fragment(basis[i],bj,bk,wp.vec3d(p[i],wp.float64(0.),wp.float64(0.)),kappa*area[e])
    elif count==2:
        a=negative
        b=(a+1)%3
        c=(a+2)%3
        bc=basis[c]+(p[c]/(p[c]-p[a]))*(basis[a]-basis[c])
        bb=basis[b]+(p[b]/(p[b]-p[a]))*(basis[a]-basis[b])
        result=_fragment(basis[b],basis[c],bc,wp.vec3d(p[b],p[c],wp.float64(0.)),kappa*area[e])
        result+=_fragment(basis[b],bc,bb,wp.vec3d(p[b],wp.float64(0.),wp.float64(0.)),kappa*area[e])
    for j in range(3):
        wp.atomic_add(force,faces[e,j],result[j]*normal)
    energy[e]=result[3]
    penetration[e]=wp.max(wp.float64(0.),wp.max(p[0],wp.max(p[1],p[2])))
    active[e]=int(count>0)


class DeviceSurfacePlaneContact:
    """Fixed topology and reference areas; evaluate enqueues, snapshot reads."""
    def __init__(self, reference, faces, *, kappa, point=(0.,0.,0.),
                 normal=(0.,1.,0.), device="cuda:0"):
        X=np.asarray(reference,dtype=np.float64)
        f=np.asarray(faces)
        p=np.asarray(point,dtype=np.float64); n=np.asarray(normal,dtype=np.float64)
        if X.ndim!=2 or X.shape[1]!=3 or len(X)<3 or not np.isfinite(X).all():
            raise ValueError("finite reference (N,3) required")
        if f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in "iu":
            raise ValueError("nonempty integer faces (F,3) required")
        if np.any(f<0) or np.any(f>=len(X)):
            raise ValueError("face index out of range")
        keys=np.sort(f,axis=1)
        if np.any(np.diff(keys,axis=1)==0) or len(np.unique(keys,axis=0))!=len(f):
            raise ValueError("repeated vertex or duplicate face")
        area=.5*np.linalg.norm(np.cross(X[f[:,1]]-X[f[:,0]],X[f[:,2]]-X[f[:,0]]),axis=1)
        if not np.isfinite(area).all() or np.any(area<=0):
            raise ValueError("degenerate reference face")
        if not np.isscalar(kappa) or not np.isfinite(kappa) or kappa<=0:
            raise ValueError("positive finite kappa required")
        if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(n).all():
            raise ValueError("finite plane three-vectors required")
        length=np.linalg.norm(n)
        if not np.isfinite(length) or length<=0:
            raise ValueError("finite nonzero plane normal required")
        self.n_node=len(X); self.n_face=len(f)
        self.device=wp.get_device(device)
        self.faces=wp.array(f.astype(np.int32),dtype=wp.int32,device=self.device)
        self.area=wp.array(area,dtype=wp.float64,device=self.device)
        self.point=wp.vec3d(*p);self.normal=wp.vec3d(*(n/length));self.kappa=float(kappa)
        self.forces=wp.empty(self.n_node,dtype=wp.vec3d,device=self.device)
        self.invalid=wp.empty(self.n_node,dtype=wp.int32,device=self.device)
        self.energy=wp.empty(self.n_face,dtype=wp.float64,device=self.device)
        self.penetration=wp.empty(self.n_face,dtype=wp.float64,device=self.device)
        self.active=wp.empty(self.n_face,dtype=wp.int32,device=self.device)
        self._evaluated=False

    def evaluate(self, positions):
        if not isinstance(positions,wp.array) or positions.dtype!=wp.vec3d:
            raise TypeError("positions must be Warp vec3d")
        if positions.shape!=(self.n_node,) or positions.device!=self.device or not positions.is_contiguous:
            raise ValueError("positions shape/device/layout mismatch")
        wp.launch(_clear_and_validate,self.n_node,
                  inputs=[positions,self.forces,self.invalid],device=self.device)
        wp.launch(_surface,self.n_face,inputs=[positions,self.faces,self.area,wp.float64(self.kappa),
                  self.point,self.normal,self.forces,self.energy,self.penetration,self.active],device=self.device)
        self._evaluated=True
        return self.forces

    def snapshot(self):
        if not self._evaluated:
            raise RuntimeError("evaluate must precede snapshot")
        if np.any(self.invalid.numpy()):
            raise ValueError("nonfinite dynamic positions")
        force=self.forces.numpy();energy=self.energy.numpy();pen=self.penetration.numpy()
        if not all(np.isfinite(a).all() for a in (force,energy,pen)):
            raise FloatingPointError("nonfinite surface response")
        return dict(forces=force,total_force=force.sum(axis=0),contact_energy=float(energy.sum()),
                    max_penetration=float(pen.max()),active_faces=int(self.active.numpy().sum()))
