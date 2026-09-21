"""S31 experimental Q2 reference-face plane penalty with clipped inner integration.
All six boundary orientations. Fixed positive outer Gauss; quadratic gap roots
split the inner interval, then 3-point Gauss is exact on each negative segment.
Outer integration is approximate and requires a separate 7/11/15 refinement.
"""
import math
import numpy as np
import warp as wp
from ._hex27_gll import Hex27
@wp.func
def basis(z:wp.float64,i:int):
    v=wp.float64(1.0)-z*z
    if i==0:v=wp.float64(.5)*z*(z-wp.float64(1.0))
    if i==2:v=wp.float64(.5)*z*(z+wp.float64(1.0))
    return v
@wp.func
def inner_negative_integrals(a:wp.float64,b:wp.float64,c:wp.float64,node:int):
    cuts=wp.vec4d(wp.float64(-1.0),wp.float64(1.0),wp.float64(1.0),wp.float64(1.0))
    count=int(1)
    r1=wp.float64(2.0);r2=wp.float64(2.0)
    scale=wp.max(wp.max(wp.abs(a),wp.abs(b)),wp.abs(c))
    if scale>wp.float64(0.0):
        if wp.abs(a)<=wp.float64(1.e-14)*scale:
            if wp.abs(b)>wp.float64(1.e-14)*scale:r1=-c/b
        else:
            disc=b*b-wp.float64(4.0)*a*c
            if disc>=wp.float64(0.0):
                root=wp.sqrt(disc)
                signed=root
                if b<wp.float64(0.0):signed=-root
                q=-wp.float64(.5)*(b+signed)
                if q!=wp.float64(0.0):
                    r1=q/a;r2=c/q
                else:r1=-b/(wp.float64(2.0)*a)
        if r1>wp.float64(-1.0) and r1<wp.float64(1.0):cuts[count]=r1;count=count+1
        if r2>wp.float64(-1.0) and r2<wp.float64(1.0):cuts[count]=r2;count=count+1
    cuts[count]=wp.float64(1.0)
    if count==3 and cuts[1]>cuts[2]:
        temp=cuts[1];cuts[1]=cuts[2];cuts[2]=temp
    force=wp.float64(0.0);energy=wp.float64(0.0)
    for segment in range(3):
        if segment<count:
            lo=cuts[segment];hi=cuts[segment+1]
            mid=wp.float64(.5)*(lo+hi);half=wp.float64(.5)*(hi-lo)
            if (a*mid+b)*mid+c<wp.float64(0.0):
                for qi in range(3):
                    zz=wp.float64(qi-1)*wp.sqrt(wp.float64(3.0)/wp.float64(5.0))
                    weight=wp.float64(5.0)/wp.float64(9.0)
                    if qi==1:weight=wp.float64(8.0)/wp.float64(9.0)
                    t=mid+half*zz;g=(a*t+b)*t+c
                    force=force+half*weight*g*basis(t,node)
                    energy=energy+half*weight*g*g
    return wp.vec2d(force,energy)
@wp.kernel
def face_contact(u:wp.array(dtype=wp.vec3d),X:wp.array(dtype=wp.vec3d),
                 faces:wp.array2d(dtype=wp.int32),area:wp.array(dtype=wp.float64),
                 points:wp.array(dtype=wp.float64),weights:wp.array(dtype=wp.float64),
                 kappa:wp.float64,failed:wp.array(dtype=wp.int32),
                 fc:wp.array2d(dtype=wp.float64),energy:wp.array(dtype=wp.float64)):
    f,node=wp.tid()
    if failed[0]!=2147483647:return
    ai=node//3;aj=node%3;force=wp.float64(0.0);pe=wp.float64(0.0)
    for q in range(points.shape[0]):
        t=points[q]
        ym=wp.float64(0.0);yc=wp.float64(0.0);yp=wp.float64(0.0)
        for j in range(3):
            Nj=basis(t,j)
            n0=faces[f,j];n1=faces[f,3+j];n2=faces[f,6+j]
            ym=ym+Nj*(X[n0][1]+u[n0][1])
            yc=yc+Nj*(X[n1][1]+u[n1][1])
            yp=yp+Nj*(X[n2][1]+u[n2][1])
        a=wp.float64(.5)*(ym+yp)-yc;b=wp.float64(.5)*(yp-ym);c=yc
        integ=inner_negative_integrals(a,b,c,ai)
        force=force+weights[q]*basis(t,aj)*integ[0]
        pe=pe+weights[q]*integ[1]
    value=kappa*area[f]/wp.float64(4.0)
    fc[f,node]=value*force
    if node==0:energy[f]=wp.float64(.5)*value*pe
    if not wp.isfinite(force) or not wp.isfinite(pe):wp.atomic_min(failed,0,-2)
@wp.kernel
def add_contact(fc:wp.array2d(dtype=wp.float64),offsets:wp.array(dtype=wp.int32),
                indices:wp.array(dtype=wp.int32),failed:wp.array(dtype=wp.int32),
                total:wp.array(dtype=wp.vec3d),contact:wp.array(dtype=wp.float64)):
    n=wp.tid()
    if failed[0]!=2147483647:return
    f=wp.float64(0.0)
    for j in range(offsets[n],offsets[n+1]):
        idx=indices[j];f=f+fc[idx//9,idx%9]
    value=total[n];value[1]=value[1]+f;total[n]=value;contact[n]=f
def boundary_faces(s):
    faces=[];areas=[];owners=[];orientations=[]
    local=np.indices((3,3,3)).reshape(3,-1).T
    # inner direction follows reference y on sides and x on bottom/top.
    for axis,inner,outer in [(0,1,2),(1,0,2),(2,1,0)]:
      for side in [0,2]:
       cells=np.flatnonzero(s.cells[:,axis]==(0 if side==0 else s.counts[axis]-1))
       ids=[]
       for i in range(3):
        for j in range(3):
         v=np.zeros(3,dtype=int);v[axis]=side;v[inner]=i;v[outer]=j
         ids.append(v[0]*9+v[1]*3+v[2])
       for e in cells:
        faces.append(s.conn[e,ids]);areas.append(s.h[inner]*s.h[outer]);owners.append(e)
        orientations.append((axis,side,inner,outer))
    return np.array(faces),np.array(areas),np.array(owners),np.array(orientations)
class Hex27Plane(Hex27):
    def __init__(self,*args,kappa=1e8,outer_order=7,**kwargs):
        super().__init__(*args,**kwargs)
        if not np.isfinite(kappa) or kappa<0:raise ValueError("finite nonnegative kappa")
        if not isinstance(outer_order,int) or not 3<=outer_order<=31:raise ValueError("outer Gauss order3..31")
        self.kappa=float(kappa);self.outer_order=outer_order
        self.faces,self.face_areas,self.face_owners,self.face_orientations=boundary_faces(self)
        self.nface=len(self.faces)
        self.ref=self._arr(self.nodes,wp.vec3d);self.face=self._arr(self.faces,wp.int32)
        self.area=self._arr(self.face_areas,wp.float64)
        q,w=np.polynomial.legendre.leggauss(outer_order)
        self.q=self._arr(q,wp.float64);self.w=self._arr(w,wp.float64)
        self.fc=self._zeros((self.nface,9),wp.float64);self.contact_energy=self._zeros(self.nface,wp.float64)
        self.contact_gradient=self._zeros(self.nn,wp.float64)
        counts=np.bincount(self.faces.ravel(),minlength=self.nn)
        offsets=np.r_[0,counts.cumsum()].astype(np.int32)
        indices=np.argsort(self.faces.ravel(),kind="stable").astype(np.int32)
        self.contact_offsets=self._arr(offsets,wp.int32);self.contact_indices=self._arr(indices,wp.int32)
        # Fully active exact face Hessians on all6faces of an isolated cell
        # dominate any actual boundary subset and partially active clipped rule.
        z,w=np.polynomial.legendre.leggauss(3)
        N=np.array([.5*z*(z-1),1-z*z,.5*z*(z+1)]).T
        A=np.einsum("qi,q,qj->ij",N,w,N)
        H=np.zeros((27,27))
        for axis in range(3):
         other=[i for i in range(3) if i!=axis]
         Hface=self.kappa*self.h[other[0]]*self.h[other[1]]/4*np.kron(A,A)
         for side in [0,2]:
          ids=[]
          for i in range(3):
           for j in range(3):
            v=[0,0,0];v[axis]=side;v[other[0]]=i;v[other[1]]=j
            ids.append(9*v[0]+3*v[1]+v[2])
          H[np.ix_(ids,ids)]+=Hface
        W=np.einsum("i,j,k->ijk",[1,4,1],[1,4,1],[1,4,1]).ravel()/216
        me=self.rho*self.vol*W
        self.contact_lambda_bound=float(np.linalg.eigvalsh(H/np.sqrt(me[:,None]*me[None,:]))[-1])
        self.bulk_dtcrit=self.dtcrit
        self.dtcrit=2/math.sqrt(self.lambda_bound+self.contact_lambda_bound)
    def _stress(self,u):
        super()._stress(u)
        wp.launch(face_contact,dim=(self.nface,9),inputs=[u,self.ref,self.face,self.area,self.q,self.w,
         self.kappa,self.failed,self.fc,self.contact_energy],device=self.device)
    def _forces(self):
        super()._forces()
        wp.launch(add_contact,dim=self.nn,inputs=[self.fc,self.contact_offsets,self.contact_indices,
         self.failed,self.force,self.contact_gradient],device=self.device)
    def diagnostics(self):
        d=super().diagnostics()
        d["contact_potential_j"]=float(self.contact_energy.numpy().sum())
        d["contact_force_n"]=float(-self.contact_gradient.numpy().sum())
        return d
