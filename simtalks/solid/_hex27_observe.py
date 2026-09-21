"""Bounded GPU history for the S31 experiment; outputs every accepted time step.
All-time momentum/energy/contact force; 27 fixed material points every2us.
"""
import numpy as np
import warp as wp
from ._hex27_gll import _identity33d,_proper_polar_rotation64,shape_grad

@wp.kernel
def nodal_metrics(v:wp.array(dtype=wp.vec3d),force:wp.array(dtype=wp.vec3d),
                  inv:wp.array(dtype=wp.float64),fixed:wp.array(dtype=wp.int32),dt:wp.float64,
                  momentum:wp.array(dtype=wp.vec3d),ke:wp.array(dtype=wp.float64)):
    i=wp.tid()
    vel=v[i]-wp.float64(.5)*dt*inv[i]*force[i]
    if fixed[i]!=0:vel=wp.vec3d(wp.float64(0.0))
    momentum[i]=vel/inv[i]
    ke[i]=wp.float64(.5)*wp.dot(vel,vel)/inv[i]

@wp.kernel
def scalar_row(accepted:wp.array(dtype=wp.int32),failed:wp.array(dtype=wp.int32),
               momentum:wp.array(dtype=wp.vec3d),ke:wp.array(dtype=wp.float64),
               pe:wp.array(dtype=wp.float64),contact:wp.array(dtype=wp.float64),
               force:wp.array(dtype=wp.float64),base:wp.array(dtype=wp.int32),out:wp.array2d(dtype=wp.float64)):
    row=accepted[0]-base[0]
    if failed[0]!=2147483647:return
    if row<0 or row>=out.shape[0]:wp.atomic_min(failed,0,-3);return
    for j in range(3):out[row,j]=momentum[0][j]
    out[row,3]=ke[0];out[row,4]=pe[0];out[row,5]=contact[0];out[row,6]=-force[0]

@wp.kernel
def probe_row(u:wp.array(dtype=wp.vec3d),conn:wp.array2d(dtype=wp.int32),
              elem:wp.array(dtype=wp.int32),grads:wp.array2d(dtype=wp.vec3d),
              lam:wp.float64,mu:wp.float64,accepted:wp.array(dtype=wp.int32),
              failed:wp.array(dtype=wp.int32),stride:int,base:wp.array(dtype=wp.int32),
              out:wp.array2d(dtype=wp.mat33d)):
    q=wp.tid();step=accepted[0]
    if failed[0]!=2147483647 or step%stride!=0:return
    first=base[0]//stride
    if base[0]%stride!=0:first=first+1
    row=step//stride-first
    if row<0 or row>=out.shape[0]:wp.atomic_min(failed,0,-3);return
    e=elem[q];H=wp.mat33d(wp.float64(0.0));origin=u[conn[e,0]]
    for a in range(27):H=H+wp.outer(u[conn[e,a]]-origin,grads[q,a])
    F=_identity33d()+H;J=wp.determinant(F)
    if not wp.isfinite(J) or J<=wp.float64(0.0):wp.atomic_min(failed,0,e);return
    R=_proper_polar_rotation64(F)
    U=wp.float64(.5)*(wp.transpose(R)*F+wp.transpose(F)*R)
    eps=U-_identity33d()
    P=R*(wp.float64(2.0)*mu*eps+lam*wp.trace(eps)*_identity33d())
    out[row,q]=(P*wp.transpose(F))/J

class ChunkObserver:
 def __init__(self,s,capacity,stride,points,base=0):
  steps=capacity-1
  if not isinstance(steps,int) or steps<0 or not isinstance(stride,int) or stride<1:
   raise ValueError("positive integer history capacity and stride required")
  if s.dt is None:raise ValueError("initialize solver first")
  self.base=s._arr([base],wp.int32)
  self.s=s;self.steps=steps;self.stride=stride
  loc=np.minimum(np.floor(points/s.h).astype(int),s.counts-1)
  if np.any(loc<0) or np.any(points>s.lengths):raise ValueError("points outside block")
  ids=np.ravel_multi_index(loc.T,tuple(s.counts))
  z=2*(points-loc*s.h)/s.h-1
  self.ids=s._arr(ids,wp.int32);self.grads=s._arr(shape_grad(z,s.h),wp.vec3d)
  self.momentum=s._zeros(s.nn,wp.vec3d);self.ke=s._zeros(s.nn,wp.float64)
  self.p_sum=s._zeros(1,wp.vec3d);self.ke_sum=s._zeros(1,wp.float64)
  self.pe_sum=s._zeros(1,wp.float64);self.ce_sum=s._zeros(1,wp.float64)
  self.cf_sum=s._zeros(1,wp.float64)
  self.scalars=s._zeros((steps+1,7),wp.float64)
  self.probes=s._zeros(((capacity+stride-1)//stride+1,len(points)),wp.mat33d)
  self.points=points;self.graphs={}
  if base==0:self.enqueue();s.check()
 def enqueue(self):
  s=self.s
  wp.launch(nodal_metrics,s.nn,inputs=[s.v,s.force,s.invmass,s.fix,s.dt,self.momentum,self.ke],device=s.device)
  wp.utils.array_sum(self.momentum,out=self.p_sum)
  wp.utils.array_sum(self.ke,out=self.ke_sum)
  wp.utils.array_sum(s.energy_q,out=self.pe_sum)
  wp.utils.array_sum(s.contact_energy,out=self.ce_sum)
  wp.utils.array_sum(s.contact_gradient,out=self.cf_sum)
  wp.launch(scalar_row,1,inputs=[s.accepted,s.failed,self.p_sum,self.ke_sum,self.pe_sum,self.ce_sum,self.cf_sum,self.base,self.scalars],device=s.device)
  wp.launch(probe_row,len(self.points),inputs=[s.u,s.c,self.ids,self.grads,s.lam,s.mu,s.accepted,s.failed,self.stride,self.base,self.probes],device=s.device)
 def advance(self,steps):
  # The public runner bounds accepted rows before launching a trial.
  if self.s.device.is_cuda:
   if steps not in self.graphs:
    self.graphs.clear()
    with wp.ScopedCapture(device=self.s.device) as cap:
     for _ in range(steps):self.s.step();self.enqueue()
    self.graphs[steps]=cap.graph
   wp.capture_launch(self.graphs[steps])
  else:
   for _ in range(steps):self.s.step();self.enqueue()
  self.s.check()
