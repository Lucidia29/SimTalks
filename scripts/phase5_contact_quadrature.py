"""Exact reference-triangle penalty integrals for Phase5 diagnostics, not a solver kernel."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.weighted_contact_model import mesh,geometry,nominal_state,KAPPA

def triangle_integrals(reference, penetration):
    """Return integral p+ dA and integral (p+)^2 dA on a linear triangle."""
    X=np.asarray(reference,dtype=float);p=np.asarray(penetration,dtype=float)
    if X.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(X).all() or not np.isfinite(p).all():
        raise ValueError("finite triangle coordinates and scalar penetration required")
    if np.linalg.norm(np.cross(X[1]-X[0],X[2]-X[0]))<=0:
        raise ValueError("degenerate reference triangle")
    # Clip in reference coordinates: current y is linear in barycentric coordinates.
    polygon=[]
    for i in range(3):
        a,b=X[i],X[(i+1)%3];pa,pb=p[i],p[(i+1)%3]
        if pa>0:polygon.append((a,pa))
        if (pa>0)!=(pb>0):
            s=pa/(pa-pb)
            polygon.append((a+s*(b-a),0.))
    if len(polygon)<3:return 0.,0.
    first=second=0.
    for j in range(1,len(polygon)-1):
        vertices=[polygon[0],polygon[j],polygon[j+1]]
        z=np.array([v[0] for v in vertices]);q=np.array([v[1] for v in vertices])
        area=.5*np.linalg.norm(np.cross(z[1]-z[0],z[2]-z[0]))
        first+=area*q.sum()/3.
        second+=area*(q@q+q[0]*q[1]+q[1]*q[2]+q[2]*q[0])/6.
    return float(first),float(second)

def surface_integrals(reference,boundary,penetration,kappa):
    X=np.asarray(reference);faces=np.asarray(boundary);p=np.asarray(penetration)
    if not np.isfinite(kappa) or kappa<=0:raise ValueError("positive kappa required")
    if faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu":
        raise ValueError("integer boundary triangles required")
    if p.shape!=(len(X),) or not np.isfinite(p).all() or np.any(faces<0) or np.any(faces>=len(X)):
        raise ValueError("boundary/penetration mismatch")
    moments=np.array([triangle_integrals(X[f],p[f]) for f in faces])
    return float(kappa*moments[:,0].sum()),float(.5*kappa*moments[:,1].sum())

def rigid_y(X,pose,depth):
    if pose=="flat":y=X[:,1].copy()
    elif pose=="tilted":y=nominal_state(X)[0][:,1]
    else:raise ValueError("unknown pose")
    return y-y.min()-depth

def calculate(analytic):
    depths=np.array([0,5,10,25,50,100,200,500])*1e-6
    rows=[];checks=[]
    for pose in ("flat","tilted"):
        for n in (1,2,4):
            X,e=mesh(n);g=geometry(X,e)
            for depth in depths:
                p=-rigid_y(X,pose,depth)
                f,u=surface_integrals(X,g["boundary"],p,KAPPA)
                af,au=analytic(depth,pose)
                np.testing.assert_allclose(f,af,rtol=1e-10,atol=1e-11)
                np.testing.assert_allclose(u,au,rtol=1e-10,atol=1e-16)
                lf=float(KAPPA*np.dot(g["weights"],np.maximum(p,0)))
                lu=float(.5*KAPPA*np.dot(g["weights"],np.maximum(p,0)**2))
                work=None
                if depth>0:
                    h=depth*1e-4
                    up=surface_integrals(X,g["boundary"],-rigid_y(X,pose,depth+h),KAPPA)[1]
                    um=surface_integrals(X,g["boundary"],-rigid_y(X,pose,depth-h),KAPPA)[1]
                    work=abs((up-um)/(2*h)-f)/f
                    if work>1e-6:raise AssertionError("dU/ddelta != force")
                if min(f,u,lf,lu)<0:raise AssertionError("negative penalty")
                rows.append(dict(pose=pose,n=n,depth_m=float(depth),exact_force_n=f,exact_energy_j=u,
                    analytic_force_n=af,analytic_energy_j=au,lumped_force_n=lf,lumped_energy_j=lu,
                    force_relative_error=None if af==0 else abs(lf-af)/af,
                    energy_relative_error=None if au==0 else abs(lu-au)/au,
                    work_relative_error=work))
    return dict(gate="PASS",rows=rows,
        interpretation="Exact reference-surface penalty integration anchors only; lumped errors measured, not a dynamic continuum solution.")
