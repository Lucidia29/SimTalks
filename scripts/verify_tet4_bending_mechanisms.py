"""S20 isolated straight-sided Tet4/Tet10 research benchmarks (CPU FP64).
No production solver path is modified. Linear static and finite Biot
prescribed-field experiments deliberately have different governing problems.
"""
from __future__ import annotations
import argparse
import json
import math
import pathlib
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import eigh
from verify_smooth_3d_stress import exact as wave_exact, Q, N, S, E, RHO, K

EDGES = np.array([(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)])
B4 = np.full((4,4), (5-np.sqrt(5))/20)
np.fill_diagonal(B4, (5+3*np.sqrt(5))/20)
W4 = np.full(4, .25)

def lame(E, nu):
    return E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))

def rect_mesh(cells, lengths=(1.,1.,1.), jitter=False, centered=False):
    nx,ny,nz = map(int,cells)
    steps = np.asarray(lengths)/np.asarray(cells)
    X = np.stack(np.meshgrid(*[np.linspace(0,l,n+1) for n,l in zip(cells,lengths)],
                             indexing="ij"),axis=-1).reshape(-1,3)
    if jitter:
        mask = np.all((X>0)&(X<np.asarray(lengths)),axis=1)
        rng=np.random.default_rng(19019)
        X[mask] += rng.uniform(-.12,.12,(mask.sum(),3))*steps
    i,j,k=np.meshgrid(np.arange(nx),np.arange(ny),np.arange(nz),indexing="ij")
    b=((i*(ny+1)+j)*(nz+1)+k).ravel()
    offsets=np.array([0,(ny+1)*(nz+1),(ny+2)*(nz+1),nz+1,
                      1,(ny+1)*(nz+1)+1,(ny+2)*(nz+1)+1,nz+2])
    cube=b[:,None]+offsets
    pat=np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],
                  [0,7,4,6],[0,4,5,6],[0,5,1,6]])
    c=cube[:,pat].reshape(-1,4)
    if centered:
        X -= np.asarray(lengths)/2
    return X,c

def upgrade(X,c):
    pairs=np.sort(c[:,EDGES].reshape(-1,2),axis=1)
    edges,inv=np.unique(pairs,axis=0,return_inverse=True)
    X10=np.concatenate([X,X[edges].mean(axis=1)])
    return X10,np.concatenate([c,len(X)+inv.reshape(-1,6)],axis=1)

def geometry(X,c):
    v=X[c[:,:4]]
    # D has reference edge vectors as columns.
    D=(v[:,1:]-v[:,:1]).transpose(0,2,1)
    det=np.linalg.det(D)
    if np.any(det<=0):
        raise ValueError("inverted reference tetrahedron")
    g=np.empty((len(c),4,3))
    g[:,1:]=np.linalg.inv(D)
    g[:,0]=-g[:,1:].sum(axis=1)
    return g,det/6

def duffy(order=4):
    z,w=np.polynomial.legendre.leggauss(order)
    z=(z+1)/2;w=w/2
    a,b,d=np.meshgrid(z,z,z,indexing="ij")
    wa,wb,wd=np.meshgrid(w,w,w,indexing="ij")
    L=np.stack([(1-a)*(1-b)*(1-d),a,(1-a)*b,(1-a)*(1-b)*d],axis=-1)
    weights=6*wa*wb*wd*(1-a)**2*(1-b)
    return L.reshape(-1,4),weights.ravel()

def shape(L, order=10):
    L=np.asarray(L)
    if order==4:
        return L
    return np.concatenate([L*(2*L-1),
                           4*L[...,EDGES[:,0]]*L[...,EDGES[:,1]]],axis=-1)

def gradient(L,g,order=10):
    L=np.asarray(L)
    if order==4:
        return np.broadcast_to(g[:,None],(len(g),len(L),4,3))
    gv=(4*L[None,:,:,None]-1)*g[:,None]
    ge=4*(L[None,:,EDGES[:,0],None]*g[:,None,EDGES[:,1]]
          +L[None,:,EDGES[:,1],None]*g[:,None,EDGES[:,0]])
    return np.concatenate([gv,ge],axis=2)

def biot(F,lam,mu):
    C=F.swapaxes(-1,-2)@F
    e,V=np.linalg.eigh(C)
    if np.any(e<=0) or np.any(np.linalg.det(F)<=0):
        raise ValueError("nonpositive deformation")
    U=(V*np.sqrt(e)[...,None,:])@V.swapaxes(-1,-2)
    invU=(V/np.sqrt(e)[...,None,:])@V.swapaxes(-1,-2)
    R=F@invU
    strain=U-np.eye(3)
    tr=np.trace(strain,axis1=-2,axis2=-1)
    T=lam*tr[...,None,None]*np.eye(3)+2*mu*strain
    P=R@T;J=np.linalg.det(F)
    return dict(R=R,U=U,P=P,sigma=P@F.swapaxes(-1,-2)/J[...,None,None],
                W=.5*lam*tr**2+mu*np.sum(strain**2,axis=(-1,-2)),J=J)

def bending(points,E,nu,kappa,Q=np.eye(3)):
    x,y,z=np.moveaxis(np.asarray(points),-1,0)
    u=kappa*np.stack([-x*y,.5*(x*x+nu*y*y-nu*z*z),nu*y*z],axis=-1)
    H=np.zeros(u.shape+(3,))
    H[...,0,0]=-kappa*y; H[...,0,1]=-kappa*x
    H[...,1,0]=kappa*x;H[...,1,1]=nu*kappa*y;H[...,1,2]=-nu*kappa*z
    H[...,2,1]=nu*kappa*z;H[...,2,2]=nu*kappa*y
    ls=np.zeros_like(H);ls[...,0,0]=-E*kappa*y
    F=Q@(np.eye(3)+H)
    return dict(u=u,H=H,F=F,linear_sigma=ls,linear_W=.5*E*(kappa*y)**2,
                **biot(F,*lame(E,nu)))

def element_stiffness(g,vol,lam,mu,order):
    grads=gradient(B4,g,order)
    out=np.zeros((len(g),order,3,order,3))
    for q,w in enumerate(W4):
        a=grads[:,q]
        out += (vol*w)[:,None,None,None,None]*(
            lam*np.einsum("eai,ebj->eaibj",a,a)
            +mu*np.einsum("eaj,ebi->eaibj",a,a)
            +mu*np.einsum("eak,ebk,ij->eaibj",a,a,np.eye(3)))
    return out.reshape(len(g),3*order,3*order)

def mass_matrix(volume,rho,order=10,nq=4):
    L,w=duffy(nq)
    Z=shape(L,order)
    return rho*volume*np.einsum("q,qa,qb->ab",w,Z,Z)

def assemble(X,c,lam,mu):
    g,vol=geometry(X,c)
    Ke=element_stiffness(g,vol,lam,mu,c.shape[1])
    dofs=(3*c[:,:,None]+np.arange(3)).reshape(len(c),-1)
    rows=np.broadcast_to(dofs[:,:,None],Ke.shape).ravel()
    cols=np.broadcast_to(dofs[:,None,:],Ke.shape).ravel()
    return sparse.coo_matrix((Ke.ravel(),(rows,cols)),shape=(3*len(X),)*2).tocsr()

def bending_load(X,c,E,kappa):
    """Integrate actual exterior traction, independently of stiffness."""
    faces=np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]])
    allfaces=c[:,:4][:,faces].reshape(-1,3)
    _,first,count=np.unique(np.sort(allfaces,axis=1),axis=0,
                            return_index=True,return_counts=True)
    idx=first[count==1]
    f=allfaces[idx];owner=idx//4;local=faces[idx%4]
    v=X[f]
    av=.5*np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    inward=np.einsum("fi,fi->f",av,X[c[owner,:4]].mean(axis=1)-v.mean(axis=1))>0
    av[inward]*=-1
    z,w=np.polynomial.legendre.leggauss(3);z=(z+1)/2;w=w/2
    fglob=np.zeros((len(X),3))
    for i,a in enumerate(z):
        for j,b in enumerate(z):
            tri=np.array([(1-a)*(1-b),a,(1-a)*b])
            weight=2*w[i]*w[j]*(1-a)
            L=np.zeros((len(f),4))
            L[np.arange(len(f))[:,None],local]=tri
            nodeshape=shape(L,c.shape[1])
            y=np.einsum("a,fa->f",tri,X[f,1])
            traction_x=-E*kappa*y*av[:,0]
            np.add.at(fglob[:,0],c[owner].ravel(),
                      (nodeshape*(weight*traction_x)[:,None]).ravel())
    return fglob

def linear_field_metrics(X,c,u,E,nu,kappa):
    lam,mu=lame(E,nu);g,vol=geometry(X,c);gr=gradient(B4,g,c.shape[1])
    Xq=np.einsum("qa,eai->eqi",B4,X[c[:,:4]])
    H=np.einsum("eai,eqaj->eqij",u[c],gr)
    eps=.5*(H+H.swapaxes(-1,-2));tr=np.trace(eps,axis1=-2,axis2=-1)
    sig=lam*tr[...,None,None]*np.eye(3)+2*mu*eps
    ref=bending(Xq,E,nu,kappa)
    ds=sig-ref["linear_sigma"]
    dt=tr-np.trace(.5*(ref["H"]+ref["H"].swapaxes(-1,-2)),axis1=-2,axis2=-1)
    ww=vol[:,None]*W4
    norm=np.sum(ww*np.sum(ref["linear_sigma"]**2,axis=(-1,-2)))
    err=np.sum(ww*np.sum(ds**2,axis=(-1,-2)))
    sph=np.sum(ww*np.trace(ds,axis1=-2,axis2=-1)**2/3)
    shear=ds.copy()
    shear[...,np.arange(3),np.arange(3)]=0
    W=.5*lam*tr**2+mu*np.sum(eps**2,axis=(-1,-2))
    Wref=np.sum(ww*ref["linear_W"])
    return dict(stress_l2=float(np.sqrt(err/norm)),
                spherical_fraction=float(sph/max(err,1e-300)),
                shear_error_fraction=float(np.sum(ww*np.sum(shear**2,axis=(-1,-2)))/max(err,1e-300)),
                trace_strain_error_l2=float(np.sqrt(np.sum(ww*dt**2))),
                strain_energy_ratio=float(np.sum(ww*W)/Wref))

def static_bending(m,nu,thickness,jitter,order):
    start=time.perf_counter()
    X,c=rect_mesh((4*m,m,2*m),(1.,thickness,.2),jitter,True)
    if order==10:X,c=upgrade(X,c)
    kappa=2e-4/thickness
    lam,mu=lame(E,nu)
    A=assemble(X,c,lam,mu);f=bending_load(X,c,E,kappa).ravel()
    ue=bending(X,E,nu,kappa)["u"].ravel()
    lo=X.min(axis=0);hi=X.max(axis=0)
    B=lo.copy();B[0]=hi[0]
    C=lo.copy();C[1]=hi[1]
    nodes=[np.argmin(np.linalg.norm(X-p,axis=1)) for p in [lo,B,C]]
    fixed=np.array([3*nodes[0],3*nodes[0]+1,3*nodes[0]+2,
                    3*nodes[1]+1,3*nodes[1]+2,3*nodes[2]+2])
    free=np.setdiff1d(np.arange(len(f)),fixed)
    u=np.zeros(len(f));u[fixed]=ue[fixed]
    rhs=f[free]-A[free][:,fixed]@u[fixed]
    u[free]=spsolve(A[free][:,free],rhs)
    res=A@u-f
    out=linear_field_metrics(X,c,u.reshape(-1,3),E,nu,kappa)
    prescribed=linear_field_metrics(X,c,ue.reshape(-1,3),E,nu,kappa)
    fvec=f.reshape(-1,3)
    out.update(family="linear_static",m=m,nu=nu,thickness=thickness,
               mesh="jitter" if jitter else "regular",order=order,
               nodes=len(X),elements=len(c),dofs=len(f),
               nodal_u_l2=float(np.linalg.norm(u-ue)/np.linalg.norm(ue)),
               free_residual=float(np.linalg.norm(res[free])/max(np.linalg.norm(rhs),1e-300)),
               gauge_reaction_relative=float(np.linalg.norm(res[fixed])/np.linalg.norm(f)),
               force_balance_relative=float(np.linalg.norm(fvec.sum(axis=0))/np.linalg.norm(f)),
               moment_balance_relative=float(np.linalg.norm(np.cross(X,fvec).sum(axis=0))/np.linalg.norm(f)),
               prescribed=prescribed,seconds=time.perf_counter()-start)
    return out

def prescribed_metrics(X,c,reference,quadrature=3):
    """Raw integration-point Cauchy stress, weighted by exact current volume.
    Identical reference metric for both discretizations; no stress recovery.
    """
    start=time.perf_counter()
    g,vol=geometry(X,c);L,w=duffy(quadrature)
    lam,mu=reference["lam"],reference["mu"]
    nodal=reference["fn"](X)
    xnodal=reference["positions"](X,nodal)
    sums=dict(err=0.,norm=0.,sph=0.,traceerr=0.,devstrainerr=0.,
              strainnorm=0.,energy=0.,exactenergy=0.)
    for begin in range(0,len(c),768):
        sl=slice(begin,begin+768)
        co=c[sl]
        gr=gradient(L,g[sl],c.shape[1])
        Fh=np.einsum("eai,eqaj->eqij",xnodal[co],gr)
        points=np.einsum("qa,eai->eqi",L,X[co[:,:4]])
        truth=reference["fn"](points)
        pred=biot(Fh,lam,mu)
        # Full physical spherical stress subtracted, even under J=1 shear.
        ds=pred["sigma"]-truth["sigma"]
        de=pred["U"]-truth["U"]
        tr=np.trace(de,axis1=-2,axis2=-1)
        dev=de-tr[...,None,None]*np.eye(3)/3
        strain=truth["U"]-np.eye(3)
        ww=vol[sl,None]*w*truth["J"]
        sums["err"]+=np.sum(ww*np.sum(ds**2,axis=(-1,-2)))
        sums["norm"]+=np.sum(ww*np.sum(truth["sigma"]**2,axis=(-1,-2)))
        sums["sph"]+=np.sum(ww*np.trace(ds,axis1=-2,axis2=-1)**2/3)
        sums["traceerr"]+=np.sum(ww*tr**2)
        sums["devstrainerr"]+=np.sum(ww*np.sum(dev**2,axis=(-1,-2)))
        sums["strainnorm"]+=np.sum(ww*np.sum(strain**2,axis=(-1,-2)))
        sums["energy"]+=np.sum(vol[sl,None]*w*pred["W"])
        sums["exactenergy"]+=np.sum(vol[sl,None]*w*truth["W"])
    return dict(stress_l2=float(np.sqrt(sums["err"]/sums["norm"])),
                spherical_fraction=float(sums["sph"]/max(sums["err"],1e-300)),
                trace_strain_error_relative=float(np.sqrt(sums["traceerr"]/sums["strainnorm"])),
                dev_strain_error_relative=float(np.sqrt(sums["devstrainerr"]/sums["strainnorm"])),
                prescribed_energy_ratio=float(sums["energy"]/sums["exactenergy"]),
                nodes=len(X),elements=len(c),dofs=3*len(X),quadrature=quadrature,
                seconds=time.perf_counter()-start)

def wave_reference(nu):
    lam,mu=lame(E,nu)
    t=1/(K*np.sqrt(mu/RHO))
    def fn(X):
        d=wave_exact(X,t,"S",lam,mu)
        # Independent closed-form stress in S19; Biot strain obtained separately.
        d["U"]=biot(d["F"],lam,mu)["U"]
        return d
    return dict(fn=fn,positions=lambda X,d:d["x"],lam=lam,mu=mu)

def finite_bending_reference(nu,thickness):
    lam,mu=lame(E,nu);kappa=2e-4/thickness
    return dict(fn=lambda X:bending(X,E,nu,kappa,Q),
                positions=lambda X,d:(X+d["u"])@Q.T,lam=lam,mu=mu)

def element_force_energy(X,x,lam,mu,nq=4):
    c=np.arange(10)[None,:];g,v=geometry(X,c);L,w=duffy(nq)
    gr=gradient(L,g,10)[0]
    F=np.einsum("ai,qaj->qij",x,gr)
    b=biot(F,lam,mu)
    force=v[0]*np.einsum("q,qij,qaj->ai",w,b["P"],gr)
    energy=v[0]*np.dot(w,b["W"])
    return force,float(energy)

def spectral_diagnostics():
    out=[]
    for jitter in [False,True]:
        # Single skew but nondegenerate tetra for shape sensitivity.
        X=np.array([[0,0,0],[1,0,0],[.12 if jitter else 0,1,0],
                    [.07 if jitter else 0,.16 if jitter else 0,1]],float)
        for order in [4,10]:
            c=np.arange(4)[None,:]
            Y=X.copy()
            if order==10:Y,c=upgrade(Y,c)
            g,v=geometry(Y,c)
            for nu in [.0,.30,.45]:
                Ke=element_stiffness(g,v,*lame(E,nu),order)[0]
                M=mass_matrix(v[0],RHO,order)
                lam=eigh(Ke,np.kron(M,np.eye(3)),eigvals_only=True)
                L4=shape(B4,order)
                M4=RHO*v[0]*np.einsum("q,qa,qb->ab",W4,L4,L4)
                eig=np.linalg.eigvalsh(Ke)
                out.append(dict(order=order,nu=nu,mesh="skew" if jitter else "regular",
                    row_sums_over_element_mass=(M.sum(axis=1)/(RHO*v[0])).tolist(),
                    mass_eigenvalues_over_element_mass=(np.linalg.eigvalsh(M)/(RHO*v[0])).tolist(),
                    four_gp_mass_rank=int(np.linalg.matrix_rank(M4)),
                    stiffness_nullity=int(np.count_nonzero(np.abs(eig)<1e-10*np.max(eig))),
                    max_generalized_eigenvalue=float(lam[-1]),
                    local_dt=float(2/np.sqrt(lam[-1])),
                    min_generalized_over_max=float(lam[0]/lam[-1])))
    return out

def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--suite",choices=["static","wave","finite_bending","spectral"],required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/(args.suite+".json")
    if target.exists():
        raise FileExistsError(f"Preserve prior results: {target}")
    rows=[]
    def record(row):
        rows.append(row)
        write_json(args.out/(args.suite+"_progress.json"),rows)
        print(json.dumps({k:row[k] for k in ["family","order","nu","m","n","thickness","mesh","stress_l2","seconds"] if k in row}),flush=True)
    if args.suite=="spectral":
        rows=spectral_diagnostics()
    elif args.suite=="static":
        for m in [1,2,4]:
            for th in [.2,.1,.05]:
                for jitter in [False,True]:
                    for nu in [0.,.30,.45]:
                        for order in [4,10]:
                            record(static_bending(m,nu,th,jitter,order))
    elif args.suite=="wave":
        for n in [4,8,16]:
            for jitter in [False,True]:
                X4,c4=rect_mesh((n,n,n),jitter=jitter)
                for nu in [0.,.25,.30,.45]:
                    for order in [4,10]:
                        X,c=(X4,c4) if order==4 else upgrade(X4,c4)
                        row=prescribed_metrics(X,c,wave_reference(nu))
                        row.update(family="finite_wave_interpolation",n=n,nu=nu,
                                   mesh="jitter" if jitter else "regular",order=order)
                        record(row)
    else:
        for m in [1,2,4]:
            for th in [.2,.1,.05]:
                for jitter in [False,True]:
                    X4,c4=rect_mesh((4*m,m,2*m),(1.,th,.2),jitter,True)
                    for nu in [0.,.30,.45]:
                        for order in [4,10]:
                            X,c=(X4,c4) if order==4 else upgrade(X4,c4)
                            row=prescribed_metrics(X,c,finite_bending_reference(nu,th))
                            row.update(family="finite_bending_interpolation",m=m,nu=nu,
                                       thickness=th,mesh="jitter" if jitter else "regular",order=order)
                            record(row)
    write_json(target,rows)
    print(f"COMPLETE {args.suite}: {len(rows)} records",flush=True)

if __name__=="__main__":
    main()
