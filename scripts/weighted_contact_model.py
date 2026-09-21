"""Frozen Phase4 mesh and reference-area penalty; no dynamic response calibration."""
from pathlib import Path
import numpy as np

CORNERS = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                    [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=np.int64)
SPLIT = np.array([[0,1,2,6],[0,2,3,6],[0,3,7,6],
                  [0,7,4,6],[0,4,5,6],[0,5,1,6]], dtype=np.int64)
LENGTHS = np.array([.02,.01,.01])
KAPPA = 8e8

def mesh(n):
    if not isinstance(n, (int,np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    # Global lexicographic indexing differs from local perimeter ring indexing.
    iz,iy,ix = np.indices((n+1,n+1,n+1))
    X = np.column_stack((ix.ravel(),iy.ravel(),iz.ravel())) * (LENGTHS/n)
    kz,jy,ix = np.indices((n,n,n))
    origins = np.column_stack((ix.ravel(),jy.ravel(),kz.ravel()))
    grid = origins[:,None,:] + CORNERS
    ids = grid[:,:,0]+(n+1)*grid[:,:,1]+(n+1)**2*grid[:,:,2]
    return X, ids[:,SPLIT].reshape(-1,4)

def geometry(X, conn, rho=1000.):
    X=np.asarray(X,dtype=np.float64)
    raw=np.asarray(conn)
    if X.ndim!=2 or X.shape[1]!=3 or not np.isfinite(X).all():
        raise ValueError("finite (N,3) coordinates required")
    if raw.ndim!=2 or raw.shape[1]!=4 or raw.dtype.kind not in "iu" or not len(raw):
        raise ValueError("nonempty integer (M,4) connectivity required")
    conn=raw.astype(np.int64)
    if (conn<0).any() or (conn>=len(X)).any():
        raise ValueError("connectivity outside node range")
    if np.any(np.diff(np.sort(conn,axis=1),axis=1)==0):
        raise ValueError("repeated vertex")
    if len(np.unique(np.sort(conn,axis=1),axis=0))!=len(conn):
        raise ValueError("duplicate tetrahedra")
    if not np.isfinite(rho) or rho<=0:
        raise ValueError("positive density required")
    edges=X[conn[:,1:]]-X[conn[:,0,None]]
    volumes=np.linalg.det(edges)/6.
    if not np.isfinite(volumes).all() or np.any(volumes<=0):
        raise ValueError("nonpositive reference volume")
    faces=np.sort(conn[:,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3),axis=1)
    unique,counts=np.unique(faces,axis=0,return_counts=True)
    if np.any(counts>2):
        raise ValueError("non-manifold face incidence >2")
    boundary=unique[counts==1]
    e0=X[boundary[:,1]]-X[boundary[:,0]]
    e1=X[boundary[:,2]]-X[boundary[:,0]]
    face_area=.5*np.linalg.norm(np.cross(e0,e1),axis=1)
    weights=np.bincount(boundary.ravel(),weights=np.repeat(face_area/3,3),minlength=len(X))
    mass=np.bincount(conn.ravel(),weights=np.repeat(rho*volumes/4,4),minlength=len(X))
    if np.any(mass<=0):
        raise ValueError("unconnected/massless node")
    return dict(volumes=volumes,mass=mass,boundary=boundary,
                face_area=face_area,weights=weights,selected=np.flatnonzero(weights>0))

def nominal_state(X):
    a,b=np.deg2rad([60.,20.])
    Rz=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
    Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
    x=np.asarray(X)@(Rz@Rx).T
    x[:,1]+=.00005-x[:,1].min()
    return x,np.tile([.3,-1.,0.],(len(X),1))

def spec(n, device="cuda:0"):
    from simtalks.solid.fem_explicit import FemSolid
    X,conn=mesh(n);g=geometry(X,conn);x,v=nominal_state(X)
    solid=FemSolid(X,conn,E=1e7,nu=.25,rho=1000.,device=device,
                   global_damping=0.,kinematics="corotational",mass_precision="float64")
    solid.set_state(x=x,v=v)
    decoded=X+solid.u.numpy()+solid._position_offset.numpy()[0].astype(float)
    decoded_v=solid.v.numpy().astype(float)
    np.testing.assert_allclose(solid.m_node.numpy(),g["mass"],atol=1e-15,rtol=0)
    d=dict(n=n,reference=X.tolist(),elements=conn.tolist(),nominal_x=x.tolist(),nominal_v=v.tolist(),
           initial_x=decoded.tolist(),initial_v=decoded_v.tolist(),E=1e7,nu=.25,rho=1000.,
           kappa=KAPPA,contact_weights=g["weights"].tolist(),stiffness=(KAPPA*g["weights"]).tolist(),
           node_indices=g["selected"].tolist(),mass=g["mass"].tolist(),
           gravity=[0,0,0],normal=[0,1,0],point=[0,0,0],
           dt=.5e-6,steps=6000,terminal_time=.003,frame_interval_s=1e-6,
           initial_encoding_error_max_m=float(np.max(np.abs(decoded-x))),
           velocity_encoding_error_max_m_s=float(np.max(np.abs(decoded_v-v))))
    return d
