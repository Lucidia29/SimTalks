"""Worker CPU geometric clipping, for transparent static diagnostics only."""
import numpy as np

def surface_response(X,faces,x,kappa,point=(0.,0.,0.),normal=(0.,1.,0.)):
    X=np.asarray(X,dtype=float);x=np.asarray(x,dtype=float)
    normal=np.asarray(normal,dtype=float);normal=normal/np.linalg.norm(normal)
    p=-(x-np.asarray(point))@normal
    forces=np.zeros_like(x);energy=0.
    for ids in np.asarray(faces):
        area=.5*np.linalg.norm(np.cross(X[ids[1]]-X[ids[0]],X[ids[2]]-X[ids[0]]))
        v=[]
        for a in range(3):
            b=(a+1)%3;pa=p[ids[a]];pb=p[ids[b]]
            ba=np.eye(3)[a];bb=np.eye(3)[b]
            if pa>0: v.append((ba,pa))
            if (pa>0)!=(pb>0):
                v.append((ba+pa/(pa-pb)*(bb-ba),0.))
        for j in range(1,len(v)-1):
            B=np.array([v[0][0],v[j][0],v[j+1][0]])
            q=np.array([v[0][1],v[j][1],v[j+1][1]])
            d=B[1:,1:]-B[0,1:]
            a=area*abs(d[0,0]*d[1,1]-d[0,1]*d[1,0])
            f=kappa*a/12*(B.sum(axis=0)*q.sum()+B.T@q)
            forces[ids]+=f[:,None]*normal
            energy+=kappa*a/24*(q.sum()**2+q@q)
    return forces,float(energy)
