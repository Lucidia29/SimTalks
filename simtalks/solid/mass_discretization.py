"""Reference-domain Tet4 mass moments and conforming resolution control.

Uses elementwise constant reference density and the actual supplied Tet domain.
No inertia-only mass reweighting, topology repair, or boundary-condition inference.
"""
from dataclasses import dataclass
import numpy as np

_EDGES = np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
_FACES = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])


def _mesh(nodes, elements, rho):
    X = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4 or not np.isfinite(X).all():
        raise ValueError("nodes must be finite (N,3)")
    if conn.ndim != 2 or conn.shape[1] != 4 or len(conn) == 0 or conn.dtype.kind not in "iu":
        raise ValueError("elements must be a nonempty integer (E,4) array")
    if conn.min() < 0 or conn.max() >= len(X):
        raise ValueError("element index out of range")
    conn = conn.astype(np.int64, copy=True)
    ordered = np.sort(conn, axis=1)
    if np.any(np.diff(ordered, axis=1) == 0):
        raise ValueError("repeated vertex in element")
    if len(np.unique(ordered, axis=0)) != len(conn):
        raise ValueError("duplicate element")
    if len(np.unique(conn)) != len(X):
        raise ValueError("orphan node")
    density = np.asarray(rho, dtype=np.float64)
    if density.ndim == 0:
        density = np.full(len(conn), float(density))
    if density.shape != (len(conn),) or not np.isfinite(density).all() or np.any(density <= 0):
        raise ValueError("rho must be positive finite scalar or (E,)")
    xe = X[conn]
    edges = xe[:,1:] - xe[:,:1]
    determinant = np.linalg.det(edges)
    scale = np.max(np.linalg.norm(edges, axis=2), axis=1)
    if not np.isfinite(determinant).all() or np.any(abs(determinant) <= 64*np.finfo(float).eps*scale**3):
        raise ValueError("degenerate or numerically singular tetrahedron")
    volume = abs(determinant)/6
    mass = density*volume
    if not np.isfinite(mass).all() or np.any(mass <= 0) or not np.isfinite(np.sum(mass)):
        raise ValueError("unrepresentable element mass")
    return X.copy(), conn, density.copy(), volume, mass


def row_lumped_mass(nodes, elements, rho):
    X, conn, _, _, mass = _mesh(nodes, elements, rho)
    nodal = np.zeros(len(X))
    np.add.at(nodal, conn.ravel(), np.repeat(mass/4,4))
    return nodal


def mass_properties(nodes, elements, rho, nodal_masses=None):
    """Compare actual diagonal mass to exact material-domain reference moments.

    Both inertias are about their own COM. COM and total-mass errors are separate.
    The directional error bounds all rotational kinetic-energy relative errors
    about those COMs; it does not qualify arbitrary elastic velocity fields.
    """
    X, conn, _, volume, mass = _mesh(nodes, elements, rho)
    # Translate before moment accumulation, avoiding large-origin cancellation.
    origin = X[0]
    xe = X[conn]-origin
    centers = xe.mean(axis=1)
    total = float(np.sum(mass))
    center = np.einsum("e,ei->i",mass,centers)/total
    local = xe-centers[:,None,:]
    covariance = (np.einsum("e,eai,eaj->ij",mass/20,local,local)
                  + np.einsum("e,ei,ej->ij",mass,centers-center,centers-center))
    exact_I = np.trace(covariance)*np.eye(3)-covariance
    if nodal_masses is None:
        nodal = np.zeros(len(X));np.add.at(nodal,conn.ravel(),np.repeat(mass/4,4))
    else:
        nodal = np.asarray(nodal_masses,dtype=float)
        if nodal.shape != (len(X),) or not np.isfinite(nodal).all() or np.any(nodal <= 0):
            raise ValueError("nodal_masses must be positive finite (N,)")
    nodal_total = float(np.sum(nodal))
    if not np.isfinite(nodal_total):
        raise ValueError("unrepresentable total nodal mass")
    xn = X-origin
    nodal_center = np.einsum("n,ni->i",nodal,xn)/nodal_total
    dr = xn-nodal_center
    nodal_C = np.einsum("n,ni,nj->ij",nodal,dr,dr)
    nodal_I = np.trace(nodal_C)*np.eye(3)-nodal_C
    eigen, basis = np.linalg.eigh(exact_I)
    if eigen[0] <= 64*np.finfo(float).eps*eigen[-1]:
        raise ValueError("inertia is too ill-conditioned for directional qualification")
    invroot = (basis/np.sqrt(eigen))@basis.T
    relative = invroot@(nodal_I-exact_I)@invroot
    directional = np.linalg.eigvalsh((relative+relative.T)/2)
    return dict(configuration="reference", density="elementwise_constant",
        continuum_mass_kg=total, continuum_com_m=center+origin,
        continuum_inertia_kg_m2=exact_I, nodal_mass_kg=nodal_total,
        nodal_com_m=nodal_center+origin, nodal_inertia_kg_m2=nodal_I,
        relative_mass_error=abs(nodal_total-total)/total,
        com_error_m=float(np.linalg.norm(nodal_center-center)),
        inertia_relative_error=float(np.linalg.norm(nodal_I-exact_I)/np.linalg.norm(exact_I)),
        directional_inertia_relative_error=float(max(abs(directional))),
        directional_inertia_signed_errors=directional,
        volume_m3=float(np.sum(volume)), elements=len(conn), nodes=len(X))


def consistent_kinetic_energy(nodes, elements, rho, velocities):
    """Exact integral of 0.5*rho*|v_h|^2 for a piecewise Tet4 velocity field."""
    X, conn, _, _, mass = _mesh(nodes,elements,rho)
    v = np.asarray(velocities,dtype=float)
    if v.shape != X.shape or not np.isfinite(v).all():
        raise ValueError("velocities must be finite (N,3)")
    ve = v[conn]
    return float(np.sum(mass/40*(np.sum(ve*ve,axis=(1,2))+np.sum(ve.sum(axis=1)**2,axis=1))))


@dataclass
class RefinedTet4:
    nodes: np.ndarray
    elements: np.ndarray
    density: np.ndarray
    element_parent: np.ndarray
    edge_levels: tuple
    original_node_count: int
    original_element_count: int
    history: tuple
    inertia_tolerance: float

    def prolongate(self, nodal_values):
        """Interpolate original piecewise-affine values to added edge nodes."""
        values = np.asarray(nodal_values,dtype=float)
        if values.ndim == 0 or len(values) != self.original_node_count or not np.isfinite(values).all():
            raise ValueError("finite original nodal values required")
        values = values.copy()
        for edges in self.edge_levels:
            values = np.concatenate([values,values[edges].mean(axis=1)],axis=0)
        return values

    def inherit_element_values(self, values):
        values = np.asarray(values)
        if values.ndim == 0:
            return np.full(len(self.elements),values.item())
        if len(values) != self.original_element_count:
            raise ValueError("original element values required")
        return values[self.element_parent].copy()


class MassResolutionError(ValueError):
    def __init__(self, reason, history):
        self.history = tuple(history)
        super().__init__("mass resolution not qualified: "+reason)


def _check_faces(conn):
    faces = np.sort(conn[:,_FACES].reshape(-1,3),axis=1)
    _, counts = np.unique(faces,axis=0,return_counts=True)
    if np.any(counts > 2):
        raise ValueError("nonmanifold face")


def refine_tet4_once(nodes, elements, rho):
    """Uniform conforming red refinement (1-to-8), shared edge midpoints.

    Assumes a conforming nonoverlapping input Tet complex. Detects duplicate
    cells and nonmanifold faces; does not detect arbitrary geometric overlap.
    Returns X, conn, rho, parent ids and midpoint edge endpoints.
    """
    X, conn, density, _, _ = _mesh(nodes,elements,rho)
    _check_faces(conn)
    # Canonical local order removes dependence on vertex permutation.
    c = np.sort(conn,axis=1)
    all_edges = np.sort(c[:,_EDGES].reshape(-1,2),axis=1)
    edges, inverse = np.unique(all_edges,axis=0,return_inverse=True)
    mid = inverse.reshape(-1,6)+len(X)
    new_X = np.concatenate([X,X[edges[:,0]]+(X[edges[:,1]]-X[edges[:,0]])/2])
    a,b,d,e,f,g = mid.T  # 01,02,03,12,13,23
    corners = np.stack([np.column_stack([c[:,0],a,b,d]),
                        np.column_stack([c[:,1],a,e,f]),
                        np.column_stack([c[:,2],b,e,g]),
                        np.column_stack([c[:,3],d,f,g])],axis=1)
    poles = np.stack([np.column_stack([a,g]),np.column_stack([b,f]),np.column_stack([d,e])],axis=1)
    cycles = np.stack([np.column_stack([b,d,f,e]),np.column_stack([a,d,g,e]),np.column_stack([a,b,g,f])],axis=1)
    length2 = np.sum((new_X[poles[:,:,0]]-new_X[poles[:,:,1]])**2,axis=2)
    # Deterministic tie break; tolerance prevents rotational roundoff flipping ties.
    candidate = length2 <= length2.min(axis=1)[:,None]*(1+128*np.finfo(float).eps)
    choice = candidate.argmax(axis=1);ids=np.arange(len(c))
    pole=poles[ids,choice];cycle=cycles[ids,choice]
    central=np.stack([np.column_stack([pole,cycle[:,i],cycle[:,(i+1)%4]]) for i in range(4)],axis=1)
    children=np.concatenate([corners,central],axis=1).reshape(-1,4)
    det=np.linalg.det(new_X[children[:,1:]]-new_X[children[:,:1]])
    negative=det<0
    children[negative,:2]=children[negative,1::-1]
    parent=np.repeat(np.arange(len(conn)),8)
    return new_X,children,density[parent],parent,edges


def refine_for_mass_accuracy(nodes,elements,rho,*,inertia_rtol=.01,max_levels=4,max_elements=500000):
    """Refine the actual domain until all-axis reference inertia passes.

    Raises with history if the level/element budget is insufficient; never
    silently returns an unqualified mesh. This is a mass-resolution gate only.
    """
    if not np.isscalar(inertia_rtol) or not np.isfinite(inertia_rtol) or not 0<inertia_rtol<1:
        raise ValueError("inertia_rtol must lie strictly between zero and one")
    if isinstance(max_levels,bool) or not isinstance(max_levels,(int,np.integer)) or not 0<=max_levels<=10:
        raise ValueError("max_levels must be an integer in [0,10]")
    if isinstance(max_elements,bool) or not isinstance(max_elements,(int,np.integer)) or max_elements<1:
        raise ValueError("max_elements must be positive integer")
    X,conn,density,_,_=_mesh(nodes,elements,rho)
    _check_faces(conn)
    n0,e0=len(X),len(conn);parent=np.arange(e0);levels=[];history=[]
    for level in range(max_levels+1):
        if len(conn)>max_elements:
            raise MassResolutionError("element budget",history)
        audit=mass_properties(X,conn,density)
        history.append(dict(level=level,nodes=len(X),elements=len(conn),
            inertia_relative_error=audit["inertia_relative_error"],
            directional_inertia_relative_error=audit["directional_inertia_relative_error"],
            relative_mass_error=audit["relative_mass_error"],com_error_m=audit["com_error_m"]))
        if audit["directional_inertia_relative_error"]<=inertia_rtol:
            return RefinedTet4(X,conn,density,parent,tuple(levels),n0,e0,tuple(history),float(inertia_rtol))
        if level==max_levels:
            raise MassResolutionError("level budget",history)
        if len(conn)*8>max_elements:
            raise MassResolutionError("element budget",history)
        X,conn,density,new_parent,edges=refine_tet4_once(X,conn,density)
        parent=parent[new_parent];levels.append(edges)
