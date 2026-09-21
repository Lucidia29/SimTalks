"""S13 mass/inertia qualification and actual refined-mesh dynamics.

Synthetic inputs, public mathematics, no commercial binary contents.
Run in a new output directory; each completed case is checkpointed as JSON.
"""
from pathlib import Path
import argparse, itertools, json, sys, time
import numpy as np
import warp as wp
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simtalks.solid.mass_discretization import (
    mass_properties, row_lumped_mass, consistent_kinetic_energy,
    refine_tet4_once, refine_for_mass_accuracy)
from simtalks.solid.resident_corotational import ResidentCorotationalStepper
from scripts.verify_resident_rotation_stress import (
    mesh, geometry, solid, Q, LENGTHS, AMPLITUDES, exact_wave)

BARY = np.full((4,4), (5-np.sqrt(5))/20)
np.fill_diagonal(BARY, (5+3*np.sqrt(5))/20)

def quadrature_properties(X, conn, rho):
    """Independent four-point volume quadrature, translated before integration."""
    density = np.broadcast_to(rho, (len(conn),))
    _, volume = geometry(X, conn)
    origin = X[0]
    points = np.einsum("qa,eai->eqi", BARY, X[conn]-origin)
    weights = density*volume/4
    mass = 4*weights.sum()
    com = np.einsum("e,eqi->i", weights, points)/mass
    r = points-com
    C = np.einsum("e,eqi,eqj->ij", weights, r, r)
    return mass, com+origin, np.trace(C)*np.eye(3)-C

def stiffness(X, conn, E, nu):
    """Independent engineering-strain B^T D B assembly for small probes."""
    lam=E*nu/((1+nu)*(1-2*nu));mu=E/(2*(1+nu))
    D=np.diag([lam+2*mu]*3+[mu]*3)
    D[:3,:3]+=lam*(np.ones((3,3))-np.eye(3))
    K=np.zeros((3*len(X),3*len(X)))
    for c in conn:
        xe=X[c];vol=abs(np.linalg.det(xe[1:]-xe[0]))/6
        g=np.linalg.inv(np.column_stack([np.ones(4),xe]))[1:].T
        B=np.zeros((6,12))
        for a,(gx,gy,gz) in enumerate(g):
            B[:,3*a:3*a+3]=[[gx,0,0],[0,gy,0],[0,0,gz],
                           [gy,gx,0],[0,gz,gy],[gz,0,gx]]
        ids=(3*c[:,None]+np.arange(3)).ravel()
        K[np.ix_(ids,ids)]+=vol*B.T@D@B
    return K

def relative(a,b):
    return float(np.linalg.norm(np.asarray(a)-b)/np.linalg.norm(b))

def refined_mesh(level):
    X,c=mesh(2);rho=np.full(len(c),1000.)
    for _ in range(level):
        X,c,rho,_,_=refine_tet4_once(X,c,rho)
    return X,c,rho

def wave_run(level, device, dt=2e-7, T=.0004):
    start=time.perf_counter()
    material,conn,rho=refined_mesh(level);X=material@Q.T
    s=solid(X,conn,device,E=1e6,nu=0.,rho=rho)
    # Evaluate the continuous initial field on the final mesh.
    # Prolongating the coarse cosine would preserve its interpolation error.
    s.set_displacement(exact_wave(material,0.)[0])
    stable_dt=s.stable_dt(.8)
    r=ResidentCorotationalStepper(s)
    steps=round(T/dt);dt=T/steps
    assert dt<stable_dt
    for _ in range(steps):r.step(dt)
    r.check();fields=r.element_fields();u=s.u.numpy()
    points=np.einsum("qa,eai->eqi",BARY,material[conn])
    uq=np.einsum("qa,eai->eqi",BARY,u[conn])
    exact_u,_,sigma=exact_wave(points,T)
    _,vol=geometry(material,conn)
    du=uq-exact_u
    ds=fields["cauchy_stress_pa"][:,None,:,:]-sigma
    uerror=np.sqrt(np.sum(vol*np.mean(np.sum(du*du,axis=-1),axis=1))/vol.sum())
    serror=np.sqrt(np.sum(vol*np.mean(np.sum(ds*ds,axis=(-1,-2)),axis=1))/vol.sum())
    audit=r.mass_properties()
    return dict(device=device,level=level,nodes=len(X),elements=len(conn),dt=dt,steps=steps,
        displacement_L2_m=float(uerror),
        displacement_normalized=float(uerror/np.sqrt(np.sum(AMPLITUDES**2)/2)),
        stress_L2_pa=float(serror),
        stress_normalized=float(serror/(1e6*np.sqrt(np.sum((AMPLITUDES*np.pi/LENGTHS)**2)/2))),
        min_J=float(fields["jacobian"].min()), stable_dt_08=stable_dt,
        directional_inertia_error=audit["directional_inertia_relative_error"],
        elapsed_s=time.perf_counter()-start),u,fields["cauchy_stress_pa"]

def spin_run(level,device,dt=2e-7,T=.0004):
    start=time.perf_counter()
    X,conn,rho=refined_mesh(level)
    s=solid(X,conn,device,rho=rho)
    mass=s.m_node.numpy();M=mass.sum()
    center=np.einsum("n,ni->i",mass,X)/M
    initial=(X-center)@Q.T+center
    omega=np.array([180.,260.,-130.])
    s.set_state(x=initial,v=np.cross(omega,initial-center))
    stable_dt=s.stable_dt(.8)
    r=ResidentCorotationalStepper(s)
    v0=s.v.numpy().astype(float);x0=s._X_host+s.u.numpy()
    com0=np.einsum("n,ni->i",mass,x0)/M
    dr=x0-com0
    L0=np.sum(np.cross(dr,mass[:,None]*v0),axis=0)
    kinetic0=.5*np.sum(mass[:,None]*v0*v0)
    energy0=kinetic0+np.sum(r.element_fields()["strain_energy_j"])
    continuum=Q@np.diag(1000*np.prod(LENGTHS)*(np.sum(LENGTHS**2)-LENGTHS**2)/12)@Q.T
    exactL=continuum@omega
    exactKE=.5*omega@continuum@omega
    steps=round(T/dt);dt=T/steps;stride=max(1,steps//20);history=[]
    assert dt<stable_dt
    for k in range(steps):
        r.step(dt)
        if (k+1)%stride==0 or k==steps-1:
            fields=r.element_fields();v=r.synchronized_velocity()
            x=s._X_host+s.u.numpy();com=np.einsum("n,ni->i",mass,x)/M
            L=np.sum(np.cross(x-com,mass[:,None]*v),axis=0)
            energy=.5*np.sum(mass[:,None]*v*v)+np.sum(fields["strain_energy_j"])
            history.append(dict(time_s=(k+1)*dt,
                L_relative=float(np.linalg.norm(L-L0)/np.linalg.norm(L0)),
                energy_relative=float((energy-energy0)/energy0),
                stress_peak_pa=float(np.max(np.linalg.norm(fields["cauchy_stress_pa"],axis=(1,2)))),
                minimum_J=float(fields["jacobian"].min())))
    return dict(device=device,level=level,nodes=len(X),elements=len(conn),dt=dt,steps=steps,
        initial_L_error=relative(L0,exactL),initial_KE_error=abs(kinetic0-exactKE)/exactKE,
        maximum_relative_L_drift=max(h["L_relative"] for h in history),
        maximum_relative_energy_error=max(abs(h["energy_relative"]) for h in history),
        history=history,elapsed_s=time.perf_counter()-start),s.u.numpy(),fields["cauchy_stress_pa"]

def mass_suite():
    X=np.array([[0.,0,0],[.014,.002,-.001],[.003,.011,.001],[-.001,.004,.009]])
    rho=1273.
    maxerr=0.
    for perm in itertools.permutations(range(4)):
        c=np.array([perm])
        p=mass_properties(X,c,rho);M,C,I=quadrature_properties(X,c,rho)
        maxerr=max(maxerr,relative(p["continuum_inertia_kg_m2"],I))
        np.testing.assert_allclose(p["nodal_inertia_kg_m2"],5*I,rtol=3e-11,atol=1e-22)
    assert maxerr<3e-11
    c=np.array([[0,1,2,3]])
    A=np.array([[.3,-2.,.4],[.9,1.1,-.6],[2.,.7,.1]])
    v=X@A.T+np.array([.5,-.2,.9])
    _,volume=geometry(X,c);vq=np.einsum("qa,eai->eqi",BARY,v[c])
    ke=.5*rho*volume[0]*np.mean(np.sum(vq*vq,axis=-1))
    keerr=abs(consistent_kinetic_energy(X,c,rho,v)-ke)/ke
    assert keerr<3e-11
    box,conn=mesh(2)
    # Remove an interior-connected Tet: the oracle integrates only retained cells.
    retained=conn[:-1];dens=np.linspace(700,1400,len(retained))
    p=mass_properties(box,retained,dens);M,C,I=quadrature_properties(box,retained,dens)
    holeerr=relative(p["continuum_inertia_kg_m2"],I)
    assert holeerr<3e-11 and abs(p["continuum_mass_kg"]-M)/M<3e-11
    coarse=mass_properties(box,conn,1000.)
    refined=refine_for_mass_accuracy(box,conn,1000.)
    fine=mass_properties(refined.nodes,refined.elements,refined.density)
    preserve=relative(fine["continuum_inertia_kg_m2"],coarse["continuum_inertia_kg_m2"])
    assert preserve<3e-11 and fine["directional_inertia_relative_error"]<=.01
    return dict(permutation_oracle_max_relative=maxerr,affine_KE_error=keerr,
        heterogeneous_missing_tet_oracle_error=holeerr,domain_inertia_change=preserve,
        refinement_history=refined.history,qualified_level=len(refined.edge_levels),
        qualified_nodes=len(refined.nodes),qualified_elements=len(refined.elements))

def run(mode,out,devices):
    out.mkdir(parents=True,exist_ok=False)
    records=dict(mode=mode,gate="RUNNING",devices=devices,source="synthetic")
    def dump():
        (out/"results.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
    dump()
    if mode in ("mass","all"):
        records["mass"]=mass_suite();dump();print("mass PASS",flush=True)
    if mode in ("wave","all"):
        for device in devices:
            levels=range(5) if device.startswith("cuda") else range(3)
            rows=[]
            for level in levels:
                row,_,_=wave_run(level,device);rows.append(row)
                records["wave_"+device]=rows;dump()
                print("wave",device,level,row["displacement_normalized"],row["stress_normalized"],flush=True)
            for key,minimum in [("displacement_L2_m",1.5),("stress_L2_pa",.8)]:
                orders=[float(np.log2(a[key]/b[key])) for a,b in zip(rows,rows[1:])]
                records["wave_"+key+"_orders_"+device]=orders;dump()
                assert orders[-1]>=minimum,(device,key,orders)
            if device.startswith("cuda"):
                assert rows[-1]["displacement_normalized"]<=.02
                assert rows[-1]["stress_normalized"]<=.05
                assert rows[-1]["directional_inertia_error"]<=.01
            times=[];us=[];ss=[]
            for dt in [2e-6,1e-6,5e-7]:
                row,u,sigma=wave_run(1,device,dt);times.append(row);us.append(u);ss.append(sigma)
            for key,states in [("displacement",us),("stress",ss)]:
                order=float(np.log2(np.linalg.norm(states[0]-states[1])/np.linalg.norm(states[1]-states[2])))
                records["wave_time_"+key+"_order_"+device]=order
                assert order>=1.7,(device,key,order)
            records["wave_time_"+device]=times;dump()
    if mode in ("spin","all"):
        for device in devices:
            rows=[]
            for level in ([0,1,2,4] if device.startswith("cuda") else [0,1,2]):
                row,_,_=spin_run(level,device);rows.append(row)
                records["spin_"+device]=rows;dump()
                print("spin",device,level,row["initial_KE_error"],row["maximum_relative_L_drift"],row["maximum_relative_energy_error"],flush=True)
                assert row["maximum_relative_L_drift"]<2e-6
                assert row["maximum_relative_energy_error"]<.002
                if level==4:
                    assert row["initial_L_error"]<=.01 and row["initial_KE_error"]<=.01
    records["gate"]="PASS_WITH_NOTES";dump()
    return records

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["mass","wave","spin","all"],default="all")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",action="append",dest="devices")
    a=ap.parse_args()
    run(a.mode,a.out,a.devices or ["cpu","cuda:0"])
