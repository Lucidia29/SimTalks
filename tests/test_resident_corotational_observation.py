"""Independent NumPy/SVD observation and coupled synchronous-path anchors."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop

@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required for CUDA acceptance")
    return request.param


def specimen(device, two=False):
    unit = np.vstack([np.zeros(3), np.eye(3)])
    X = unit.copy()
    conn = [[0,1,2,3]]
    if two:
        X = np.vstack([X, .7*unit+[2.,0.,0.]])
        conn.append([4,5,6,7])
    s = FemSolid(X, conn, E=1e7, nu=.25, rho=1000., global_damping=0.,
                 kinematics="corotational", mass_precision="float64", device=device)
    u = np.zeros_like(X)
    for e, angle in enumerate([np.pi/3, -np.pi/6][:len(conn)]):
        c, sn = np.cos(angle), np.sin(angle)
        R = np.array([[c,-sn,0], [sn,c,0], [0,0,1.]])
        stretch = [1.001,.9995,1.0002] if e == 0 else [.9998,1.0004,1.]
        nodes = np.array(conn[e])
        local = X[nodes]-X[nodes[0]]
        u[nodes] = local @ (R@np.diag(stretch)).T-local+[.1,-.2,.3]
    wp.copy(s.u, wp.array(u, dtype=wp.vec3d, device=device))
    offset = np.array([[.03,-.04,.02]], dtype=np.float32)
    wp.copy(s._position_offset, wp.array(offset, dtype=wp.vec3, device=device))
    render = s.X.numpy()+u.astype(np.float32)+offset
    wp.copy(s.x, wp.array(render, dtype=wp.vec3, device=device))
    vel = np.tile([[.1,.2,.3], [-.2,.1,0], [0,-.1,.2], [.1,0,-.2]], (len(conn),1))
    s.set_velocity(vel)
    return s


def oracle(X, conn, x, velocity, initial_com, stiffness, gravity):
    # Independent edge-matrix kinematics and numpy.linalg.svd. No Warp math,
    # production observation helper or inverse gradient is used here.
    mass = np.zeros(len(X)); volumes=[]; stress=[]; strain_energy=[]; js=[]; norms=[]
    for ids in conn:
        Dm = (X[ids[1:]]-X[ids[0]]).T
        volume = abs(np.linalg.det(Dm))/6.
        mass[ids] += 1000.*volume/4.
        F = (x[ids[1:]]-x[ids[0]]).T @ np.linalg.inv(Dm)
        a, d, bt = np.linalg.svd(F)
        R = a @ bt
        U = bt.T @ np.diag(d) @ bt
        eps = U-np.eye(3)
        S = 4e6*np.trace(eps)*np.eye(3)+8e6*eps
        J = np.linalg.det(F)
        sigma = R @ S @ F.T/J
        volume32 = float(np.float32(volume))
        stress.append(.5*(sigma+sigma.T))
        strain_energy.append(.5*volume32*np.sum(S*eps))
        volumes.append(volume32); js.append(J); norms.append(np.linalg.norm(eps))
    volumes=np.array(volumes)
    sigma=np.einsum("i,ijk->jk", volumes, stress)/sum(volumes)
    pen=np.maximum(-x[:,1],0.)
    fc=np.zeros_like(x); fc[:,1]=stiffness*pen
    fext=fc+mass[:,None]*gravity
    momentum=mass[:,None]*velocity
    return dict(
        com_position_m=np.sum(mass[:,None]*x,axis=0)/sum(mass),
        momentum_kg_m_s=momentum.sum(axis=0),
        angular_momentum_kg_m2_s=np.cross(x,momentum).sum(axis=0),
        contact_force_n=fc.sum(axis=0),
        contact_torque_nm=np.cross(x,fc).sum(axis=0),
        external_torque_nm=np.cross(x,fext).sum(axis=0),
        kinetic_energy_j=.5*np.sum(momentum*velocity),
        strain_energy_j=sum(strain_energy), contact_energy_j=.5*np.sum(stiffness*pen**2),
        gravity_work_j=np.sum(mass[:,None]*gravity*(x-initial_com)),
        minimum_jacobian=min(js), max_stretch_norm=max(norms),
        max_penetration_m=max(pen), active_nodes=np.sum(pen>0),
        cauchy_stress_pa=sigma)


@pytest.mark.parametrize("two", [False, True])
def test_every_observer_channel_and_physical_frame_against_numpy(device, two):
    s=specimen(device,two)
    k=1000.*np.arange(1,s.n_node+1)
    g=np.array([.4,-9.81,.7])
    initial_x=s._X_host+s.u.numpy()+s._position_offset.numpy()[0].astype(float)
    # Analytic volume mass, not inverse mass or the production COM operator.
    m=np.zeros(s.n_node)
    for ids in s._conn_host:
        volume=abs(np.linalg.det((s._X_host[ids[1:]]-s._X_host[ids[0]]).T))/6.
        m[ids]+=1000.*volume/4.
    com=(m[:,None]*initial_x).sum(axis=0)/m.sum()
    run=ResidentCorotationalPlaneDrop(s,point=(0,0,0),normal=(0,1,0),
             stiffness=k,gravity=g,dt=1e-5,steps=3,frame_interval=1)
    run.run()
    out=run.extract()
    h,frames=out["history"],out["frames"]
    np.testing.assert_allclose(frames["positions"][0],initial_x,rtol=0,atol=1e-12)
    np.testing.assert_allclose(frames["positions"]-s._X_host,frames["displacement"],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(h["time_s"],frames["time_s"])
    for row,(x,v) in enumerate(zip(frames["positions"],frames["velocity"].astype(float))):
        expected=oracle(s._X_host,s._conn_host,x,v,com,k,g)
        for key,val in expected.items():
            if key=="cauchy_stress_pa":
                assert np.linalg.norm(h[key][row]-val)/np.linalg.norm(val) <= 5e-4
            elif key=="strain_energy_j":
                assert abs(h[key][row]/val-1.) <= 1e-5
            else:
                np.testing.assert_allclose(h[key][row],val,rtol=1e-12,atol=1e-12,err_msg=key)
    assert abs(h["gravity_work_j"][0]) < 1e-12
    # Demonstrate that COM x total force is not the required contact torque.
    assert np.linalg.norm(h["contact_torque_nm"][0]-
        np.cross(h["com_position_m"][0],h["contact_force_n"][0])) > 1.
    if not two:
        assert h["strain_energy_j"][0] == pytest.approx(6.14/6.,rel=1e-5)
        assert h["minimum_jacobian"][0] == pytest.approx(1.0006995999,abs=1e-12)


def test_coupled_contact_path_matches_synchronous_numpy_contact(device):
    a,b=[specimen(device) for _ in range(2)]
    k=np.array([1000.,2000.,3000.,4000.])
    gravity=np.array([.4,-9.81,.7])
    run=ResidentCorotationalPlaneDrop(b,point=(0,0,0),normal=(0,1,0),
             stiffness=k,gravity=gravity,dt=1e-5,steps=20,frame_interval=1,
             velocity_precision="float32", time_scheme="legacy_kick_drift")
    masses=a.m_node.numpy().astype(float)
    offset=a._position_offset.numpy()[0].astype(float)
    positions=[]; velocities=[]
    for row in range(21):
        x=a._X_host+a.u.numpy()+offset
        positions.append(x.copy());velocities.append(a.v.numpy().copy())
        if row<20:
            force=masses[:,None]*gravity
            force[:,1]+=k*np.maximum(-x[:,1],0.)
            a.step(1e-5, f_ext=force)
    run.run()
    out=run.extract()
    np.testing.assert_allclose(out["frames"]["positions"],positions,rtol=0,atol=1e-12)
    np.testing.assert_allclose(out["frames"]["velocity"],velocities,rtol=0,atol=1e-7)
    np.testing.assert_allclose(a.u.numpy(),b.u.numpy(),rtol=0,atol=1e-12)
