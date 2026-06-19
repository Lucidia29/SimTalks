"""T0-M5: MBD-driven mesh boundary vs the existing kinematic motion path.

Same physics, two code paths: a tumbler box spun at constant omega either by
the prescribed-motion machinery (sim._advance_meshes closed form) or by an
MBD body (revolute + angle driver) driving the skin via ParticleMbdCoupling.

Two layers of comparison:
  1. skin vertices after N steps — pure drive-path equivalence, no chaos;
  2. particle end state — end-to-end, short window to bound the chaotic
     amplification of fp32-level path differences through contacts.
"""
import numpy as np
import warp as wp

from simtalks.particle.engine import DEMSolver
from simtalks.multibody import MBDSolver
from simtalks.coupling.particle_mbd import ParticleMbdCoupling

OMEGA = 10.0
HALF = 0.1


def _device():
    """Run on CUDA when available so the GPU gate actually exercises the
    coupling launches (their cross-domain reads were the GPU segfault); fall
    back to CPU locally. sim and MBD must share this device."""
    return "cuda" if wp.is_cuda_available() else "cpu"


def _box_mesh(half=HALF):
    v = np.array([[sx * half, sy * half, sz * half]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                 dtype=np.float64)
    # 12 triangles over the 6 faces of the cube (winding irrelevant —
    # contact uses unsigned closest-point queries)
    f = np.array([
        [0, 1, 3], [0, 3, 2],      # x = -h
        [4, 6, 7], [4, 7, 5],      # x = +h
        [0, 4, 5], [0, 5, 1],      # y = -h
        [2, 3, 7], [2, 7, 6],      # y = +h
        [0, 2, 6], [0, 6, 4],      # z = -h
        [1, 5, 7], [1, 7, 3],      # z = +h
    ], dtype=np.int32)
    return v, f


def _particles():
    x = np.array([[0.03, -0.05, 0.02],
                  [-0.04, -0.05, -0.02],
                  [0.0, -0.02, 0.0],
                  [-0.02, 0.01, 0.03]])
    v = np.zeros_like(x)
    return x, v


def _make_sim(mesh_omega, device):
    verts, faces = _box_mesh()
    x0, v0 = _particles()
    sim = DEMSolver(
        n=len(x0), radius=0.015, mass=0.01,
        box_lo=(-1.0, -1.0, -1.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=1.0e4, cn=2.0, kt=2857.0, ct=2.0, mu=0.4,
        meshes=[{"vertices": verts, "faces": faces,
                 "velocity": (0.0, 0.0, 0.0),
                 "omega": (0.0, 0.0, mesh_omega),
                 "pivot": (0.0, 0.0, 0.0)}],
        device=device)
    sim.set_state(x=x0, v=v0)
    return sim


def test_t0_m5_drum_equivalence():
    dt = 1e-4
    n_steps = 2000                       # 0.2 s, ~1/3 turn
    dev = _device()

    # path A: prescribed kinematic rotation
    sim_kin = _make_sim(mesh_omega=OMEGA, device=dev)

    # path B: MBD body, revolute + constant-speed driver, coupled skin
    sim_mbd = _make_sim(mesh_omega=0.0, device=dev)
    mbd = MBDSolver(gravity=(0.0, -9.81, 0.0), device=dev)   # same device as sim
    drum = mbd.add_body(mass=1.0, inertia=np.diag([0.01] * 3),
                        x=(0.0, 0.0, 0.0), w=(0.0, 0.0, OMEGA))
    mbd.add_revolute(drum, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    mbd.add_angle_driver(drum, MBDSolver.GROUND, point=(0, 0, 0),
                         axis=(0, 0, 1), omega=OMEGA)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim_mbd, mesh_index=0, body=drum)
    sim_mbd.register_coupler(cpl)

    for _ in range(n_steps):
        sim_kin.step(dt)
        sim_mbd.step(dt)

    # 1) drive-path equivalence: skin vertices coincide
    pts_kin = sim_kin.meshes[0].points.numpy()
    pts_mbd = sim_mbd.meshes[0].points.numpy()
    dv = np.linalg.norm(pts_kin - pts_mbd, axis=1).max()
    assert dv < 5e-6, f"skin vertex divergence {dv:.2e}"

    # MBD body really turned (driver tracked): angle ~ OMEGA * t
    st = mbd.get_state()
    qz, qw = st["q"][0][2], st["q"][0][3]
    angle = 2.0 * np.arctan2(qz, qw)
    expect = (OMEGA * n_steps * dt) % (2 * np.pi)
    diff = abs(angle % (2 * np.pi) - expect)
    diff = min(diff, 2 * np.pi - diff)
    assert diff < 1e-4

    # 2) end-to-end: particle states agree to fp32-path tolerance
    xs_kin, vs_kin = sim_kin.get_state()
    xs_mbd, vs_mbd = sim_mbd.get_state()
    dx = np.abs(xs_kin - xs_mbd).max()
    assert dx < 1e-5, f"particle divergence {dx:.2e}"
    assert np.isfinite(vs_mbd).all()


def test_t0_m6_static_load_feedback():
    """T0-M6: a single sphere rests under gravity on an MBD-driven plate; the
    contact reaction feeds back to the plate body and is checked analytically.

    The plate is held horizontal by a revolute (axis z) + a zero-rate angle
    driver, COM on the hinge axis so the plate's own weight makes no axial
    torque — isolating the particle term. At rest the sphere's weight mg presses
    at horizontal lever d, so the fed-back axial torque is -m*g*d and the motor's
    holding torque is +m*g*d. This pins the whole upstream chain (mw staging ->
    two-stage gather -> f_ext/t_ext -> mbd.step -> driver multiplier)."""
    dev = _device()
    g, m, r, d, L = 9.81, 0.01, 0.01, 0.05, 0.15

    verts = np.array([[-L, 0.0, -L], [L, 0.0, -L],
                      [L, 0.0, L], [-L, 0.0, L]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    x0 = np.array([[d, r + 0.002, 0.0]])        # just above the plate
    v0 = np.zeros_like(x0)
    sim = DEMSolver(
        n=1, radius=r, mass=m, box_lo=(-1.0, -1.0, -1.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=1.0e4, cn=3.0, kt=2857.0, ct=2.0, mu=0.4,
        gravity=(0.0, -g, 0.0),
        meshes=[{"vertices": verts, "faces": faces,
                 "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 0.0, 0.0),
                 "pivot": (0.0, 0.0, 0.0)}],
        device=dev)
    sim.set_state(x=x0, v=v0)

    mbd = MBDSolver(gravity=(0.0, -g, 0.0), device=dev)
    plate = mbd.add_body(mass=1.0, inertia=np.diag([0.02, 0.02, 0.02]),
                         x=(0.0, 0.0, 0.0))      # COM on the hinge axis
    mbd.add_revolute(plate, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    jd = mbd.add_angle_driver(plate, MBDSolver.GROUND, point=(0, 0, 0),
                              axis=(0, 0, 1), omega=0.0)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim, mesh_index=0, body=plate)
    sim.register_coupler(cpl)

    dt = 1e-4
    for _ in range(8000):                        # 0.8 s — settle under damping
        sim.step(dt)

    tau = m * g * d                              # analytic axial torque
    # fed-back contact torque about the hinge axis z = -m g d
    t_ext = mbd.t_ext.numpy()[plate]
    assert abs(t_ext[2] + tau) / tau < 1e-3, f"fed-back torque {t_ext[2]:.3e}"
    # reaction force on the body ~ particle weight, downward
    f_ext = mbd.f_ext.numpy()[plate]
    assert abs(f_ext[1] + m * g) / (m * g) < 1e-3, f"reaction Fy {f_ext[1]:.3e}"
    # motor holding torque = +m g d
    lam = mbd.joint_multipliers(jd)[0]
    assert abs(abs(lam) - tau) / tau < 1e-3, f"driver torque {lam:.3e}"
    # energy budget: settled (KE -> 0) and finite, no blow-up
    xs, vs = sim.get_state()
    assert np.isfinite(vs).all()
    ke = 0.5 * m * float((vs ** 2).sum())
    assert ke < 1e-6, f"not settled, KE={ke:.2e}"


def _coupled_pile_run(n_steps):
    """A few particles dropped onto a held MBD plate, several contacts feeding
    the upstream gather. Returns the fed-back wrench + body pose + particle
    state after n_steps. Used by the bitwise-determinism regression."""
    dev = _device()
    g, m, r, L = 9.81, 0.01, 0.012, 0.15
    verts = np.array([[-L, 0.0, -L], [L, 0.0, -L],
                      [L, 0.0, L], [-L, 0.0, L]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    x0 = np.array([[-0.05, r + 0.002, 0.00], [0.00, r + 0.002, 0.02],
                   [0.05, r + 0.002, -0.02], [0.03, r + 0.05, 0.00]])
    sim = DEMSolver(
        n=len(x0), radius=r, mass=m, box_lo=(-1.0, -1.0, -1.0),
        box_hi=(1.0, 1.0, 1.0), model="linear", kn=1.0e4, cn=3.0, kt=2857.0,
        ct=2.0, mu=0.4, gravity=(0.0, -g, 0.0),
        meshes=[{"vertices": verts, "faces": faces,
                 "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 0.0, 0.0),
                 "pivot": (0.0, 0.0, 0.0)}],
        device=dev)
    sim.set_state(x=x0, v=np.zeros_like(x0))
    mbd = MBDSolver(gravity=(0.0, -g, 0.0), device=dev)
    plate = mbd.add_body(mass=1.0, inertia=np.diag([0.02, 0.02, 0.02]),
                         x=(0.0, 0.0, 0.0))
    mbd.add_revolute(plate, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    mbd.add_angle_driver(plate, MBDSolver.GROUND, point=(0, 0, 0),
                         axis=(0, 0, 1), omega=0.0)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim, mesh_index=0, body=plate)
    sim.register_coupler(cpl)
    for _ in range(n_steps):
        sim.step(1e-4)
    st = mbd.get_state()
    xs, vs = sim.get_state()
    return (mbd.f_ext.numpy().copy(), mbd.t_ext.numpy().copy(),
            st["x"].copy(), st["q"].copy(), xs.copy(), vs.copy())


def test_coupling_determinism_bitwise():
    """Two identical coupled runs are bitwise-identical in the fed-back wrench,
    the MBD body pose, and the particle state. The upstream stage+reduce gather
    is atomic-free and fixed-order (ascending i), so the T0-16 determinism moat
    holds with the coupling live (mirrors test_couplers' probe-gather check for
    the full ParticleMbdCoupling path)."""
    a = _coupled_pile_run(2000)
    b = _coupled_pile_run(2000)
    names = ["f_ext", "t_ext", "body_x", "body_q", "part_x", "part_v"]
    for name, ra, rb in zip(names, a, b):
        assert np.array_equal(ra, rb), f"{name} not bitwise-identical"


def test_coupling_device_mismatch_guard():
    """bind() must reject an MBDSolver on a different device than the sim — on
    CUDA that mismatch is a hard segfault inside the launch (foreign device
    pointer), which is how the GPU regression originally died. The guard turns
    it into a clear error. Forced here with a sentinel so it is deterministic
    on a CPU-only box (no second real device needed)."""
    import pytest
    sim = _make_sim(mesh_omega=0.0, device="cpu")
    mbd = MBDSolver(gravity=(0.0, -9.81, 0.0), device="cpu")
    drum = mbd.add_body(mass=1.0, inertia=np.diag([0.01] * 3), x=(0, 0, 0))
    mbd.add_revolute(drum, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    mbd.device = object()                  # sentinel: unequal to any wp.Device
    with pytest.raises(ValueError, match="device"):
        cpl.bind(sim, mesh_index=0, body=drum)
