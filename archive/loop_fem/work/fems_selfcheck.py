"""FEM-S pre-review self-check for simtalks.solid.fem_explicit (F0).

Independent of Codex's golden standard. Verifies, before the adversarial
review, that the Warp kernels compile and the core anchors hold:
  1. Patch test P1 (constant stress reproduced) + P2 (interior self-equil).
  2. Rigid translation (zero internal force, energy/momentum conserved).
  3. Energy conservation of undamped free vibration.
  4. Axial wave speed c = sqrt(E/rho) on a nu=0 bar (quick coarse run).
Run:  python loop_fem/work/fems_selfcheck.py
"""
import numpy as np
import warp as wp

from simtalks.solid import FemSolid

DEV = "cpu"


# --------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------
def cube_interior_mesh():
    """Unit cube, 8 boundary corners + 1 off-center interior apex => 12 tets."""
    corners = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    interior = np.array([[0.41, 0.57, 0.46]])   # jittered off-center
    nodes = np.vstack([corners, interior])
    apex = 8
    quads = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
             [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    elems = []
    for a, b, c, d in quads:
        elems.append([apex, a, b, c])
        elems.append([apex, a, c, d])
    return nodes, np.array(elems, int), apex, list(range(8))


_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def bar_mesh(L, h, nx):
    """Slender [L,h,h] bar, nx cells along x, each hex split into 6 tets."""
    def idx(i, j, k):
        return i * 4 + j * 2 + k
    nodes = np.zeros(((nx + 1) * 4, 3))
    dx = L / nx
    for i in range(nx + 1):
        for j in range(2):
            for k in range(2):
                nodes[idx(i, j, k)] = [i * dx, j * h, k * h]
    elems = []
    for i in range(nx):
        hexn = [idx(i, 0, 0), idx(i + 1, 0, 0), idx(i + 1, 1, 0), idx(i, 1, 0),
                idx(i, 0, 1), idx(i + 1, 0, 1), idx(i + 1, 1, 1), idx(i, 1, 1)]
        for t in _HEX6:
            elems.append([hexn[t[0]], hexn[t[1]], hexn[t[2]], hexn[t[3]]])
    x0_nodes = [idx(0, j, k) for j in range(2) for k in range(2)]
    xL_nodes = [idx(nx, j, k) for j in range(2) for k in range(2)]
    return nodes, np.array(elems, int), x0_nodes, xL_nodes


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def check_patch():
    nodes, elems, apex, boundary = cube_interior_mesh()
    E, nu, rho = 2.0e9, 0.3, 2700.0
    fem = FemSolid(nodes, elems, E=E, nu=nu, rho=rho, device=DEV)
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    G = np.array([[0.010, 0.020, -0.005],
                  [0.003, 0.013, 0.007],
                  [0.004, -0.002, 0.009]])
    eps = 0.5 * (G + G.T)
    sig_star = lam * np.trace(eps) * np.eye(3) + 2 * mu * eps
    x_aff = nodes + nodes @ G.T            # u_i = G @ X_i
    fem.set_state(x=x_aff)
    sigs = fem.element_stresses()
    err1 = max(np.linalg.norm(s - sig_star) for s in sigs) / np.linalg.norm(sig_star)
    fint = fem.internal_force()
    fb = max(np.linalg.norm(fint[i]) for i in boundary)
    res2 = np.linalg.norm(fint[apex]) / fb
    print(f"[P1] max element stress rel err = {err1:.3e}   (tol 1e-5)")
    print(f"[P2] interior self-equil residual = {res2:.3e}   (tol 1e-5)")
    return err1 < 1e-5 and res2 < 1e-5


def check_rigid():
    nodes, elems, apex, boundary = cube_interior_mesh()
    fem = FemSolid(nodes, elems, E=2e9, nu=0.3, rho=2700.0, device=DEV)
    v0 = np.tile([1.3, -0.7, 0.5], (fem.n_node, 1)).astype(np.float32)
    fem.set_state(v=v0)
    fint = np.max(np.linalg.norm(fem.internal_force(), axis=1))
    e0 = fem.total_energy()
    dt = fem.stable_dt()
    for _ in range(200):
        fem.step(dt)
    e1 = fem.total_energy()
    drift = abs(e1 - e0) / e0
    vmean = fem.velocities().mean(axis=0)
    print(f"[rigid] max |f_int| under uniform v = {fint:.3e}")
    print(f"[rigid] energy drift = {drift:.3e}; mean v = {vmean} (want [1.3,-0.7,0.5])")
    return fint < 1e-3 and drift < 1e-4


def check_energy():
    """Undamped fundamental axial mode of a nu=0 bar; low-freq => the
    leapfrog staggered KE+PE artifact is O(omega_1*dt) << 1."""
    E, nu, rho = 1.0e7, 0.0, 1000.0
    L, h, nx = 1.0, 0.05, 40
    nodes, elems, x0, xL = bar_mesh(L, h, nx)
    fem = FemSolid(nodes, elems, E=E, nu=nu, rho=rho,
                   device=DEV, fixed_nodes=x0)
    # initial velocity = fundamental fixed-free mode shape sin(pi x / 2L)
    A = 0.5
    v = np.zeros((fem.n_node, 3), np.float32)
    v[:, 0] = A * np.sin(np.pi * nodes[:, 0] / (2 * L))
    dt = fem.stable_dt(safety=0.5)
    fem.set_state(x=nodes, v=v)
    e0 = fem.total_energy_sync(dt)
    emax, emin = e0, e0
    for _ in range(8000):
        fem.step(dt)
        e = fem.total_energy_sync(dt)
        emax, emin = max(emax, e), min(emin, e)
    drift = (emax - emin) / e0
    print(f"[energy] synchronized total-energy band = {drift:.3e}   (tol 1e-2)")
    return drift < 1e-2


def check_wave():
    """Axial wave speed via velocity half-amplitude crossing at a mid-bar
    monitor (avoids the leading-edge lattice precursor and end reflection)."""
    E, nu, rho = 1.0e7, 0.0, 1000.0      # nu=0 => c = sqrt(E/rho) exact
    c = np.sqrt(E / rho)
    L, h, nx = 2.0, 0.05, 80
    nodes, elems, x0, xL = bar_mesh(L, h, nx)
    fem = FemSolid(nodes, elems, E=E, nu=nu, rho=rho, device=DEV)
    v0 = 0.02
    fem.set_driven_velocity(x0, [v0, 0.0, 0.0])   # velocity-step at x=0 face
    dt = fem.stable_dt(safety=0.5)
    mon = int(round(0.75 * nx)) * 4           # axis node at x ~ 0.75 L
    x_mon = nodes[mon, 0]
    t_arr = None
    for n in range(40000):
        fem.step(dt)
        if fem.velocities()[mon, 0] >= 0.5 * v0:   # front half-amplitude
            t_arr = (n + 1) * dt
            break
    if t_arr is None:
        print("[wave] FRONT NEVER ARRIVED")
        return False
    c_meas = x_mon / t_arr
    err = abs(c_meas - c) / c
    print(f"[wave] c_meas = {c_meas:.2f}  vs  sqrt(E/rho) = {c:.2f}  "
          f"rel err = {err:.3e}   (tol 3e-2)")
    return err < 3e-2


if __name__ == "__main__":
    wp.init()
    results = {
        "patch": check_patch(),
        "rigid": check_rigid(),
        "energy": check_energy(),
        "wave": check_wave(),
    }
    print("\n=== FEM-S self-check ===")
    for k, ok in results.items():
        print(f"  {k:8s} {'PASS' if ok else 'FAIL'}")
    print("ALL", "GREEN" if all(results.values()) else "RED")
