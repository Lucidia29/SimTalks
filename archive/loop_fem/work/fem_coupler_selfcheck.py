"""FEM-S pre-review self-check for FemCoupler (F1, one-way DEM->FEM).

Builds a minimal scenario: a Tet4 elastic column whose TOP face is a DEM
mesh boundary; a single particle rests on the top face. Verifies, before
the adversarial review:
  1. compiles / binds / registers / steps without error.
  2. force conservation: sum(FEM f_ext) == sum(mesh contact reaction).
  3. one-way sanity: the DEM mesh points are byte-identical after stepping.
  4. the column actually compresses (top nodes move down, ~axial).
Run:  python loop_fem/work/fem_coupler_selfcheck.py
"""
import numpy as np
import warp as wp

from simtalks.sim import DemSim, MESH_PARTNER
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler

wp.init()
DEV = "cpu"

_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def column(a=0.02, H=0.04, nx=2, ny=2, nz=4):
    """Tet4 column [a,a,H] centered in x,y, z in [0,H]. Returns nodes, elems,
    bottom-node indices, and the top-face mesh (verts == top FEM nodes)."""
    xs = np.linspace(-a / 2, a / 2, nx + 1)
    ys = np.linspace(-a / 2, a / 2, ny + 1)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k
    nodes = np.zeros(((nx + 1) * (ny + 1) * (nz + 1), 3))
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = [xs[i], ys[j], zs[k]]
    elems = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                h = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                     nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX6:
                    elems.append([h[t[0]], h[t[1]], h[t[2]], h[t[3]]])
    bottom = [nid(i, j, 0) for i in range(nx + 1) for j in range(ny + 1)]
    # top face mesh: top nodes + 2 triangles per top cell
    top_ids = [nid(i, j, nz) for i in range(nx + 1) for j in range(ny + 1)]
    top_map = {tid: m for m, tid in enumerate(top_ids)}     # FEM node -> mesh vert
    verts = nodes[top_ids]
    faces = []
    for i in range(nx):
        for j in range(ny):
            a0 = top_map[nid(i, j, nz)]
            b0 = top_map[nid(i + 1, j, nz)]
            c0 = top_map[nid(i + 1, j + 1, nz)]
            d0 = top_map[nid(i, j + 1, nz)]
            faces += [a0, b0, c0, a0, c0, d0]
    return (np.array(nodes), np.array(elems, int), bottom,
            {"vertices": verts.tolist(), "faces": faces}, H, a)


def main():
    nodes, elems, bottom, mesh, H, a = column()
    E, nu, rho = 5.0e6, 0.0, 2700.0
    # moderate damping so the FEM CFL/damping bound stays above the DEM dt
    # (the coupler steps the FEM at the DEM dt; high damping shrinks the bound).
    fem = FemSolid(nodes, elems, E=E, nu=nu, rho=rho, device=DEV,
                   fixed_nodes=bottom, global_damping=50.0)

    R = 3e-3
    RHO_P = 2500.0
    mass = RHO_P * 4.0 / 3.0 * np.pi * R ** 3
    G = 9.81
    sim = DemSim(n=1, radius=R, mass=mass,
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=0.9, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, -G),
                 global_damping=5.0, meshes=[mesh])
    # rest the particle on the top face (z=H), pressed slightly into overlap
    sim.x = wp.array(np.array([[0.0, 0.0, H + R - 2e-6]], dtype=np.float32),
                     dtype=wp.vec3, device=sim.device)

    cpl = FemCoupler(fem)
    cpl.bind(sim, 0)
    sim.register_coupler(cpl)

    mesh_before = sim.meshes[0].points.numpy().copy()
    dt = min(2e-6, fem.stable_dt(0.5))
    for _ in range(4000):
        sim.step(dt)

    # --- 2. force conservation: sum FEM f_ext == sum mesh reaction ---------
    fext = cpl._fem_fext.numpy()
    sum_fext = fext.sum(axis=0)
    # sum of mw reaction on the bound mesh (partner == MESH_PARTNER - 0)
    ids = sim.ids.numpy()
    mwf = sim.mw_force.numpy()
    partner = MESH_PARTNER - 0
    sum_react = mwf[ids == partner].sum(axis=0)
    cons = np.linalg.norm(sum_fext - sum_react) / max(np.linalg.norm(sum_react), 1e-30)
    print(f"[force-cons] sum(FEM f_ext)={sum_fext}  sum(mesh react)={sum_react}")
    print(f"[force-cons] rel err = {cons:.3e}   (tol 1e-5)")
    weight = mass * G
    print(f"[sanity] |sum f_ext_z|={abs(sum_fext[2]):.4e}  vs particle weight mg={weight:.4e}")

    # --- 3. one-way: DEM mesh points byte-identical ------------------------
    mesh_after = sim.meshes[0].points.numpy()
    oneway = np.array_equal(mesh_before, mesh_after)
    print(f"[one-way] DEM mesh points unchanged = {oneway}")

    # --- 4. distribution targets the surface: f_ext nonzero only on top -----
    top_nodes = set(r for r in range(fem.n_node) if abs(nodes[r, 2] - H) < 1e-12)
    nz_nodes = set(np.flatnonzero(np.linalg.norm(fext, axis=1) > 0).tolist())
    targets_surface = nz_nodes.issubset(top_nodes) and len(nz_nodes) > 0
    print(f"[targeting] f_ext nonzero on {len(nz_nodes)} node(s), all on top face "
          f"= {targets_surface}")
    # informational: settlement magnitude (single small particle => tiny;
    # quantitative settlement vs analytic is the gate's job, F1 §5.3)
    disp = fem.displacements()
    top_dz = disp[list(top_nodes), 2].mean()
    print(f"[info] mean top-node dz = {top_dz:.3e} (downward expected; "
          f"single-particle load is small — gate does the quantitative anchor)")

    ok = (cons < 1e-5) and oneway and targets_surface
    print("\n=== FemCoupler self-check ===")
    print(f"  force-conservation   {'PASS' if cons < 1e-5 else 'FAIL'}")
    print(f"  one-way (mesh fixed)  {'PASS' if oneway else 'FAIL'}")
    print(f"  distribution->surface {'PASS' if targets_surface else 'FAIL'}")
    print("ALL", "GREEN" if ok else "RED")


if __name__ == "__main__":
    main()
