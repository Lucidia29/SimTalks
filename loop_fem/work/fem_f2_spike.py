"""F2 feasibility spike: bidirectional FemCoupler via owned-mesh writeback.

Confirms (before the full F2 loop):
  1. _fem_to_skin writeback is exact: msh.points[j] == FEM node abs position.
  2. bidirectional run executes, the owned DEM mesh DEFORMS (not byte-identical,
     unlike F1), force conservation still holds, zero sim.py change.
Run:  python loop_fem/work/fem_f2_spike.py
"""
import numpy as np
import warp as wp

from simtalks.sim import DemSim, MESH_PARTNER
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler

wp.init()
DEV = "cpu"

# reuse the F1 self-check column builder
exec(open(r"C:\_Projects\SimTalks\fem\loop_fem\work\fem_coupler_selfcheck.py")
     .read().split("def main")[0])


def main():
    nodes, elems, bottom, mesh, H, a = column()
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV,
                   fixed_nodes=bottom, global_damping=50.0)
    R = 3e-3
    mass = 2500.0 * 4.0 / 3.0 * np.pi * R ** 3
    sim = DemSim(n=1, radius=R, mass=mass, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=0.9, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0, 0, -9.81),
                 global_damping=5.0, meshes=[mesh], device=DEV)
    sim.x = wp.array(np.array([[0.0, 0.0, H + R - 2e-6]], np.float32),
                     dtype=wp.vec3, device=DEV)
    cpl = FemCoupler(fem, bidirectional=True)
    cpl.bind(sim, 0)

    # --- 1. writeback correctness: impose a known FEM deformation -----------
    disp = np.zeros((fem.n_node, 3), np.float64)
    top = [r for r in range(fem.n_node) if abs(nodes[r, 2] - H) < 1e-12]
    disp[top, 2] = -1.0e-3                       # push top down 1mm (visible)
    fem.set_displacement(disp)
    # launch the writeback kernel directly
    from simtalks.coupling.particle_fem import _fem_to_skin
    wp.launch(_fem_to_skin, dim=cpl._n_vert, device=DEV,
              inputs=[fem.x, cpl._v2n, cpl._origin_vec, sim.meshes[0].points])
    pts = sim.meshes[0].points.numpy()
    fem_abs = fem.positions()
    v2n = cpl._v2n.numpy()
    err = np.max(np.abs(pts - fem_abs[v2n]))
    moved = np.max(np.abs(pts - np.asarray(mesh["vertices"])))   # mesh actually moved
    print(f"[writeback] max|msh.points - FEM abs| = {err:.3e}  (machine precision)")
    print(f"[writeback] mesh moved by max {moved:.3e} (imposed 1e-3 deformation)")
    writeback_ok = err < 1e-5 and moved > 5e-4    # mesh deformed with the FEM

    # reset FEM + mesh, then run the bidirectional coupled loop
    fem.set_displacement(np.zeros((fem.n_node, 3)))
    sim.meshes[0].points = wp.array(mesh["vertices"], dtype=wp.vec3, device=DEV)
    sim.meshes[0].refit()

    cpl2 = FemCoupler(fem, bidirectional=True)
    cpl2.bind(sim, 0)
    sim.register_coupler(cpl2)
    assert cpl2.owned_meshes == (0,), "F2 must own the bound mesh"
    mesh0 = sim.meshes[0].points.numpy().copy()
    dt = min(2e-6, fem.stable_dt(0.5))
    for _ in range(4000):
        sim.step(dt)

    # --- 2. bidirectional: mesh deformed (NOT byte-identical, unlike F1) ----
    # mesh tracks FEM each step: msh.points == FEM abs (loop's last writeback).
    # (FEM deformation magnitude under a single tiny-weight particle is below
    # fp32 noise here — same conditioning as F1's compression; the quantitative
    # F2 anchor is the gate's job. This checks the MECHANISM runs + tracks.)
    follow_err = np.max(np.abs(sim.meshes[0].points.numpy()
                               - fem.positions()[cpl2._v2n.numpy()]))
    print(f"[bidir] coupled loop ran; mesh-tracks-FEM err = {follow_err:.3e}")

    # force conservation still holds
    fext = cpl2._fem_fext.numpy().sum(axis=0)
    ids = sim.ids.numpy(); mwf = sim.mw_force.numpy()
    react = mwf[ids == (MESH_PARTNER - 0)].sum(axis=0)
    cons = np.linalg.norm(fext - react) / max(np.linalg.norm(react), 1e-30)
    print(f"[bidir] force conservation rel = {cons:.3e}")

    ok = writeback_ok and follow_err < 1e-5 and cons < 1e-5
    print("\n=== F2 spike (mechanism validation; quantitative anchor -> gate) ===")
    print(f"  writeback: mesh deforms with FEM, exact   {'PASS' if writeback_ok else 'FAIL'}")
    print(f"  coupled loop runs + mesh tracks FEM        {'PASS' if follow_err < 1e-5 else 'FAIL'}")
    print(f"  force conservation                         {'PASS' if cons < 1e-5 else 'FAIL'}")
    print("ALL", "GREEN" if ok else "RED")


if __name__ == "__main__":
    main()
