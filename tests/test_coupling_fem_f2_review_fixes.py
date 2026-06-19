"""Regression tests for the F2 FemCoupler adversarial-review findings
(loop_fem/work/codex_F2_kernel_review.md):
  1. large-coordinate writeback adds the origin in fp64 -> no double-rounding
     drift (zero deformation must not move the mesh beyond the fp32 floor).
  2. mode-switch rebind resets owned_meshes (no stale coupler-driven mesh).
  3. known-limit: F2 does NOT update the DEM surface-velocity table (v1).
"""
import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler, _fem_to_skin

DEV = "cpu"
_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def _column(a=0.02, H=0.04, nz=4, shift=(0.0, 0.0, 0.0)):
    xs = np.linspace(-a / 2, a / 2, 3)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * 3 + j) * (nz + 1) + k
    nodes = np.zeros((3 * 3 * (nz + 1), 3))
    for i in range(3):
        for j in range(3):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = [xs[i], xs[j], zs[k]]
    nodes = nodes + np.asarray(shift, float)
    elems = []
    for i in range(2):
        for j in range(2):
            for k in range(nz):
                h = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                     nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX6:
                    elems.append([h[t[0]], h[t[1]], h[t[2]], h[t[3]]])
    bottom = [nid(i, j, 0) for i in range(3) for j in range(3)]
    top_ids = [nid(i, j, nz) for i in range(3) for j in range(3)]
    tmap = {t: m for m, t in enumerate(top_ids)}
    faces = []
    for i in range(2):
        for j in range(2):
            q = [tmap[nid(i, j, nz)], tmap[nid(i + 1, j, nz)],
                 tmap[nid(i + 1, j + 1, nz)], tmap[nid(i, j + 1, nz)]]
            faces += [q[0], q[1], q[2], q[0], q[2], q[3]]
    return (np.array(nodes), np.array(elems, int), bottom,
            {"vertices": nodes[top_ids].tolist(), "faces": faces},
            np.array(top_ids, np.int32))


def _sim(mesh, box=2.0):
    sim = DEMSolver(n=1, radius=3e-3, mass=1e-4, box_lo=(-box, -box, -box),
                 box_hi=(box, box, box), model='hertz', e_star=1e6, nu=0.3,
                 beta=0.9, mu=0.0, open_faces=(False,) * 6, gravity=(0, 0, -9.81),
                 global_damping=5.0, meshes=[mesh], device=DEV)
    return sim


# --- finding 1: large-coordinate writeback has no double-rounding drift ----
@pytest.mark.parametrize("base", [0.0, 1.0e4, 1.0e5])
def test_large_coordinate_writeback_no_drift(base):
    nodes, elems, bottom, mesh, v2n = _column(shift=(base, base, base))
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV,
                   fixed_nodes=bottom)
    cpl = FemCoupler(fem, bidirectional=True)
    # explicit map: bind coordinate-matching tol is fp32-limited at large coords
    cpl.bind(_sim(mesh, box=base + 2.0), 0, vertex_to_node=v2n)
    initial = np.asarray(mesh["vertices"], np.float32)
    # zero deformation: writeback must reproduce the absolute mesh, no drift
    wp.launch(_fem_to_skin, dim=cpl._n_vert, device=DEV,
              inputs=[fem.x, cpl._v2n, cpl._origin_vec, cpl._msh.points])
    out = cpl._msh.points.numpy()
    drift = np.max(np.abs(out - initial))
    # fp32 floor at this coordinate scale (NOT the ~1e-2 double-rounding drift)
    assert drift <= 4.0 * np.spacing(np.float32(max(base, 1.0)))


# --- finding 2: mode-switch rebind resets owned_meshes --------------------
def test_mode_switch_rebind_resets_owned_meshes():
    nodes, elems, bottom, mesh, v2n = _column()
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV,
                   fixed_nodes=bottom)
    cpl = FemCoupler(fem, bidirectional=True)
    cpl.bind(_sim(mesh), 0, vertex_to_node=v2n)
    assert cpl.owned_meshes == (0,)
    cpl.bidirectional = False                 # public toggle
    cpl.bind(_sim(mesh), 0, vertex_to_node=v2n)
    assert cpl.owned_meshes == ()             # no stale coupler-driven mesh


# --- finding 3: known-limit — F2 does not update DEM surface velocity ------
def test_f2_surface_velocity_table_stays_zero_known_limit():
    nodes, elems, bottom, mesh, v2n = _column()
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV,
                   fixed_nodes=bottom, global_damping=20.0)
    sim = _sim(mesh)
    sim.x = wp.array(np.array([[0.0, 0.0, 0.04 + 3e-3 - 2e-6]], np.float32),
                     dtype=wp.vec3, device=DEV)
    cpl = FemCoupler(fem, bidirectional=True)
    cpl.bind(sim, 0, vertex_to_node=v2n)
    sim.register_coupler(cpl)
    for _ in range(50):
        sim.step(2e-6)
    # documents the v1 limitation: the mesh geometry deforms, but the per-mesh
    # rigid surface-velocity row is NOT updated (deforming surface velocity is
    # not fed to the DEM contact kernel). If this ever becomes nonzero, F2 grew
    # velocity feedback and this guard should be revisited.
    assert np.allclose(sim._mesh_vels.numpy()[0], 0.0)
