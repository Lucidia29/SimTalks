"""Regression tests for the F1 FemCoupler adversarial-review findings.

Guards the fail-loud / robustness fixes from
loop_fem/work/codex_F1_kernel_review.md so they cannot regress:
  - clamped barycentric: a contact point outside the face -> non-negative,
    sum-to-one weights (no non-physical nodal loads).
  - degenerate mesh face rejected at bind.
  - vertex_to_node must be injective (per-surface-vertex reduce overwrites).
  - one FemSolid <-> one FemCoupler (double registration fails loud).
  - bound mesh acquiring prescribed motion after bind fails loud in update.
"""
import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler, _barycentric

DEV = "cpu"


# --- clamped barycentric (finding 4) --------------------------------------
@wp.kernel
def _bary_probe(cp: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3,
                out: wp.array(dtype=wp.vec3)):
    out[0] = _barycentric(cp, v0, v1, v2)


def _bary(cp, v0, v1, v2):
    out = wp.zeros(1, dtype=wp.vec3, device=DEV)
    wp.launch(_bary_probe, dim=1, device=DEV,
              inputs=[wp.vec3(*cp), wp.vec3(*v0), wp.vec3(*v1), wp.vec3(*v2), out])
    return out.numpy()[0]


def test_clamped_barycentric_inside_point_exact():
    v0, v1, v2 = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    w = _bary((0.2, 0.3, 0.0), v0, v1, v2)   # interior point, weights (0.5,0.2,0.3)
    assert np.allclose(w, [0.5, 0.2, 0.3], atol=1e-6)


def test_clamped_barycentric_outside_point_no_negative():
    v0, v1, v2 = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    w = _bary((-0.5, -0.5, 0.0), v0, v1, v2)  # well outside the triangle
    assert np.all(w >= -1e-7)                 # no negative nodal loads
    assert abs(float(np.sum(w)) - 1.0) < 1e-6   # still conserves force


# --- a small FEM column + DEM mesh fixture --------------------------------
_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def _column(a=0.02, H=0.04, nz=4):
    xs = np.linspace(-a / 2, a / 2, 3)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * 3 + j) * (nz + 1) + k
    nodes = np.zeros((3 * 3 * (nz + 1), 3))
    for i in range(3):
        for j in range(3):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = [xs[i], xs[j], zs[k]]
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
            len(top_ids), H)


def _fem(nodes, elems, bottom):
    return FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV,
                    fixed_nodes=bottom, global_damping=50.0)


def _sim(mesh, H):
    R = 3e-3
    mass = 2500.0 * 4.0 / 3.0 * np.pi * R ** 3
    sim = DEMSolver(n=1, radius=R, mass=mass, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=0.9, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0, 0, -9.81),
                 global_damping=5.0, meshes=[mesh], device=DEV)
    sim.x = wp.array(np.array([[0.0, 0.0, H + R - 2e-6]], np.float32),
                     dtype=wp.vec3, device=DEV)
    return sim


# --- finding 2: one solid <-> one coupler ---------------------------------
def test_double_coupler_owner_guard():
    nodes, elems, bottom, mesh, nv, H = _column()
    fem = _fem(nodes, elems, bottom)
    sim = _sim(mesh, H)
    c1 = FemCoupler(fem); c1.bind(sim, 0); sim.register_coupler(c1)
    c2 = FemCoupler(fem); c2.bind(sim, 0)
    with pytest.raises(ValueError):
        sim.register_coupler(c2)


# --- finding 3: degenerate face rejected ----------------------------------
def test_degenerate_face_rejected_at_bind():
    nodes, elems, bottom, mesh, nv, H = _column()
    # collapse one top triangle: duplicate a vertex in a face
    bad = dict(mesh)
    f = list(mesh["faces"])
    f[0] = f[1]                       # face 0 now has two equal vertices -> area 0
    bad["faces"] = f
    fem = _fem(nodes, elems, bottom)
    sim = _sim(bad, H)
    with pytest.raises(ValueError):
        FemCoupler(fem).bind(sim, 0)


# --- finding 7: non-injective vertex_to_node rejected ---------------------
def test_noninjective_vertex_to_node_rejected():
    nodes, elems, bottom, mesh, nv, H = _column()
    fem = _fem(nodes, elems, bottom)
    sim = _sim(mesh, H)
    bad_v2n = np.zeros(nv, dtype=np.int32)        # all mesh verts -> FEM node 0
    with pytest.raises(ValueError):
        FemCoupler(fem).bind(sim, 0, vertex_to_node=bad_v2n)


# --- finding 6: late prescribed motion fails loud -------------------------
def test_late_mesh_motion_fails_loud():
    nodes, elems, bottom, mesh, nv, H = _column()
    fem = _fem(nodes, elems, bottom)
    sim = _sim(mesh, H)
    cpl = FemCoupler(fem); cpl.bind(sim, 0); sim.register_coupler(cpl)
    sim.step(2e-6)                                 # fine while static
    if not hasattr(sim, "set_mesh_motion"):
        pytest.skip("DEMSolver.set_mesh_motion not available")
    sim.set_mesh_motion(velocity=(0.0, 0.0, 1.0), index=0)
    with pytest.raises(ValueError):
        sim.step(2e-6)
