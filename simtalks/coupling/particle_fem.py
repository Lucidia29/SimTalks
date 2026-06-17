"""Particle -> FEM one-way coupling (DEM contact forces drive FEM deformation).

Stream D / FEM line, milestone F1. A FemCoupler attaches a FemSolid
(simtalks/solid, F0) to a DEM mesh boundary: the per-contact reaction
forces the DEM stages on that mesh are distributed, by triangle
barycentric weights, onto the FEM surface nodes, then the FEM solver
takes one (sub-cycled) explicit step and deforms.

One-way (F1): the FEM deforms under the contact load, but its deformation
is NOT fed back to the DEM mesh — ``owned_meshes`` stays empty, the
coupler never moves ``sim.meshes[*].points`` and never refits the BVH, so
the DEM keeps contacting the original (rigid) mesh. This deliberately
avoids the sim.py mesh-motion core (the two-way feedback is F2, which
needs a sim.py write window coordinated with mainline A).

Data path (all read from sim.py outputs, zero writes into sim.py):

    DEM compute_forces (coupler registered)
      -> sim.mw_force[i,k] = reaction ON the mesh (world frame,
                             = -force_on_particle; A staged it, 55d3a79)
      -> sim.mw_point[i,k] = world contact point cp (on the mesh surface)
      -> sim.ids[i,k] = MESH_PARTNER - mesh_index for a mesh contact
    FemCoupler.update (post_integrate hook, before _advance_meshes):
      for each contact on the bound mesh:
          q = mesh_query_point_no_sign(mesh_id, cp, r)   # reuse DEM's query
          w = barycentric(cp, v0,v1,v2)                   # explicit, clamped
          stage  w_j * fr  onto surface vertex of the face
      reduce per surface vertex -> FemSolid f_ext (scatter to FEM node)
      subcycle fem.step(dt/n_sub) x n_sub

Assembly is atomic-free and bitwise-deterministic, mirroring
ParticleMbdCoupling's wrench gather: a per-particle stage kernel writes
its own row (own-row, no atomics), a per-surface-node reduce kernel sums
each column in fixed ascending particle order. Barycentric weights are
clamped to the triangle and renormalised so they sum to 1 — the
distribution conserves force exactly (sum FEM nodal forces == sum mesh
contact reactions) and never produces non-physical negative nodal loads.

Staging is (n_particles, n_surface_vertices) — only the bound mesh's
surface nodes, not the whole FEM volume (n_surface << n_node). The local
mesh vertex index IS the staging column; the surface->FEM-node map is
applied in the reduce. (Per-contact compact staging is the next scale
step — F1 spec section 4 backlog.)

Placement note: FemCoupler lives here (next to its kernels) mirroring
ParticleMbdCoupling in particle_mbd.py, importing the Coupler ABC from
core/couplers.py (which it does not modify).

# provenance: see register #37 (F1 one-way), #38 (F2 bidirectional)
#             (pending number coord. with mainline A)
"""
import numpy as np
import warp as wp

from ..core.couplers import Coupler
from ..particle.engine import MESH_PARTNER


@wp.func
def _barycentric(cp: wp.vec3, v0: wp.vec3, v1: wp.vec3, v2: wp.vec3):
    """Clamped barycentric weights (w0,w1,w2) of cp's in-plane projection in
    triangle (v0,v1,v2). Standard projected-coordinate formula (independent of
    Warp's mesh_query (u,v) convention, identical to the numpy reference);
    weights are clamped to >=0 and renormalised so a contact point slightly
    outside the chosen face still yields a physical, force-conserving split."""
    e0 = v1 - v0
    e1 = v2 - v0
    vp = cp - v0
    d00 = wp.dot(e0, e0)
    d01 = wp.dot(e0, e1)
    d11 = wp.dot(e1, e1)
    d20 = wp.dot(vp, e0)
    d21 = wp.dot(vp, e1)
    denom = d00 * d11 - d01 * d01
    if denom <= 0.0:                       # degenerate face (guarded at bind)
        return wp.vec3(1.0, 0.0, 0.0)
    w1 = (d11 * d20 - d01 * d21) / denom
    w2 = (d00 * d21 - d01 * d20) / denom
    w0 = 1.0 - w1 - w2
    w0 = wp.max(w0, 0.0)
    w1 = wp.max(w1, 0.0)
    w2 = wp.max(w2, 0.0)
    s = w0 + w1 + w2
    if s > 0.0:
        return wp.vec3(w0 / s, w1 / s, w2 / s)
    return wp.vec3(1.0, 0.0, 0.0)


@wp.kernel
def _fem_stage_force(
    ids: wp.array2d(dtype=wp.int32),          # sim contact-history partner ids
    mw_force: wp.array2d(dtype=wp.vec3),      # reaction ON mesh (= -force_on_i)
    mw_point: wp.array2d(dtype=wp.vec3),      # world contact point cp
    k_slots: int,
    bound_partner: int,                       # MESH_PARTNER - bound mesh index
    mesh_id: wp.uint64,                       # bound mesh BVH id
    mesh_points: wp.array(dtype=wp.vec3),     # mesh vertex coords
    mesh_indices: wp.array(dtype=wp.int32),   # flat triangle vertex indices (local)
    max_dist: float,
    stage_f: wp.array2d(dtype=wp.vec3),       # (n, n_surface_vert), own-row write
    miss: wp.array(dtype=wp.int32),           # diagnostic: dropped-contact count
):
    """Stage 1 (own-row, atomic-free): thread i distributes every bound-mesh
    contact reaction of particle i onto the 3 surface vertices of the hit
    triangle, by clamped barycentric weight. Columns are the bound mesh's
    LOCAL vertex indices. The row was cleared by stage_f.zero_() so untouched
    cells stay zero and only own-row cells are written. A query miss (e.g.
    degenerate face) increments the diagnostic `miss` counter (the only
    atomic; off the force path) instead of silently dropping the reaction."""
    i = wp.tid()
    for k in range(k_slots):
        if ids[i, k] == bound_partner:
            fr = mw_force[i, k]
            cp = mw_point[i, k]
            q = wp.mesh_query_point_no_sign(mesh_id, cp, max_dist)
            if q.result:
                f = q.face
                i0 = mesh_indices[3 * f + 0]
                i1 = mesh_indices[3 * f + 1]
                i2 = mesh_indices[3 * f + 2]
                w = _barycentric(cp, mesh_points[i0], mesh_points[i1],
                                 mesh_points[i2])
                stage_f[i, i0] = stage_f[i, i0] + w[0] * fr
                stage_f[i, i1] = stage_f[i, i1] + w[1] * fr
                stage_f[i, i2] = stage_f[i, i2] + w[2] * fr
            else:
                wp.atomic_add(miss, 0, 1)


@wp.kernel
def _fem_reduce_force(
    stage_f: wp.array2d(dtype=wp.vec3),       # (n, n_surface_vert)
    n: int,
    vertex_to_node: wp.array(dtype=wp.int32), # surface vertex -> FEM node
    f_ext: wp.array(dtype=wp.vec3),           # (n_fem_node,), pre-zeroed
):
    """Stage 2: thread `sv` owns surface-vertex column sv, sums the staged
    force over particles in fixed ascending i (bitwise-deterministic, no
    atomics), then scatters it to the FEM node vertex_to_node[sv]. f_ext must
    be zeroed before launch (only surface nodes are written here)."""
    sv = wp.tid()
    fs = wp.vec3(0.0, 0.0, 0.0)
    for i in range(n):
        fs = fs + stage_f[i, sv]
    f_ext[vertex_to_node[sv]] = fs


@wp.kernel
def _fem_to_skin(
    fem_x: wp.array(dtype=wp.vec3),           # FEM node positions (centroid frame, fp32)
    vertex_to_node: wp.array(dtype=wp.int32), # surface vertex -> FEM node
    origin: wp.vec3d,                         # FEM centroid-frame origin (absolute, fp64)
    points: wp.array(dtype=wp.vec3),          # bound mesh vertex positions (written)
):
    """F2 downstream: write each bound-mesh vertex to its FEM node's absolute
    position (centroid frame + origin). The centroid->absolute reconstruction
    adds the origin in fp64 and rounds to fp32 only on the final store — a fp32
    `centered + origin` double-rounding otherwise drifts the mesh at large
    coordinates (a 1e5 mesh drifts ~1e-2 even at zero deformation). Device-only
    (G-1); the coupler refits the BVH so the next DEM step sees the deformed
    surface. (The fp32 wp.Mesh.points itself still bounds small-deformation
    precision at large absolute coords — floating-origin mesh is backlog.)"""
    j = wp.tid()
    p = fem_x[vertex_to_node[j]]
    pos = wp.vec3d(wp.float64(p[0]), wp.float64(p[1]), wp.float64(p[2])) + origin
    points[j] = wp.vec3(wp.float32(pos[0]), wp.float32(pos[1]), wp.float32(pos[2]))


@wp.kernel
def _fem_vel_to_skin(
    fem_v: wp.array(dtype=wp.vec3),           # FEM node velocities
    vertex_to_node: wp.array(dtype=wp.int32), # surface vertex -> FEM node
    off: int,                                 # this mesh's slice start in the concat buffer
    vert_vel: wp.array(dtype=wp.vec3),        # sim per-vertex surface-velocity buffer (written)
):
    """F3 downstream: write each bound-mesh vertex's surface velocity (= its FEM
    node velocity) into sim's per-vertex velocity buffer slice [off:off+nv].
    **No origin add** — velocity is frame-invariant (the centroid frame is a
    constant translation, so dx/dt is identical to the absolute velocity). The
    sim.py F3 hook (deformable mesh) barycentric-interpolates this at the contact
    point, replacing the rigid v+omega x r. Device-only (G-1), mirrors
    _fem_to_skin (but simpler: no frame correction)."""
    j = wp.tid()
    vert_vel[off + j] = fem_v[vertex_to_node[j]]


class FemCoupler(Coupler):
    """One-way DEM->FEM coupling: DEM contact forces deform a FemSolid.

    Usage::

        fem = FemSolid(nodes, elements, E=..., nu=..., rho=...,
                       fixed_nodes=base, global_damping=...)
        cpl = FemCoupler(fem)
        cpl.bind(sim, mesh_index=0)            # before register
        sim.register_coupler(cpl)
        ... sim.step(dt) ...                   # FEM deforms each step

    The bound mesh must be a static DEM boundary (no prescribed motion):
    one-way coupling never moves it (``owned_meshes`` stays empty), so the
    DEM keeps contacting the undeformed mesh. ``fem`` is sub-cycled to stay
    within its explicit CFL/damping bound regardless of the DEM dt. A given
    FemSolid may be driven by only one FemCoupler (loud guard at register).
    """

    name = "particle_fem"
    owned_meshes = ()        # set per-instance in bind() (F2 owns its mesh)
    MAX_SUBCYCLES = 100000   # runaway guard: warn if the FEM CFL forces more

    def __init__(self, fem, bidirectional=False, dynamic=False):
        """bidirectional=False (F1): one-way, the bound mesh stays static.
        bidirectional=True (F2): the FEM deformation is written back to the
        bound mesh each step (owned-mesh mechanism + BVH refit), so the DEM
        contacts the deformed surface — no sim.py change.
        dynamic=True (F3): additionally feed the FEM surface VELOCITY per-vertex
        to the DEM contact kernel (sim.py F3 hook, 6eecdc1), so impact/rebound
        see the moving/deforming surface velocity (not a rigid-zero). Requires
        bidirectional=True."""
        self.fem = fem
        self.device = fem.device
        self.bidirectional = bool(bidirectional)
        self.dynamic = bool(dynamic)
        if self.dynamic and not self.bidirectional:
            raise ValueError("dynamic=True (F3 surface-velocity feedback) "
                             "requires bidirectional=True")
        self.owned_meshes = ()        # set in bind() if bidirectional
        self._voff = None             # this mesh's offset into sim vertex-vel buffer (F3)
        self._msh = None
        self._origin_vec = None
        self._mesh_index = None
        self._bound_partner = None
        self._mesh_id = None
        self._mesh_points = None
        self._mesh_indices = None
        self._v2n = None
        self._n_vert = None
        self._stage_f = None
        self._miss = None
        self._max_dist = None
        self._mesh_motion0 = None    # bound mesh prescribed motion at bind (guard)

    def bind(self, sim, mesh_index, vertex_to_node=None, tol=1e-6):
        """Bind sim.meshes[mesh_index] (DEM contact surface) to the FEM solid.

        vertex_to_node: (n_mesh_vert,) int mapping each DEM mesh vertex to a
        FEM node index. None => match by absolute coordinates (each mesh
        vertex must coincide, within `tol`, with exactly one FEM node)."""
        if wp.get_device(self.device) != sim.device:
            raise ValueError(
                f"FemCoupler fem is on device '{self.device}' but sim is on "
                f"'{sim.device}'; build FemSolid on the sim's device.")
        if not (0 <= mesh_index < sim.n_mesh):
            raise ValueError(f"mesh_index {mesh_index} out of range "
                             f"(sim has {sim.n_mesh} meshes)")
        vel, om, _ = sim._mesh_motion[mesh_index]
        if vel.any() or om.any():
            raise ValueError(
                "bound mesh has prescribed motion; one-way FemCoupler needs a "
                "static mesh (the FEM deforms, the DEM mesh does not move)")

        mesh_verts = sim.meshes[mesh_index].points.numpy().astype(np.float64)
        faces = sim.meshes[mesh_index].indices.numpy().reshape(-1, 3)
        n_vert = mesh_verts.shape[0]
        fem_pos = self.fem.positions()            # absolute FEM node coords

        # reject degenerate (zero/near-zero area) mesh faces: a query miss on
        # such a face would silently drop a staged contact reaction.
        extent = float(np.max(mesh_verts.max(0) - mesh_verts.min(0))) or 1.0
        area_tol = 1e-10 * extent * extent
        for fi, fc in enumerate(faces):
            a = np.linalg.norm(np.cross(mesh_verts[fc[1]] - mesh_verts[fc[0]],
                                        mesh_verts[fc[2]] - mesh_verts[fc[0]]))
            if 0.5 * a <= area_tol:
                raise ValueError(f"bound mesh face {fi} is degenerate "
                                 f"(area {0.5 * a:.3e}); fix the surface mesh")

        if vertex_to_node is None:
            v2n = np.empty(n_vert, dtype=np.int64)
            for j in range(n_vert):
                d = np.linalg.norm(fem_pos - mesh_verts[j], axis=1)
                hit = np.flatnonzero(d <= tol)
                if hit.size != 1:
                    raise ValueError(
                        f"mesh vertex {j} matches {hit.size} FEM nodes within "
                        f"tol={tol}; pass an explicit vertex_to_node map "
                        "(FEM surface nodes must coincide with mesh vertices)")
                v2n[j] = hit[0]
        else:
            v2n = np.ascontiguousarray(vertex_to_node, dtype=np.int64)
            if v2n.shape != (n_vert,):
                raise ValueError(f"vertex_to_node must be ({n_vert},)")
            if v2n.min() < 0 or v2n.max() >= self.fem.n_node:
                raise ValueError("vertex_to_node index out of FEM node range")

        # vertex_to_node must be injective: the per-surface-vertex reduce writes
        # f_ext[v2n[sv]] = sum, so two surface vertices sharing one FEM node
        # would overwrite. The default coordinate match is injective; require
        # explicit maps to be too (FEM surface nodes coincide 1:1 with mesh
        # vertices in F1). This also implies each face stays non-degenerate.
        if len(np.unique(v2n)) != n_vert:
            raise ValueError("vertex_to_node must be injective (each mesh "
                             "vertex maps to a distinct FEM node)")

        self._mesh_index = int(mesh_index)
        self._bound_partner = int(MESH_PARTNER - mesh_index)
        self._mesh_id = wp.uint64(sim.meshes[mesh_index].id)
        self._mesh_points = sim.meshes[mesh_index].points          # wp.array vec3
        self._mesh_indices = sim.meshes[mesh_index].indices       # wp.array int32
        self._n_vert = int(n_vert)
        self._v2n = wp.array(v2n.astype(np.int32), dtype=wp.int32,
                             device=sim.device)
        self._mesh_motion0 = (np.array(vel, copy=True), np.array(om, copy=True))
        # generous closest-point search radius: the contact point is already on
        # the surface, so any radius above mesh extent + fp slack suffices.
        self._max_dist = max(extent, 1.0) * 10.0
        # F2: own the mesh so _advance_meshes skips it and we write its points.
        # owned_meshes is reset unconditionally to the current mode (a stale
        # (mesh,) from an earlier bidirectional bind would otherwise leave the
        # mesh coupler-driven while update() no longer writes it — a half state).
        self._msh = sim.meshes[mesh_index]
        o = self.fem._origin               # fp64 origin: add in fp64 in-kernel
        self._origin_vec = wp.vec3d(float(o[0]), float(o[1]), float(o[2]))
        self.owned_meshes = (int(mesh_index),) if self.bidirectional else ()
        return self

    def register(self, sim):
        super().register(sim)
        if self._mesh_index is None:
            raise ValueError("call bind() before register_coupler()")
        # a FemSolid may be driven by only one FemCoupler — two couplers would
        # each advance fem.step() in the same DEM step (not a linear sum of
        # loads), and the diagnostic f_ext would show only the last source.
        owner = getattr(self.fem, "_fem_coupler_owner", None)
        if owner is not None and owner is not self:
            raise ValueError("this FemSolid is already driven by another "
                             "FemCoupler; one solid <-> one coupler in F1")
        self.fem._fem_coupler_owner = self
        self._stage_f = wp.zeros((sim.n, self._n_vert), dtype=wp.vec3,
                                 device=sim.device)
        self._fem_fext = wp.zeros(self.fem.n_node, dtype=wp.vec3,
                                  device=sim.device)
        self._miss = wp.zeros(1, dtype=wp.int32, device=sim.device)
        # F3: mark the (owned) mesh deformable so the contact kernel uses the
        # per-vertex surface velocity we write each step; cache its offset into
        # the concat velocity buffer (offset is stable for fixed mesh topology;
        # the buffer array itself is re-fetched each step — _sync rebuilds it).
        if self.dynamic:
            sim.mark_mesh_deformable(self._mesh_index)
            _, voff = sim.vertex_velocity_buffer()
            self._voff = int(voff.numpy()[self._mesh_index])

    def _subcycles(self, dt):
        """FEM subcycle count for the current dt (recomputed every step — the
        DEM API permits a variable dt, so a cached count would let a later
        larger dt push the FEM past its CFL bound)."""
        fem_dt = self.fem.stable_dt(safety=0.5)
        if not (fem_dt > 0.0) or not np.isfinite(fem_dt):
            return 1
        n_sub = int(np.ceil(dt / fem_dt))
        if n_sub < 1:
            return 1
        if n_sub > self.MAX_SUBCYCLES:
            import warnings
            warnings.warn(
                f"FemCoupler: dt/fem_stable_dt = {n_sub} exceeds "
                f"MAX_SUBCYCLES={self.MAX_SUBCYCLES}; capping (FEM step may be "
                "unstable). Use a smaller DEM dt or a stiffer/softer FEM.",
                RuntimeWarning)
            return self.MAX_SUBCYCLES
        return n_sub

    def update(self, sim, dt):
        if sim.mw_force is None:
            return                                # no staging arrays yet
        # one-way guard: the bound mesh must still be static (a late
        # set_mesh_motion would move it via _advance_meshes, breaking F1).
        vel, om, _ = sim._mesh_motion[self._mesh_index]
        if vel.any() or om.any():
            raise ValueError(
                f"bound mesh {self._mesh_index} acquired prescribed motion "
                "after bind; one-way FemCoupler requires it stay static")
        # distribute this step's contact reactions onto the FEM surface nodes
        self._stage_f.zero_()
        wp.launch(_fem_stage_force, dim=sim.n, device=sim.device, inputs=[
            sim.ids, sim.mw_force, sim.mw_point, sim.k_slots,
            self._bound_partner, self._mesh_id, self._mesh_points,
            self._mesh_indices, float(self._max_dist),
            self._stage_f, self._miss])
        self._fem_fext.zero_()
        wp.launch(_fem_reduce_force, dim=self._n_vert, device=sim.device,
                  inputs=[self._stage_f, sim.n, self._v2n, self._fem_fext])
        # subcycle the FEM within its explicit CFL/damping bound (the contact
        # load is constant across the DEM step, so f_ext is held).
        n_sub = self._subcycles(dt)
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            self.fem.step(sub_dt, f_ext=self._fem_fext)
        # F2 downstream: write the deformed FEM surface back to the (owned) mesh
        # and refit the BVH, so the next DEM step contacts the deformed surface.
        if self.bidirectional:
            wp.launch(_fem_to_skin, dim=self._n_vert, device=sim.device,
                      inputs=[self.fem.x, self._v2n, self._origin_vec,
                              self._msh.points])
            self._msh.refit()
            # F3 downstream: write the FEM surface velocity into sim's per-vertex
            # buffer (re-fetched each step; offset cached). Next DEM step's
            # contact reads it (deformable mesh) for the surface relative velocity.
            if self.dynamic:
                vv, _ = sim.vertex_velocity_buffer()
                wp.launch(_fem_vel_to_skin, dim=self._n_vert, device=sim.device,
                          inputs=[self.fem.v, self._v2n, self._voff, vv])

    def dropped_contacts(self):
        """Diagnostic: number of bound-mesh contacts whose closest-point query
        missed (and were not distributed). Should be 0 for a sane mesh."""
        return int(self._miss.numpy()[0]) if self._miss is not None else 0
