"""Coupler: mesh-boundary <-> external-solver bridge (step-cycle hook).

A Coupler closes the loop between DEM mesh boundaries and an external
solver (MBD bodies, FEM skins, servo walls, ...) or a pure observer.
It is the second extension point next to FieldPlugin, with one hook:

    grid.build -> prune_slots -> compute_forces -> bond_forces
                                       |               |
                  [mw staging写入] <---+          post_force(plugins)
                                                       |
    time += dt  <-  _advance_meshes  <-  COUPLER.update  <-  post_integrate
                    (skips driven meshes)    |
                                       collect reaction -> step body -> move mesh

Upstream data path (written by compute_forces when a coupler is attached):

    sim.mw_force[i, k]   reaction force ON the mesh from particle i's
                         contact in history slot k (world frame, fp32);
                         -force_on_particle by Newton's third law.
    sim.mw_point[i, k]   world contact point of that contact.

Both arrays are (n, k_slots), lazily allocated by ``register_coupler`` and
zero when no contact occupies the slot (prune_slots clears every active
slot each step before compute_forces re-stages fresh hits, so stale
reactions can never be gathered). Torques are formed at gather time as
(cp - pivot) x F with the live pivot — storing the point instead of a
pre-baked moment avoids catastrophic fp32 cancellation far from the
origin (docs/coupling_mesh_feedback.md §3).

Determinism contract: staging cells are owned by the writing thread
(own row i, own slot k); gathers must run in a fixed order (ascending i,
ascending k — see _mesh_reaction_reduce). NO atomics anywhere in the
wrench data path; this preserves the bitwise-determinism moat (T0-16)
and keeps the path reverse-mode-autodiff sane (E-1/E-9).

Couplers are runtime attachments like FieldPlugins: they are NOT
persisted by save()/load() — re-register after loading a checkpoint.

First consumers: MeshReactionProbe (below, zero physics — wall stress
for triaxial V&V), D-stream ParticleMbdCoupling (M0.3).
"""

import warp as wp

from ..particle.engine import MESH_PARTNER


class Coupler:
    """Base class for mesh-boundary couplers attached to a DEMSolver.

    Subclass and override:

    ``owned_meshes``
        Mesh indices whose MOTION this coupler drives. Owned meshes are
        excluded from ``_advance_meshes`` (the prescribed-motion path) —
        the coupler moves their points itself inside ``update`` (e.g.
        D-stream's skin update). Must not carry prescribed motion; the
        sim rejects the registration loudly if they do (double-write
        guard). Pure observers leave this empty.

    ``register(sim)``
        Called once by ``sim.register_coupler``. Allocate device arrays
        here (on ``sim.device``). Call ``super().register(sim)`` first:
        the base implementation enforces the same-device contract — a
        cross-device launch is silently wrong on CPU and a hard segfault
        on CUDA (GPU-regression lesson, commit 025f63f).

    ``update(sim, dt)``
        Called once per step, after particle integration and plugin
        post_integrate hooks, before ``_advance_meshes``. Typical cycle:
        gather reaction wrenches from sim.mw_force/mw_point -> advance
        the external solver -> write the owned meshes' new pose/points.
    """

    name: str = "unnamed"
    owned_meshes: tuple = ()
    device = None   # set by subclasses holding device arrays (guard below)

    def register(self, sim):
        if self.device is not None \
                and wp.get_device(self.device) != sim.device:
            raise ValueError(
                f"coupler '{self.name}' lives on device {self.device}, sim "
                f"on {sim.device}: build the coupler on the sim's device "
                f"(cross-device launches segfault on CUDA)")

    def update(self, sim, dt: float):
        pass

    def __repr__(self):
        return f"<Coupler:{self.name}>"


@wp.kernel
def _mesh_reaction_reduce(
    ids: wp.array2d(dtype=wp.int32),
    mw_force: wp.array2d(dtype=wp.vec3),
    mw_point: wp.array2d(dtype=wp.vec3),
    n: int,
    k_slots: int,
    mesh_index: wp.array(dtype=wp.int32),
    pivots: wp.array(dtype=wp.vec3),
    out_f: wp.array(dtype=wp.vec3),
    out_t: wp.array(dtype=wp.vec3),
):
    """Total reaction wrench on each probed mesh (one thread per mesh).

    Fixed ascending (i, k) traversal => bitwise-deterministic sums, no
    atomics. O(n * k_slots) serial work per probed mesh: fine for V&V
    scale (<= ~10k particles); production-scale bodies should use the
    two-stage staging+reduce pattern (docs/mbd_m0_3_design.md §3)."""
    j = wp.tid()
    mi = mesh_index[j]
    partner = MESH_PARTNER - mi
    piv = pivots[mi]
    fs = wp.vec3(0.0, 0.0, 0.0)
    ts = wp.vec3(0.0, 0.0, 0.0)
    for i in range(n):
        for k in range(k_slots):
            if ids[i, k] == partner:
                fr = mw_force[i, k]
                fs += fr
                ts += wp.cross(mw_point[i, k] - piv, fr)
    out_f[j] = fs
    out_t[j] = ts


class MeshReactionProbe(Coupler):
    """Zero-physics reference Coupler: per-mesh reaction force/torque.

    Gathers the total contact reaction exerted by particles on each
    probed mesh boundary, every step, into device arrays. Drives no mesh
    motion (``owned_meshes`` stays empty) — combine freely with meshes
    under prescribed motion (servo/displacement-controlled walls).

    Primary use: wall-stress measurement, e.g. a triaxial cell built
    from mesh plates where sigma = probe force / plate area (T1-9).

    Usage::

        probe = MeshReactionProbe()            # all meshes; or meshes=[0, 2]
        sim.register_coupler(probe)
        ... sim.step(dt) ...
        fx, fy, fz = probe.force(0)            # reaction on probed mesh 0

    ``force``/``torque`` are host-side diagnostics (one small .numpy()
    readback) — call them from analysis code, not inside hot loops; the
    per-step gather itself stays on-device (G-1 clean). Torques are
    taken about each mesh's current pivot (sim._mesh_pivots).
    """

    name = "mesh_reaction_probe"

    def __init__(self, meshes=None):
        self.meshes = meshes        # None => all meshes at register time

    def register(self, sim):
        super().register(sim)
        idx = (list(range(sim.n_mesh)) if self.meshes is None
               else [int(m) for m in self.meshes])
        if not idx:
            raise ValueError("MeshReactionProbe: sim has no mesh boundaries")
        for mi in idx:
            if not (0 <= mi < sim.n_mesh):
                raise ValueError(f"MeshReactionProbe: mesh index {mi} out of "
                                 f"range (sim has {sim.n_mesh})")
        self._idx = idx
        self._idx_wp = wp.array(idx, dtype=wp.int32, device=sim.device)
        self.out_f = wp.zeros(len(idx), dtype=wp.vec3, device=sim.device)
        self.out_t = wp.zeros(len(idx), dtype=wp.vec3, device=sim.device)

    def update(self, sim, dt: float):
        wp.launch(_mesh_reaction_reduce, dim=len(self._idx),
                  inputs=[sim.ids, sim.mw_force, sim.mw_point,
                          sim.n, sim.k_slots,
                          self._idx_wp, sim._mesh_pivots,
                          self.out_f, self.out_t],
                  device=sim.device)

    # -- host-side diagnostics (small readbacks; not for hot loops) --------
    def force(self, mesh_index):
        """Reaction force (world frame, N) on `mesh_index` last step."""
        return self.out_f.numpy()[self._idx.index(mesh_index)]

    def torque(self, mesh_index):
        """Reaction torque about the mesh pivot (N*m) last step."""
        return self.out_t.numpy()[self._idx.index(mesh_index)]
