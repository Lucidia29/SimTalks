"""Particle <-> MBD coupling: an MBD body drives a DEM mesh boundary skin.

Downstream (M0.2):
    body pose -> skin vertices (+ BVH refit) and the boundary's surface
    velocity arrays (_mesh_vels/_mesh_omegas/_mesh_pivots), which the
    existing contact kernel already consumes as v + w x (cp - pivot).
    Owned meshes are excluded from _advance_meshes (the prescribed-motion
    path) by the driven-mask register_coupler sets — the coupling owns them.

Upstream (M0.3): per-mesh contact reaction wrench -> MbdSystem external
    force/torque. compute_forces stages sim.mw_force[i,k] (= reaction ON the
    mesh = -force_on_particle) and sim.mw_point[i,k] (world contact point);
    a two-stage atomic-free gather (mbd_stage_wrench -> mbd_reduce_wrench,
    docs/mbd_m0_3_design.md §3) sums them into mbd.f_ext/t_ext.

Hook timing (core/couplers.py): Coupler.update fires after particle
integration and the post_integrate plugin hooks, before _advance_meshes.
Each step the mesh ends at the body's pose_{n+1}, which the next step's
contact sees (the prior FieldPlugin/post_force placement ended the step at
the same pose — the migration is phase-neutral). All updates are
device-side kernels — no host round-trips in the loop (E-stream rule E-9).
"""
import numpy as np
import warp as wp

from ..core.couplers import Coupler
from ..mbd.system import _quat_to_mat_np


@wp.kernel
def _skin_update(
    r_local: wp.array(dtype=wp.vec3d),   # vertex coords, body frame
    x: wp.array(dtype=wp.vec3d),
    q: wp.array(dtype=wp.quatd),
    body: int,
    points: wp.array(dtype=wp.vec3),     # the wp.Mesh points (fp32)
):
    j = wp.tid()
    p = x[body] + wp.quat_rotate(q[body], r_local[j])
    points[j] = wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2]))


@wp.kernel
def _surface_motion_update(
    x: wp.array(dtype=wp.vec3d),
    v: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.vec3d),
    bind_body: wp.array(dtype=wp.int32),
    bind_mesh: wp.array(dtype=wp.int32),
    mesh_vels: wp.array(dtype=wp.vec3),
    mesh_omegas: wp.array(dtype=wp.vec3),
    mesh_pivots: wp.array(dtype=wp.vec3),
):
    """Per binding: expose body COM velocity/omega/position as the bound
    mesh's rigid surface motion (consumed by the contact kernel)."""
    k = wp.tid()
    b = bind_body[k]
    i = bind_mesh[k]
    mesh_vels[i] = wp.vec3(wp.float32(v[b][0]), wp.float32(v[b][1]),
                           wp.float32(v[b][2]))
    mesh_omegas[i] = wp.vec3(wp.float32(w[b][0]), wp.float32(w[b][1]),
                             wp.float32(w[b][2]))
    mesh_pivots[i] = wp.vec3(wp.float32(x[b][0]), wp.float32(x[b][1]),
                             wp.float32(x[b][2]))


class ParticleMbdCoupling(Coupler):
    """Binds MBD bodies to DEM mesh boundaries (skin = the body surface).

    Usage::

        mbd = MbdSystem(...); ... ; mbd.finalize()
        cpl = ParticleMbdCoupling(mbd)
        cpl.bind(sim, mesh_index=0, body=drum)   # before register
        sim.register_coupler(cpl)

    The bound mesh must be declared in the sim with zero velocity/omega
    (any prescribed motion would double-drive it; both bind() and
    register_coupler refuse)."""

    name = "particle_mbd"

    def __init__(self, mbd_system):
        if not mbd_system._finalized:
            raise ValueError("finalize() the MbdSystem before coupling")
        self.mbd = mbd_system
        self.device = mbd_system.device   # base Coupler.register device guard
        self.owned_meshes = ()            # filled by bind() (driven-mask source)
        self._bindings = []        # (mesh_index, body, r_local wp.array)
        self._bind_body = None     # int32 arrays built on first update
        self._bind_mesh = None

    def bind(self, sim, mesh_index, body):
        """Take ownership of sim.meshes[mesh_index]: its vertices follow
        `body`. Captures the CURRENT vertex positions in the body frame —
        bind in the assembly configuration."""
        if self.mbd.device != sim.device:
            # the coupling kernels read MBD body arrays and write sim mesh
            # arrays in one launch — those cannot span devices. A mismatch is
            # silent on CPU but a hard segfault on CUDA (the launch dereferences
            # a foreign device pointer). MbdSystem() grabs the global default
            # device, which is cuda on a GPU box even when the sim is on cpu.
            raise ValueError(
                f"MbdSystem is on device '{self.mbd.device}' but the sim is on "
                f"'{sim.device}'. Build the MbdSystem on the sim's device: "
                "MbdSystem(..., device=sim.device).")
        if not (0 <= mesh_index < sim.n_mesh):
            raise ValueError(f"mesh_index {mesh_index} out of range")
        if not (0 <= body < self.mbd.nb):
            raise ValueError(f"body {body} out of range")
        vel, om, _ = sim._mesh_motion[mesh_index]
        if vel.any() or om.any():
            raise ValueError(
                "mesh has prescribed motion; declare it static — the "
                "coupling owns the motion of a bound mesh")
        for mi, _, _ in self._bindings:
            if mi == mesh_index:
                raise ValueError(f"mesh {mesh_index} already bound")
        st = self.mbd.get_state()
        rot = _quat_to_mat_np(st["q"][body])
        pts = sim.meshes[mesh_index].points.numpy().astype(np.float64)
        r_local = (pts - st["x"][body]) @ rot     # == R^T (p - x), row form
        self._bindings.append((
            mesh_index, body,
            wp.array(r_local, dtype=wp.vec3d, device=sim.device)))
        # owned_meshes drives the sim's driven-mask (register_coupler reads it
        # to skip _advance_meshes and reject prescribed motion at the root)
        self.owned_meshes = tuple(mi for mi, _, _ in self._bindings)
        # push the surface motion arrays NOW: the first compute_forces of the
        # next step runs before any update() hook and must already see the
        # body's initial velocity field (codex_D02 finding #3)
        self._build_index_arrays(sim)
        wp.launch(_surface_motion_update, dim=len(self._bindings),
                  device=sim.device,
                  inputs=[self.mbd.b_x, self.mbd.b_v, self.mbd.b_w,
                          self._bind_body, self._bind_mesh,
                          sim._mesh_vels, sim._mesh_omegas,
                          sim._mesh_pivots])
        return self

    def _build_index_arrays(self, sim):
        self._bind_body = wp.array(
            np.array([b for _, b, _ in self._bindings], dtype=np.int32),
            dtype=wp.int32, device=sim.device)
        self._bind_mesh = wp.array(
            np.array([mi for mi, _, _ in self._bindings], dtype=np.int32),
            dtype=wp.int32, device=sim.device)

    def update(self, sim, dt):
        mbd = self.mbd
        # M0.3 upstream wrench feedback lands here (before mbd.step): a
        # two-stage gather of sim.mw_force/mw_point -> mbd.f_ext/t_ext.
        mbd.step(dt)
        if not self._bindings:
            return
        if self._bind_body is None:
            self._build_index_arrays(sim)
        for mesh_index, body, r_local in self._bindings:
            msh = sim.meshes[mesh_index]
            wp.launch(_skin_update, dim=len(r_local), device=sim.device,
                      inputs=[r_local, mbd.b_x, mbd.b_q, body, msh.points])
            msh.refit()
        wp.launch(_surface_motion_update, dim=len(self._bindings),
                  device=sim.device,
                  inputs=[mbd.b_x, mbd.b_v, mbd.b_w,
                          self._bind_body, self._bind_mesh,
                          sim._mesh_vels, sim._mesh_omegas,
                          sim._mesh_pivots])
