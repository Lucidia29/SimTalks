"""FieldPlugin: per-particle field registration + step-cycle hooks.

A FieldPlugin extends DEMSolver with new per-particle state (scalars or
vectors) and injects physics at two hook points in the step cycle:

    grid.build  ->  prune_slots  ->  compute_forces  ->  bond_forces
                                                              |
                    post_integrate  <-  integrate  <-  POST_FORCE
                          |
                    mesh_advance  ->  time += dt

Subclass, override ``register_fields`` to declare arrays, then implement
``post_force`` and/or ``post_integrate`` to run your kernels.

First consumer: thermal contact conductivity (C stream).
"""

import warp as wp
import numpy as np


class FieldPlugin:
    """Base class for physics field plugins attached to a DEMSolver."""

    name: str = "unnamed"

    def register_fields(self, sim):
        """Called once when the plugin is attached to *sim*.

        Use ``sim.add_field(name, dtype, ...)`` to allocate per-particle
        arrays that persist across steps.
        """

    def post_force(self, sim, dt: float):
        """Called after contact + bond forces, before integration.

        Typical use: inject additional per-particle forces or source
        terms computed from the plugin's own fields (e.g. thermal flux
        -> temperature rate).

        Legal write modes (autodiff-safe under multi-plugin chains):

        - **own-index RMW** on ``sim.f[i] += fd_i`` / ``sim.tq[i] += tq_i``
          where thread ``i`` only touches its own particle. Warp tape
          handles this cleanly: ``d(loss)/d(f_old) += d(loss)/d(f_new)``.
        - Writes to your own plugin-owned fields (allocated via
          ``add_field``) — any pattern is fine since no other plugin
          contends.

        Forbidden under reverse-mode (E-1/E-2):

        - **Cross-index writes** to ``sim.f[j]`` from thread ``i`` —
          requires atomics or scatter-reduce; the adjoint accumulates
          across threads with undefined ordering.
        - **read-modify-write of state that downstream physics reads
          back** within the same step — use double-buffering (G-3).
        """

    def post_integrate(self, sim, dt: float):
        """Called after integration (positions/velocities updated).

        Typical use: update field values that depend on the new state
        (e.g. advect a scalar field, enforce boundary conditions).
        """

    def __repr__(self):
        return f"<FieldPlugin:{self.name}>"


def add_field(sim, name: str, dtype=float, dim=1, default=0.0):
    """Allocate a per-particle Warp array on *sim* and return it.

    Parameters
    ----------
    name : str
        Attribute name; set as ``sim.<name>``.
    dtype : warp dtype
        Element type (``float``, ``wp.vec3``, ``wp.int32``, ...).
    dim : int
        1 for a 1-D array of shape (n,), >1 for (n, dim) — only valid
        with scalar dtypes.
    default : float
        Fill value (converted to *dtype*).

    Returns
    -------
    wp.array
        The allocated array (also stored as ``sim.<name>``).
    """
    if hasattr(sim, name):
        raise ValueError(f"field '{name}' already exists on DEMSolver")
    if dim == 1:
        arr = wp.full(sim.n, default, dtype=dtype, device=sim.device)
    else:
        arr = wp.full((sim.n, dim), default, dtype=dtype, device=sim.device)
    setattr(sim, name, arr)
    if not hasattr(sim, '_field_names'):
        sim._field_names = []
    sim._field_names.append(name)
    return arr
