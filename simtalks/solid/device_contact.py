"""Device-resident nodal penalty contact; zero friction/damping only.

S1 operator, not yet connected to the production explicit time loop.
evaluate() enqueues work and reuses owned output buffers. snapshot() is an
explicit host observation boundary, including finite-position validation.
"""
import numpy as np
import warp as wp


@wp.kernel
def _clear_and_validate(x: wp.array(dtype=wp.vec3d),
                        force: wp.array(dtype=wp.vec3d),
                        invalid: wp.array(dtype=wp.int32)):
    i = wp.tid()
    force[i] = wp.vec3d(wp.float64(0.0))
    bad = int(0)
    for j in range(3):
        if not wp.isfinite(x[i][j]):
            bad = 1
    invalid[i] = bad


@wp.kernel
def _plane_contact(x: wp.array(dtype=wp.vec3d),
                   selected: wp.array(dtype=wp.int32),
                   stiffness: wp.array(dtype=wp.float64),
                   point: wp.vec3d, normal: wp.vec3d,
                   invalid: wp.array(dtype=wp.int32),
                   force: wp.array(dtype=wp.vec3d),
                   penetration: wp.array(dtype=wp.float64),
                   energy: wp.array(dtype=wp.float64),
                   active: wp.array(dtype=wp.int32)):
    s = wp.tid()
    i = selected[s]
    delta = wp.float64(0.0)
    hit = int(0)
    if invalid[i] == 0:
        gap = wp.dot(x[i] - point, normal)
        if gap < wp.float64(0.0):
            delta = -gap
            hit = 1
    penetration[s] = delta
    active[s] = hit
    energy[s] = wp.float64(0.5) * stiffness[s] * delta * delta
    force[i] = stiffness[s] * delta * normal


class DeviceRigidPlaneContact:
    """Fixed configuration; outputs live on device and are overwritten per call.

    Positions must be finite vec3d[N] on the configured device. Dynamic invalid
    positions set an on-device flag; snapshot raises, without forcing evaluate
    to synchronize. Consumers must check invalid before accepting results.
    When all nodes are selected, an N-entry stiffness is global-node ordered,
    matching rigid_plane_contact_response's precedence.
    """

    def __init__(self, n_node, *, point=(0., 0., 0.), normal=(0., 0., 1.),
                 stiffness=1.e6, node_indices=None, device="cuda:0",
                 damping=0., friction=0.):
        if not isinstance(n_node, (int, np.integer)) or n_node <= 0:
            raise ValueError("n_node must be a positive integer")
        if damping != 0. or friction != 0.:
            raise ValueError("only zero contact damping and friction are supported")
        p = np.asarray(point, dtype=np.float64)
        n = np.asarray(normal, dtype=np.float64)
        if p.shape != (3,) or n.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(n).all():
            raise ValueError("point and normal must be finite 3-vectors")
        length = np.linalg.norm(n)
        if not np.isfinite(length) or length <= 0.:
            raise ValueError("normal must have finite positive length")
        n = n / length
        idx = np.arange(n_node) if node_indices is None else np.asarray(node_indices)
        if idx.ndim != 1 or not idx.size or idx.dtype.kind not in "iu":
            raise ValueError("node_indices must be a nonempty integer vector")
        if np.any(idx < 0) or np.any(idx >= n_node) or len(np.unique(idx)) != len(idx):
            raise ValueError("node_indices must be unique and in range")
        idx = np.array(idx, dtype=np.int32, copy=True)
        k = np.asarray(stiffness, dtype=np.float64)
        if k.ndim == 0:
            k = np.full(len(idx), float(k))
        elif k.shape == (n_node,):
            k = k[idx]
        elif k.shape != (len(idx),):
            raise ValueError("stiffness must be scalar, (n_node,), or (n_selected,)")
        if not np.isfinite(k).all() or np.any(k <= 0.):
            raise ValueError("selected stiffness must be positive and finite")
        self.n_node = n_node
        self.device = wp.get_device(device)
        self._selected_host = idx.copy()
        self.selected = wp.array(idx, dtype=wp.int32, device=self.device)
        self.stiffness = wp.array(k, dtype=wp.float64, device=self.device)
        self.point, self.normal = wp.vec3d(*p), wp.vec3d(*n)
        self.forces = wp.empty(n_node, dtype=wp.vec3d, device=self.device)
        self.invalid = wp.empty(n_node, dtype=wp.int32, device=self.device)
        self.penetration = wp.empty(len(idx), dtype=wp.float64, device=self.device)
        self.energy = wp.empty(len(idx), dtype=wp.float64, device=self.device)
        self.active = wp.empty(len(idx), dtype=wp.int32, device=self.device)
        self._evaluated = False

    def evaluate(self, positions):
        if not isinstance(positions, wp.array) or positions.dtype != wp.vec3d:
            raise TypeError("positions must be a Warp vec3d array")
        if positions.shape != (self.n_node,) or positions.device != self.device:
            raise ValueError("positions shape/device mismatch")
        if not positions.is_contiguous:
            raise ValueError("positions must be contiguous")
        wp.launch(_clear_and_validate, self.n_node,
                  inputs=[positions, self.forces, self.invalid], device=self.device)
        wp.launch(_plane_contact, len(self._selected_host),
                  inputs=[positions, self.selected, self.stiffness,
                          self.point, self.normal, self.invalid, self.forces,
                          self.penetration, self.energy, self.active], device=self.device)
        self._evaluated = True
        return self.forces

    def snapshot(self):
        """Explicit synchronous host output; never call inside a resident loop."""
        if not self._evaluated:
            raise RuntimeError("evaluate must precede snapshot")
        if np.any(self.invalid.numpy()):
            raise ValueError("non-finite dynamic positions")
        force = self.forces.numpy()
        active = self.active.numpy().astype(bool)
        return dict(forces=force, total_force=force.sum(axis=0),
                    max_penetration=float(self.penetration.numpy().max()),
                    active_nodes=int(active.sum()),
                    active_node_indices=self._selected_host[active].copy(),
                    spring_energy=float(self.energy.numpy().sum()))
