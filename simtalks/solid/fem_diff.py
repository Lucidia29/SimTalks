"""Differentiable FEM-only forward (D-line / D1), fp64, parameter-leaf material.

S1 deliverable (loop_dfem/CONTRACT.md): a differentiable-ready Tet4 linear-
elastic forward for material calibration. Mirrors the two_phase params-block
pattern: the material (E, nu) lives in a calibratable `wp.array` leaf
(`requires_grad` settable) that the internal-force kernel READS — never baked
into the kernel as Python floats — so theta flows into the autodiff graph.

  scene (nodes/elements/fixed/load/probe), theta=(E,nu)
     -> run_to_rest (damped central difference) -> x* (quasi-static)
     -> observable L (scalar deflection: probe displacement or max|u|)

The fixed-point adjoint (E's S2, loop_dfem/work/adjoint_fem.py) reuses the
exposed `step()` for the state-VJP and `params` for the theta-VJP:
    (I - J^T) lambda = -dL/dx  [K symmetric -> CG] ;  dL/dtheta = -lambda^T dstep/dtheta.
Codex's S4 finite-difference golden calls `fem_forward` directly (double-blind).

fp64 throughout (gradient accuracy + CG conditioning; the production F0-F2
solver in fem_explicit stays fp32). G-1 (device-only stepping; observable is a
small readback), G-3 (read-old-write-new double buffer), G-4 (sigma=C:eps
continuous). Does NOT touch simtalks/calibration.py or sim.py (A's).

Scope D1: FEM-only, no DEM, no contact. Material leaf = (E, nu); rho, geometry,
BCs, external nodal load fixed per scene.
"""
import numpy as np
import warp as wp

from .fem_explicit import _tet_grad_volume, _element_critical_dt


# --------------------------------------------------------------------------
# fp64 parameter-leaf kernels (theta = params = [E, nu] read in-kernel)
# --------------------------------------------------------------------------
@wp.func
def _lame(params: wp.array(dtype=wp.float64)):
    """(mu, lam) from the (E, nu) parameter leaf — read in-kernel so theta is
    a differentiable input, not a baked constant."""
    E = params[0]
    nu = params[1]
    mu = E / (wp.float64(2.0) * (wp.float64(1.0) + nu))
    lam = E * nu / ((wp.float64(1.0) + nu) * (wp.float64(1.0) - wp.float64(2.0) * nu))
    return mu, lam


@wp.func
def _eye3d():
    return wp.mat33d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
                     wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
                     wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))


@wp.kernel
def _diff_internal_force(
    x: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    vol: wp.array(dtype=wp.float64),
    params: wp.array(dtype=wp.float64),       # theta leaf = [E, nu]
    fe: wp.array2d(dtype=wp.vec3d),
):
    """Per-element nodal internal force fe[e,a] = V_e * (sigma . grad_N_a), fp64,
    material read from the params leaf. Local u0 subtraction (sum grad_N = 0) for
    fp robustness, as in fem_explicit."""
    e = wp.tid()
    mu, lam = _lame(params)
    n0 = conn[e, 0]
    u0 = x[n0] - X[n0]
    H = wp.mat33d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0),
                  wp.float64(0.0), wp.float64(0.0), wp.float64(0.0),
                  wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for b in range(4):
        nb = conn[e, b]
        ub = (x[nb] - X[nb]) - u0
        H += wp.outer(ub, grad_N[e, b])
    eps = wp.float64(0.5) * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _eye3d() + wp.float64(2.0) * mu * eps
    ve = vol[e]
    for a in range(4):
        fe[e, a] = ve * (sig * grad_N[e, a])


@wp.kernel
def _diff_internal_force_pe(
    x: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    vol: wp.array(dtype=wp.float64),
    E_elem: wp.array(dtype=wp.float64),       # per-element Young's modulus
    nu_arr: wp.array(dtype=wp.float64),       # shared Poisson ratio (len 1)
    fe: wp.array2d(dtype=wp.vec3d),
):
    """Per-element-modulus variant of _diff_internal_force (SIMP topopt, D-line).

    Identical strain/stress path to _diff_internal_force, but the Lame pair is
    formed from a PER-ELEMENT modulus E_elem[e] (shared nu). This is the minimal
    extension needed for density-modulated material E_e = E(rho_e); the original
    single-(E,nu) kernel is left untouched so the existing adjoint_fem keeps its
    fixed launch signature. E_elem is the differentiable leaf the SIMP closed-
    form sensitivity reads (autodiff not required — sensitivity is analytic)."""
    e = wp.tid()
    E = E_elem[e]
    nu = nu_arr[0]
    mu = E / (wp.float64(2.0) * (wp.float64(1.0) + nu))
    lam = E * nu / ((wp.float64(1.0) + nu) * (wp.float64(1.0) - wp.float64(2.0) * nu))
    n0 = conn[e, 0]
    u0 = x[n0] - X[n0]
    H = wp.mat33d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0),
                  wp.float64(0.0), wp.float64(0.0), wp.float64(0.0),
                  wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for b in range(4):
        nb = conn[e, b]
        ub = (x[nb] - X[nb]) - u0
        H += wp.outer(ub, grad_N[e, b])
    eps = wp.float64(0.5) * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _eye3d() + wp.float64(2.0) * mu * eps
    ve = vol[e]
    for a in range(4):
        fe[e, a] = ve * (sig * grad_N[e, a])


@wp.kernel
def _diff_gather(
    ne_ptr: wp.array(dtype=wp.int32),
    ne_elem: wp.array(dtype=wp.int32),
    ne_local: wp.array(dtype=wp.int32),
    fe: wp.array2d(dtype=wp.vec3d),
    f_int: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    f = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for k in range(ne_ptr[i], ne_ptr[i + 1]):
        f = f + fe[ne_elem[k], ne_local[k]]
    f_int[i] = f


@wp.kernel
def _diff_integrate(
    f_ext: wp.array(dtype=wp.vec3d),
    f_int: wp.array(dtype=wp.vec3d),
    m_inv: wp.array(dtype=wp.float64),
    free_mask: wp.array(dtype=wp.float64),
    damping: wp.float64,
    dt: wp.float64,
    v: wp.array(dtype=wp.vec3d),
    x: wp.array(dtype=wp.vec3d),
    v_new: wp.array(dtype=wp.vec3d),
    x_new: wp.array(dtype=wp.vec3d),
):
    """Damped central difference, double-buffered (read-old-write-new, G-3)."""
    i = wp.tid()
    fm = free_mask[i]
    a = m_inv[i] * (f_ext[i] - f_int[i] - damping * v[i])
    vn = v[i] + dt * a * fm
    v_new[i] = vn
    x_new[i] = x[i] + dt * vn


# --------------------------------------------------------------------------
# DiffFemForward
# --------------------------------------------------------------------------
class DiffFemForward:
    """fp64 differentiable Tet4 linear-elastic forward with an (E, nu) leaf.

    Parameters
    ----------
    nodes, elements, rho, fixed_nodes, device : as FemSolid (fp64 here).
    E, nu : initial material (stored in the calibratable `params` leaf).
    f_ext : (n_node, 3) external nodal load (fixed per scene).
    global_damping : mass-proportional damping for run_to_rest relaxation.
    """

    def __init__(self, nodes, elements, *, E, nu, rho, f_ext,
                 fixed_nodes=None, global_damping=None, device=None,
                 E_elem=None):
        X = np.ascontiguousarray(nodes, np.float64)
        conn = np.ascontiguousarray(elements, np.int64)
        n_node, n_elem = X.shape[0], conn.shape[0]
        self.n_node, self.n_elem, self.device = n_node, n_elem, device
        self.rho = float(rho)

        grad_N = np.empty((n_elem, 4, 3), np.float64)
        vol = np.empty(n_elem, np.float64)
        dt_crit = np.inf
        mu0 = E / (2 * (1 + nu)); lam0 = E * nu / ((1 + nu) * (1 - 2 * nu))
        for e in range(n_elem):
            g, vv = _tet_grad_volume(X[conn[e]])
            grad_N[e], vol[e] = g, vv
            dt_crit = min(dt_crit, _element_critical_dt(g, vv, lam0, mu0, self.rho))
        self._dt_crit = float(dt_crit)

        m_node = np.zeros(n_node, np.float64)
        for e in range(n_elem):
            m_node[conn[e]] += self.rho * vol[e] / 4.0
        m_inv = 1.0 / m_node

        counts = np.zeros(n_node, np.int64)
        for e in range(n_elem):
            for a in range(4):
                counts[conn[e, a]] += 1
        ne_ptr = np.zeros(n_node + 1, np.int32); ne_ptr[1:] = np.cumsum(counts)
        nnz = int(ne_ptr[-1])
        ne_elem = np.empty(nnz, np.int32); ne_local = np.empty(nnz, np.int32)
        cur = ne_ptr[:-1].copy()
        for e in range(n_elem):
            for a in range(4):
                p = cur[conn[e, a]]; ne_elem[p] = e; ne_local[p] = a; cur[conn[e, a]] += 1

        free = np.ones(n_node, np.float64)
        if fixed_nodes is not None:
            free[np.asarray(list(fixed_nodes), np.int64)] = 0.0
        # critical-ish damping at the fundamental for fast relaxation if unset
        cd = float(np.sqrt((lam0 + 2 * mu0) / self.rho))
        self.damping = (float(global_damping) if global_damping is not None
                        else 2.0 * float(m_node.min()) / self._dt_crit * 0.2)

        dev = device
        d3 = wp.vec3d
        self.X = wp.array(X, dtype=d3, device=dev)
        self.x = wp.array(X.copy(), dtype=d3, device=dev)
        self.v = wp.zeros(n_node, dtype=d3, device=dev)
        self.x_new = wp.zeros(n_node, dtype=d3, device=dev)
        self.v_new = wp.zeros(n_node, dtype=d3, device=dev)
        self.f_int = wp.zeros(n_node, dtype=d3, device=dev)
        self.fe = wp.zeros((n_elem, 4), dtype=d3, device=dev)
        self.f_ext = wp.array(np.ascontiguousarray(f_ext, np.float64), dtype=d3, device=dev)
        self.conn = wp.array(conn.astype(np.int32), dtype=wp.int32, device=dev)
        self.grad_N = wp.array(grad_N, dtype=d3, device=dev)
        self.vol = wp.array(vol, dtype=wp.float64, device=dev)
        self.m_inv = wp.array(m_inv, dtype=wp.float64, device=dev)
        self.free_mask = wp.array(free, dtype=wp.float64, device=dev)
        self.ne_ptr = wp.array(ne_ptr, dtype=wp.int32, device=dev)
        self.ne_elem = wp.array(ne_elem, dtype=wp.int32, device=dev)
        self.ne_local = wp.array(ne_local, dtype=wp.int32, device=dev)
        # the calibratable parameter leaf (theta = [E, nu])
        self.params = wp.array(np.array([E, nu], np.float64), dtype=wp.float64, device=dev)

        # --- optional per-element modulus path (SIMP topology optimisation) ---
        # When E_elem is provided, step() uses the per-element kernel with a
        # shared nu. self.nu_arr is a length-1 leaf so nu stays a device read.
        self.nu = float(nu)
        self.nu_arr = wp.array(np.array([nu], np.float64), dtype=wp.float64, device=dev)
        if E_elem is not None:
            Ee = np.ascontiguousarray(E_elem, np.float64)
            if Ee.shape != (n_elem,):
                raise ValueError(f"E_elem must be ({n_elem},), got {Ee.shape}")
            self.E_elem = wp.array(Ee, dtype=wp.float64, device=dev)
            self.use_per_element = True
        else:
            self.E_elem = None
            self.use_per_element = False

    def update_E_elem(self, E_elem):
        """Replace the per-element modulus array (length n_elem) and switch the
        forward onto the per-element kernel. Used by the SIMP outer loop to push
        E_e = E_min + rho_e**p (E0 - E_min) each design iteration."""
        Ee = np.ascontiguousarray(E_elem, np.float64)
        if Ee.shape != (self.n_elem,):
            raise ValueError(f"E_elem must be ({self.n_elem},), got {Ee.shape}")
        self.E_elem = wp.array(Ee, dtype=wp.float64, device=self.device)
        self.use_per_element = True

    def reset_state(self):
        """Zero the displacement/velocity state back to the rest reference so a
        fresh relaxation starts from x = X (needed when re-solving after a design
        update so the previous solution doesn't bias run_to_rest convergence)."""
        self.x = wp.array(self.X.numpy().copy(), dtype=wp.vec3d, device=self.device)
        self.v = wp.zeros(self.n_node, dtype=wp.vec3d, device=self.device)

    def set_params(self, E, nu):
        self.params = wp.array(np.array([E, nu], np.float64),
                               dtype=wp.float64, device=self.device)

    def stable_dt(self, safety=0.5):
        """safety * min(elastic CFL, damping limit 2*m_min/damping)."""
        crit = self._dt_crit
        if self.damping > 0.0:
            m_min = 1.0 / float(self.m_inv.numpy().max())   # min nodal mass
            crit = min(crit, 2.0 * m_min / self.damping)
        return safety * crit

    def step(self, dt):
        """One damped central-difference step (device-only; the adjoint reuses
        this for the state-VJP). Double-buffered read-old-write-new. Dispatches
        to the per-element-modulus kernel when use_per_element is set (SIMP)."""
        if self.use_per_element:
            wp.launch(_diff_internal_force_pe, dim=self.n_elem, device=self.device,
                      inputs=[self.x, self.X, self.conn, self.grad_N, self.vol,
                              self.E_elem, self.nu_arr, self.fe])
        else:
            wp.launch(_diff_internal_force, dim=self.n_elem, device=self.device,
                      inputs=[self.x, self.X, self.conn, self.grad_N, self.vol,
                              self.params, self.fe])
        wp.launch(_diff_gather, dim=self.n_node, device=self.device,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local, self.fe, self.f_int])
        wp.launch(_diff_integrate, dim=self.n_node, device=self.device,
                  inputs=[self.f_ext, self.f_int, self.m_inv, self.free_mask,
                          wp.float64(self.damping), wp.float64(dt),
                          self.v, self.x, self.v_new, self.x_new])
        self.x, self.x_new = self.x_new, self.x
        self.v, self.v_new = self.v_new, self.v

    def run_to_rest(self, dt=None, max_steps=200000, tol=1e-10, check_every=200):
        """Relax to quasi-static x* (max nodal speed * dt < tol * extent)."""
        dt = dt if dt is not None else self.stable_dt(0.5)
        Xnp = self.X.numpy()
        extent = float(np.max(Xnp.max(0) - Xnp.min(0))) or 1.0
        last = None
        for s in range(max_steps):
            self.step(dt)
            if (s + 1) % check_every == 0:
                vmax = float(np.max(np.linalg.norm(self.v.numpy(), axis=1)))
                if vmax * dt < tol * extent:
                    return {"steps": s + 1, "vmax": vmax, "converged": True}
                if last is not None and abs(vmax - last) < 1e-14:
                    return {"steps": s + 1, "vmax": vmax, "converged": True}
                last = vmax
        return {"steps": max_steps, "vmax": vmax, "converged": False}

    # -- observables (small readback; linear in x for dL/dx) ---------------
    def displacements(self):
        return self.x.numpy() - self.X.numpy()

    def observable_probe(self, node, axis=2):
        """Scalar deflection L = -u[node, axis] (downward-positive)."""
        return -float(self.displacements()[int(node), int(axis)])

    def observable_maxu(self):
        """Scalar L = max |u| (note: max is only piecewise-linear; probe is the
        clean linear readout for the adjoint's dL/dx)."""
        return float(np.max(np.linalg.norm(self.displacements(), axis=1)))


_HEX6_D1 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
            (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def d1_scene(a=0.04, H=0.08, nz=8, F=10.0, rho=1000.0, device=None):
    """Canonical D1 scene (shared by FEM-S forward, Codex FD golden, E adjoint,
    A gate): a Tet4 column, bottom fixed, downward load F distributed on the top
    nodes, probe = top-centre node z-displacement. Deterministic + tiny."""
    xs = np.linspace(-a / 2, a / 2, 3)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * 3 + j) * (nz + 1) + k
    nodes = np.zeros((9 * (nz + 1), 3))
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
                for t in _HEX6_D1:
                    elems.append([h[t[0]], h[t[1]], h[t[2]], h[t[3]]])
    bottom = [nid(i, j, 0) for i in range(3) for j in range(3)]
    top = [nid(i, j, nz) for i in range(3) for j in range(3)]
    f_ext = np.zeros((nodes.shape[0], 3))
    f_ext[top, 2] = -F / len(top)
    return {"nodes": nodes, "elements": np.array(elems, int), "rho": rho,
            "f_ext": f_ext, "fixed_nodes": np.array(bottom),
            "probe_node": nid(1, 1, nz), "probe_axis": 2, "device": device}


def fem_forward(scene, theta, observable="probe"):
    """Convenience forward for Codex's FD golden: build from a scene dict +
    theta=(E, nu), relax to rest, return scalar L.

    scene keys: nodes, elements, rho, f_ext, fixed_nodes, [probe_node, probe_axis],
                [global_damping], [device].
    """
    E, nu = float(theta[0]), float(theta[1])
    fem = DiffFemForward(
        scene["nodes"], scene["elements"], E=E, nu=nu, rho=scene["rho"],
        f_ext=scene["f_ext"], fixed_nodes=scene.get("fixed_nodes"),
        global_damping=scene.get("global_damping"), device=scene.get("device"))
    info = fem.run_to_rest(tol=scene.get("tol", 1e-10))
    if observable == "maxu":
        L = fem.observable_maxu()
    else:
        L = fem.observable_probe(scene["probe_node"], scene.get("probe_axis", 2))
    return {"L": L, "x": fem.displacements(), "info": info, "fem": fem}
