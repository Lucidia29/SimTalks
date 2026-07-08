"""Explicit-dynamics FEM: Tet4 linear elasticity, lumped mass, central diff.

Standalone solver (does NOT depend on DEMSolver) for stream D milestone F0.
Independent clean-room implementation from public textbook theory:

  - Tet4 (4-node linear tetrahedron): linear shape functions => constant
    strain-displacement operator B (the gradients grad_N_a are constant
    over the element), precomputed once. Hughes, *The Finite Element
    Method* (1987); Zienkiewicz & Taylor; Cook et al., *Concepts and
    Applications of Finite Element Analysis*.
    # provenance: see register #33 (pending coord. with mainline A)
  - Isotropic linear elasticity (Hooke), tensor form (NOT Voigt):
        sigma = lam*tr(eps)*I + 2*mu*eps,
        mu = E/(2(1+nu)),  lam = E*nu/((1+nu)(1-2nu)).
    # provenance: see register #34
  - Lumped (diagonal) mass, equal split rho*V_e/4 to the 4 element nodes.
    Hughes (1987) ch.7; Belytschko et al., *Nonlinear Finite Elements*
    ch.6.  # provenance: see register #35
  - Central-difference (leapfrog) explicit integration with CFL bound.
    Belytschko ch.6; Hughes ch.9; Courant-Friedrichs-Lewy.
    # provenance: see register #36

Internal force, tensor form (avoids the Voigt engineering-shear factor-2
pitfall and keeps the path continuous for reverse-mode autodiff):

    eps  = sym( sum_b u_b (x) grad_N_b ),   u_b = x_b - X_b
    sigma = lam*tr(eps)*I + 2*mu*eps
    f_a  = V_e * (sigma . grad_N_a)          # nodal force vec3, a=0..3

Semi-discrete equation  M ddx + f_int(x) = f_ext  with diagonal M, then

    a^n       = m_inv * (f_ext - f_int(x^n) - c*v^{n-1/2})
    v^{n+1/2} = v^{n-1/2} + dt*a^n
    x^{n+1}   = x^n + dt*v^{n+1/2}

Assembly is atomic-free and bitwise-deterministic, mirroring the repo's
per-X gather convention (ThermalField #24, MeshReactionProbe): a per-
element kernel writes the 4 element nodal forces, then a per-node kernel
gathers them through a CSR node->element incidence table in a fixed
ascending order.  No atomics anywhere => determinism moat preserved and
the path stays reverse-mode-autodiff sane (G-1/G-3/G-4/G-6).

G-contract:
  G-1  grad_N / V_e / m_inv / incidence are one-shot host precompute;
       step() is pure device launches; energies/displacements are small
       diagnostic readbacks meant for analysis code, not the hot loop.
  G-3  read-old-write-new: the force kernels read x^n; the integrator
       reads (x^n, v^{n-1/2}, f_int) and writes fresh x/v buffers that are
       then swapped (double-buffered x and v).
  G-4  sigma = C:eps is C-infinity continuous (no yield surface; plastic
       extensions, when added, must be flagged).
  G-6  m_inv = 1/m is precomputed; the hot loop only multiplies.

Scope v1 (documented limits):
  - linear elastic small strain only; no plasticity / large deformation /
    corotational (those break G-4 and are future work).
  - Tet4 only (no Tet10 / hex / reduced integration). Tet4 is known to be
    overly stiff in bending (shear locking); bending V&V must use mesh
    convergence, not a single coarse mesh vs Euler-Bernoulli (see F0 spec
    section 5.2 — the F0 dynamic anchor is the locking-free axial wave).
  - explicit only; no implicit/static linear solve. Quasi-static problems
    are reached by damped relaxation (global_damping).
  - isotropic linear material can be homogeneous scalars or per-element
    E/nu/rho arrays. Nonlinearity and failure are future work.
  - boundary conditions v1: fixed (Dirichlet-zero) nodes and prescribed-
    velocity (driven) nodes, plus external nodal forces.
"""

import numpy as np
import warp as wp


# --------------------------------------------------------------------------
# Warp kernels (fp32, matching the DEM/thermal core; the numpy golden
# standard runs fp64 — see scripts/fem_ref.py).
# --------------------------------------------------------------------------

@wp.func
def _identity33():
    return wp.mat33(1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0)


@wp.kernel
def _element_internal_force(
    x: wp.array(dtype=wp.vec3),
    X: wp.array(dtype=wp.vec3),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    fe: wp.array2d(dtype=wp.vec3),
):
    """K1: per-element nodal internal force fe[e, a] = V_e * (sigma . grad_N_a).

    Constant-strain Tet4: eps and sigma are uniform over the element, so
    the four nodal forces follow from one stress evaluation."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    # Subtract the local rigid displacement u0 of node 0 before forming the
    # displacement gradient. Mathematically a no-op (sum_b grad_N_b = 0), but
    # numerically it removes the large common rigid part so the fp32 outer-
    # product accumulation isn't a catastrophic cancellation of ~|x| terms
    # against ~0 (kills the large-rigid-translation pseudo-strain).
    n0 = conn[e, 0]
    u0 = x[n0] - X[n0]
    H = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for b in range(4):
        nb = conn[e, b]
        ub = (x[nb] - X[nb]) - u0
        H += wp.outer(ub, grad_N[e, b])
    eps = 0.5 * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _identity33() + 2.0 * mu * eps
    ve = vol[e]
    for a in range(4):
        fe[e, a] = ve * (sig * grad_N[e, a])


@wp.kernel
def _gather_node_force(
    ne_ptr: wp.array(dtype=wp.int32),
    ne_elem: wp.array(dtype=wp.int32),
    ne_local: wp.array(dtype=wp.int32),
    fe: wp.array2d(dtype=wp.vec3),
    f_int: wp.array(dtype=wp.vec3),
):
    """K2: per-node atomic-free gather of element nodal forces.

    Node i sums the contributions fe[e, a] of every (element e, local node
    a) incident on it, in a fixed ascending order fixed by the CSR table
    (ne_ptr/ne_elem/ne_local). No atomics => bitwise-deterministic."""
    i = wp.tid()
    f = wp.vec3(0.0, 0.0, 0.0)
    start = ne_ptr[i]
    end = ne_ptr[i + 1]
    for k in range(start, end):
        f = f + fe[ne_elem[k], ne_local[k]]
    f_int[i] = f


@wp.kernel
def _integrate(
    f_ext: wp.array(dtype=wp.vec3),
    f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=float),
    free_mask: wp.array(dtype=float),
    damping: float,
    dt: float,
    v: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3),
    x_new: wp.array(dtype=wp.vec3),
):
    """K3: central-difference (leapfrog) node update, double-buffered.

    free_mask = 1 for free nodes, 0 for fixed/driven nodes. A masked node
    keeps its velocity (so fixed nodes with v=0 stay put, and driven nodes
    advect at their prescribed constant v), while its position always
    integrates x += dt*v."""
    i = wp.tid()
    fm = free_mask[i]
    a = m_inv[i] * (f_ext[i] - f_int[i] - damping * v[i])
    vn = v[i] + dt * a * fm
    v_new[i] = vn
    x_new[i] = x[i] + dt * vn


@wp.kernel
def _elem_strain_energy(
    x: wp.array(dtype=wp.vec3),
    X: wp.array(dtype=wp.vec3),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    pe: wp.array(dtype=float),
):
    """Diagnostic: per-element strain energy 1/2 * (sigma:eps) * V_e."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    n0 = conn[e, 0]
    u0 = x[n0] - X[n0]
    H = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for b in range(4):
        nb = conn[e, b]
        ub = (x[nb] - X[nb]) - u0
        H += wp.outer(ub, grad_N[e, b])
    eps = 0.5 * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _identity33() + 2.0 * mu * eps
    pe[e] = 0.5 * wp.ddot(sig, eps) * vol[e]


@wp.kernel
def _node_kinetic_energy(
    v: wp.array(dtype=wp.vec3),
    m_node: wp.array(dtype=float),
    ke: wp.array(dtype=float),
):
    """Diagnostic: per-node kinetic energy 1/2 * m * |v|^2."""
    i = wp.tid()
    ke[i] = 0.5 * m_node[i] * wp.dot(v[i], v[i])


@wp.kernel
def _element_stress(
    x: wp.array(dtype=wp.vec3),
    X: wp.array(dtype=wp.vec3),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    out_sig: wp.array(dtype=wp.mat33),
):
    """Diagnostic: per-element Cauchy stress tensor (patch test, section 5.1)."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    n0 = conn[e, 0]
    u0 = x[n0] - X[n0]
    H = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for b in range(4):
        nb = conn[e, b]
        ub = (x[nb] - X[nb]) - u0
        H += wp.outer(ub, grad_N[e, b])
    eps = 0.5 * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    out_sig[e] = lam * tr * _identity33() + 2.0 * mu * eps


# --------------------------------------------------------------------------
# Host-side Tet4 geometry helpers (one-shot precompute, fp64).
# --------------------------------------------------------------------------

def _tet_grad_volume(Xe):
    """Constant shape-function gradients and (positive) volume of a Tet4.

    Xe: (4,3) reference node coords. Returns (grad_N (4,3), V>0).

    Barycentric map x = X0 + Je @ xi with Je = [X1-X0, X2-X0, X3-X0]
    (columns); xi = Je^{-1}(x-X0) so grad(xi_k) = row k of Je^{-1}. The
    linear shape functions are N0 = 1-xi1-xi2-xi3, N_k = xi_k, hence
    grad_N_k = row k of Je^{-1} and grad_N_0 = -(sum). The gradient is the
    true physical gradient and is correct regardless of element orientation;
    the integration measure uses the positive volume |det(Je)|/6."""
    Je = np.column_stack([Xe[1] - Xe[0], Xe[2] - Xe[0], Xe[3] - Xe[0]])
    detJ = np.linalg.det(Je)
    vol = abs(detJ) / 6.0
    # Reject degenerate tets here (duplicate/coplanar nodes give a singular
    # Je) so the caller sees one consistent ValueError instead of a leaked
    # numpy LinAlgError.
    scale = float(np.max(np.abs(Je))) or 1.0
    if not np.isfinite(detJ) or abs(detJ) <= 1e-12 * scale ** 3:
        raise ValueError("degenerate Tet4 (duplicate / coplanar nodes)")
    Jinv = np.linalg.inv(Je)
    g = Jinv                       # rows: grad(xi1), grad(xi2), grad(xi3)
    grad = np.empty((4, 3), dtype=np.float64)
    grad[1] = g[0]
    grad[2] = g[1]
    grad[3] = g[2]
    grad[0] = -(g[0] + g[1] + g[2])
    return grad, vol


def _element_critical_dt(grad, vol, lam, mu, rho):
    """Exact central-difference stability bound for one Tet4 element.

    dt_crit,e = 2 / omega_max,e with omega_max,e^2 = lambda_max(M_e^{-1} K_e).
    With lumped mass M_e = (rho*V_e/4) I_12 this is lambda_max(K_e)/(rho*V_e/4).
    The global bound is min_e dt_crit,e (Fried's theorem: the assembled
    omega_max never exceeds the largest element omega_max). This is the real
    CFL limit — the cheap min-altitude/c_d heuristic over-estimates it by
    ~20% on a regular tet, which is why a naive 0.9 safety blows up."""
    Ke = np.zeros((12, 12), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(4):
        ga = grad[a]
        for b in range(4):
            gb = grad[b]
            block = vol * (lam * np.outer(ga, gb)
                           + mu * np.outer(gb, ga)
                           + mu * float(np.dot(ga, gb)) * eye)
            Ke[3 * a:3 * a + 3, 3 * b:3 * b + 3] = block
    lam_max = float(np.linalg.eigvalsh(Ke)[-1])   # K_e symmetric PSD
    m = rho * vol / 4.0
    omega2 = lam_max / m
    if omega2 <= 0.0:
        return np.inf
    return 2.0 / np.sqrt(omega2)


def _element_material_field(value, n_elem, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(n_elem, float(arr), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float64)
        if arr.size == 1:
            arr = np.full(n_elem, float(arr[0]), dtype=np.float64)
        elif arr.size != n_elem:
            raise ValueError(f"{name} must be a scalar or ({n_elem},) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


# --------------------------------------------------------------------------
# FemSolid
# --------------------------------------------------------------------------

class FemSolid:
    """Explicit-dynamics linear-elastic Tet4 solver (standalone, fp32 device).

    Parameters
    ----------
    nodes : (n_node, 3) array_like
        Reference (rest) node coordinates.
    elements : (n_elem, 4) array_like of int
        Tet4 connectivity (node indices). Orientation-agnostic (volume uses
        |det|), but each tet must be non-degenerate.
    E, nu, rho : float or (n_elem,) array_like
        Young's modulus, Poisson ratio, and density. Scalars create a
        homogeneous isotropic body; arrays create element-wise isotropic
        material fields.
    device : str or None
        Warp device ('cpu', 'cuda:0', ...). None => Warp default.
    fixed_nodes : sequence of int, optional
        Dirichlet-zero nodes (velocity held at 0, position frozen).
    global_damping : float
        Mass-proportional viscous damping coefficient c (default 0). Used
        only to relax quasi-static problems; dynamic V&V runs c=0.

    Notes
    -----
    Excite with ``set_velocity`` (prescribed-velocity boundary) and/or by
    passing per-node external forces to ``step(dt, f_ext=...)``. State is
    double-buffered; call diagnostics (energies, displacements) outside the
    hot loop — each is a small host readback.
    """

    def __init__(self, nodes, elements, *, E, nu, rho,
                 device=None, fixed_nodes=None, global_damping=0.0):
        X = np.ascontiguousarray(nodes, dtype=np.float64)
        conn = np.ascontiguousarray(elements, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != 3:
            raise ValueError("nodes must be (n_node, 3)")
        if conn.ndim != 2 or conn.shape[1] != 4:
            raise ValueError("elements must be (n_elem, 4) Tet4 connectivity")
        n_node = X.shape[0]
        n_elem = conn.shape[0]
        if conn.min() < 0 or conn.max() >= n_node:
            raise ValueError("element node index out of range")

        # --- material validation (fail fast — E<0 would otherwise only
        #     surface as a nan stable_dt; nu=0.5 / rho=0 divide by zero) -----
        E_elem = _element_material_field(E, n_elem, "E")
        nu_elem = _element_material_field(nu, n_elem, "nu")
        rho_elem = _element_material_field(rho, n_elem, "rho")
        if np.any(E_elem <= 0.0):
            raise ValueError("E must be positive")
        if np.any(rho_elem <= 0.0):
            raise ValueError("rho must be positive")
        if np.any((nu_elem <= -1.0) | (nu_elem >= 0.5)):
            raise ValueError("nu must satisfy -1 < nu < 0.5")
        if float(global_damping) < 0.0:
            raise ValueError("global_damping must be >= 0")
        mu_elem = E_elem / (2.0 * (1.0 + nu_elem))
        lam_elem = E_elem * nu_elem / ((1.0 + nu_elem) * (1.0 - 2.0 * nu_elem))

        self.n_node = n_node
        self.n_elem = n_elem
        self.device = device
        self.damping = float(global_damping)
        self.material_mode = (
            "homogeneous"
            if (
                np.allclose(E_elem, E_elem[0])
                and np.allclose(nu_elem, nu_elem[0])
                and np.allclose(rho_elem, rho_elem[0])
            )
            else "elementwise_isotropic"
        )

        # --- one-shot Tet4 geometry + exact element CFL bound -------------
        grad_N = np.empty((n_elem, 4, 3), dtype=np.float64)
        vol = np.empty(n_elem, dtype=np.float64)
        dt_crit = np.inf
        for e in range(n_elem):
            Xe = X[conn[e]]
            g, v = _tet_grad_volume(Xe)   # raises ValueError on degeneracy
            grad_N[e] = g
            vol[e] = v
            dt_crit = min(dt_crit,
                          _element_critical_dt(g, v, lam_elem[e], mu_elem[e],
                                               rho_elem[e]))
        self._dt_crit = float(dt_crit)

        total_vol = float(np.sum(vol))
        weights = vol / total_vol
        self.E = float(np.sum(weights * E_elem))
        self.nu = float(np.sum(weights * nu_elem))
        self.rho = float(np.sum(weights * rho_elem))
        self.mu = float(np.sum(weights * mu_elem))
        self.lam = float(np.sum(weights * lam_elem))
        self.cd = float(np.max(np.sqrt((lam_elem + 2.0 * mu_elem) / rho_elem)))
        self.E_elem_host = E_elem.copy()
        self.nu_elem_host = nu_elem.copy()
        self.rho_elem_host = rho_elem.copy()
        self.lam_elem_host = lam_elem.copy()
        self.mu_elem_host = mu_elem.copy()

        # --- lumped mass (rho_e*V_e/4 to each of 4 nodes) -----------------
        m_node = np.zeros(n_node, dtype=np.float64)
        for e in range(n_elem):
            m_node[conn[e]] += rho_elem[e] * vol[e] / 4.0
        if np.any(m_node <= 0.0):
            raise ValueError("node with zero lumped mass (orphan node?)")
        m_inv = 1.0 / m_node
        self._m_node_min = float(m_node.min())

        # --- node -> element CSR incidence (ascending node, ascending e) --
        counts = np.zeros(n_node, dtype=np.int64)
        for e in range(n_elem):
            for a in range(4):
                counts[conn[e, a]] += 1
        ne_ptr = np.zeros(n_node + 1, dtype=np.int32)
        ne_ptr[1:] = np.cumsum(counts)
        nnz = int(ne_ptr[-1])
        ne_elem = np.empty(nnz, dtype=np.int32)
        ne_local = np.empty(nnz, dtype=np.int32)
        cursor = ne_ptr[:-1].copy()
        for e in range(n_elem):
            for a in range(4):
                i = conn[e, a]
                pos = cursor[i]
                ne_elem[pos] = e
                ne_local[pos] = a
                cursor[i] += 1

        # --- boundary masks: fixed (immutable, top priority) + driven -----
        # free_mask drives the integrator (1 => force-driven, 0 => held).
        # fixed_host tracks Dirichlet-zero nodes separately so a later
        # set_driven_velocity / set_velocity can never silently move or
        # un-fix them (BC precedence: fixed > driven > free).
        fixed_host = np.zeros(n_node, dtype=bool)
        if fixed_nodes is not None:
            fixed = np.asarray(list(fixed_nodes), dtype=np.int64)
            if fixed.size and (fixed.min() < 0 or fixed.max() >= n_node):
                raise ValueError("fixed_nodes index out of range")
            fixed_host[fixed] = True
        self._fixed_host = fixed_host
        free_mask = np.where(fixed_host, 0.0, 1.0)

        # --- recenter the reference about its centroid --------------------
        # Positions and displacements are stored fp32; the kernels form the
        # displacement u = x - X by subtraction. Far from the origin that
        # subtraction loses fp32 digits catastrophically (a mesh at 1e3 with
        # 1e-2 strains carries ~1% error). The element gradients, volumes,
        # masses and incidence are all translation-invariant (built from edge
        # vectors), so we shift the *stored* coordinates to a centroid frame
        # and restore the absolute origin only on position readback. This
        # bounds the cancellation by the mesh extent (not its absolute
        # location) — same relative-coordinate trick as the mesh-reaction
        # wrench point (docs/coupling_mesh_feedback.md). The residual extent/
        # strain ratio is intrinsic to fp32 position storage (documented).
        self._origin = X.mean(axis=0)
        Xc = X - self._origin

        # --- upload to device (fp32 state, int32 topology) ----------------
        dev = self.device
        f32 = np.float32
        self.X = wp.array(Xc.astype(f32), dtype=wp.vec3, device=dev)
        self.x = wp.array(Xc.astype(f32), dtype=wp.vec3, device=dev)
        self.v = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.x_new = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.v_new = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.f_int = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.fe = wp.zeros((n_elem, 4), dtype=wp.vec3, device=dev)
        self._f_ext_zero = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.f_ext = self._f_ext_zero   # last external force applied by step()

        self.conn = wp.array(conn.astype(np.int32), dtype=wp.int32, device=dev)
        self.grad_N = wp.array(grad_N.astype(f32), dtype=wp.vec3, device=dev)
        self.vol = wp.array(vol.astype(f32), dtype=wp.float32, device=dev)
        self.lam_elem = wp.array(lam_elem.astype(f32), dtype=wp.float32, device=dev)
        self.mu_elem = wp.array(mu_elem.astype(f32), dtype=wp.float32, device=dev)
        self.rho_elem = wp.array(rho_elem.astype(f32), dtype=wp.float32, device=dev)
        self.m_node = wp.array(m_node.astype(f32), dtype=wp.float32, device=dev)
        self.m_inv = wp.array(m_inv.astype(f32), dtype=wp.float32, device=dev)
        self.free_mask = wp.array(free_mask.astype(f32),
                                  dtype=wp.float32, device=dev)
        self.ne_ptr = wp.array(ne_ptr, dtype=wp.int32, device=dev)
        self.ne_elem = wp.array(ne_elem, dtype=wp.int32, device=dev)
        self.ne_local = wp.array(ne_local, dtype=wp.int32, device=dev)

        # scratch host copies for fast bc edits / diagnostics
        self._free_mask_host = free_mask
        self._pe = wp.zeros(n_elem, dtype=wp.float32, device=dev)
        self._ke = wp.zeros(n_node, dtype=wp.float32, device=dev)
        self._sig = wp.zeros(n_elem, dtype=wp.mat33, device=dev)

    # ----------------------------------------------------------------------
    # time integration
    # ----------------------------------------------------------------------
    def step(self, dt, f_ext=None):
        """Advance one explicit central-difference step (all on device)."""
        fext = self._resolve_f_ext(f_ext)
        self.f_ext = fext               # expose for diagnostics / coupling V&V
        wp.launch(_element_internal_force, dim=self.n_elem,
                  inputs=[self.x, self.X, self.conn, self.grad_N, self.vol,
                          self.lam_elem, self.mu_elem, self.fe],
                  device=self.device)
        wp.launch(_gather_node_force, dim=self.n_node,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local,
                          self.fe, self.f_int],
                  device=self.device)
        wp.launch(_integrate, dim=self.n_node,
                  inputs=[fext, self.f_int, self.m_inv, self.free_mask,
                          float(self.damping), float(dt),
                          self.v, self.x, self.v_new, self.x_new],
                  device=self.device)
        self.x, self.x_new = self.x_new, self.x
        self.v, self.v_new = self.v_new, self.v

    def _resolve_f_ext(self, f_ext):
        if f_ext is None:
            return self._f_ext_zero
        if isinstance(f_ext, wp.array):
            return f_ext
        arr = np.ascontiguousarray(f_ext, dtype=np.float32)
        if arr.shape != (self.n_node, 3):
            raise ValueError("f_ext must be (n_node, 3)")
        return wp.array(arr, dtype=wp.vec3, device=self.device)

    def stable_dt(self, safety=0.5):
        """Stable explicit step: safety * min(elastic CFL, damping limit).

        The elastic bound is min_e dt_crit,e = 2/omega_max,e (exact element
        central-difference bound, _element_critical_dt). Mass-proportional
        viscous damping (the `-damping*v` term, damping in force/velocity)
        adds its own explicit bound: the per-node velocity decay factor
        (1 - dt*damping/m_node) must stay in (-1,1), i.e. dt < 2*m_node/damping.
        Without folding damping in, a high global_damping at 0.5*elastic_CFL
        blows up. safety must be < 1; the spec default is 0.5."""
        crit = self._dt_crit
        if self.damping > 0.0:
            crit = min(crit, 2.0 * self._m_node_min / self.damping)
        return safety * crit

    # ----------------------------------------------------------------------
    # boundary conditions
    # ----------------------------------------------------------------------
    def set_velocity(self, vel):
        """Set the whole nodal velocity field (n_node, 3). Fixed nodes are
        forced to zero (top priority). (For a prescribed-velocity *boundary*
        on a subset, use set_driven_velocity.)"""
        v = np.ascontiguousarray(vel, dtype=np.float32)
        if v.shape != (self.n_node, 3):
            raise ValueError("velocity must be (n_node, 3)")
        v[self._fixed_host] = 0.0
        self.v = wp.array(v, dtype=wp.vec3, device=self.device)

    def set_displacement(self, disp):
        """Set node positions from a displacement field: x = X + disp.
        Fixed nodes are clamped to their reference position (top priority)."""
        d = np.ascontiguousarray(disp, dtype=np.float64)
        if d.shape != (self.n_node, 3):
            raise ValueError("displacement must be (n_node, 3)")
        d[self._fixed_host] = 0.0
        x = (self.X.numpy().astype(np.float64) + d).astype(np.float32)
        self.x = wp.array(x, dtype=wp.vec3, device=self.device)

    def set_driven_velocity(self, nodes, vel):
        """Prescribe a constant velocity on `nodes` (driven boundary).

        The nodes are masked out of the force-driven velocity update, so
        they advect at this fixed velocity (x += dt*vel) until changed.
        Fixed nodes cannot be driven (BC precedence fixed > driven)."""
        nodes = np.asarray(list(nodes), dtype=np.int64)
        if nodes.size and (nodes.min() < 0 or nodes.max() >= self.n_node):
            raise ValueError("driven node index out of range (no negatives)")
        if np.any(self._fixed_host[nodes]):
            raise ValueError("cannot drive a fixed node (BC precedence)")
        vel = np.asarray(vel, dtype=np.float32)
        vnp = self.v.numpy()
        vnp[nodes] = vel
        self.v = wp.array(vnp, dtype=wp.vec3, device=self.device)
        self._free_mask_host[nodes] = 0.0
        self.free_mask = wp.array(self._free_mask_host.astype(np.float32),
                                  dtype=wp.float32, device=self.device)

    # ----------------------------------------------------------------------
    # diagnostics (small host readbacks — keep out of hot loops)
    # ----------------------------------------------------------------------
    def positions(self):
        """Absolute current node coordinates (centroid frame + origin)."""
        return self.x.numpy().astype(np.float64) + self._origin

    def velocities(self):
        return self.v.numpy()

    def displacements(self):
        return self.x.numpy() - self.X.numpy()

    @property
    def displacement(self):
        """Nodal displacement field u = x - X, shape (n_node, 3). Frame-
        independent (both x and X are stored in the same centroid frame)."""
        return self.displacements()

    def node_disp(self, i):
        return self.x.numpy()[i] - self.X.numpy()[i]

    def internal_force(self):
        """Assembled internal nodal force for the current state (vec3 array).

        Recomputes f_int from x without advancing time (used by the patch
        test for the constant-stress self-equilibrium check)."""
        wp.launch(_element_internal_force, dim=self.n_elem,
                  inputs=[self.x, self.X, self.conn, self.grad_N, self.vol,
                          self.lam_elem, self.mu_elem, self.fe],
                  device=self.device)
        wp.launch(_gather_node_force, dim=self.n_node,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local,
                          self.fe, self.f_int],
                  device=self.device)
        return self.f_int.numpy()

    def element_stresses(self):
        """Per-element Cauchy stress tensor, shape (n_elem, 3, 3)."""
        wp.launch(_element_stress, dim=self.n_elem,
                  inputs=[self.x, self.X, self.conn, self.grad_N,
                          self.lam_elem, self.mu_elem, self._sig],
                  device=self.device)
        return self._sig.numpy()

    def kinetic_energy(self):
        wp.launch(_node_kinetic_energy, dim=self.n_node,
                  inputs=[self.v, self.m_node, self._ke], device=self.device)
        return float(np.sum(self._ke.numpy(), dtype=np.float64))

    def strain_energy(self):
        wp.launch(_elem_strain_energy, dim=self.n_elem,
                  inputs=[self.x, self.X, self.conn, self.grad_N, self.vol,
                          self.lam_elem, self.mu_elem, self._pe],
                  device=self.device)
        return float(np.sum(self._pe.numpy(), dtype=np.float64))

    def total_energy(self):
        """KE(v^{n+1/2}) + PE(x^n): the raw staggered energy. Oscillates at
        O(omega*dt) about the conserved value (use total_energy_sync for the
        true invariant)."""
        return self.kinetic_energy() + self.strain_energy()

    def total_energy_sync(self, dt, f_ext=None):
        """Total energy with velocity synchronized to the current position
        time level: v^n = v^{n+1/2} + dt/2 * a(x^n). This removes the O(dt)
        leapfrog staggering artifact, leaving only the true bounded O(dt^2)
        energy variation of the central-difference scheme. Diagnostic-only
        (host readbacks); the hot loop never calls it."""
        fext = self._resolve_f_ext(f_ext).numpy().reshape(self.n_node, 3)
        fint = self.internal_force()
        v = self.v.numpy()
        minv = self.m_inv.numpy()[:, None]
        fm = self._free_mask_host[:, None]
        a = minv * (fext - fint - self.damping * v)
        v_sync = v + 0.5 * dt * a * fm
        m = self.m_node.numpy()
        ke = 0.5 * float(np.sum(m * np.sum(v_sync.astype(np.float64) ** 2, axis=1)))
        return ke + self.strain_energy()

    def set_state(self, x=None, v=None):
        """Overwrite current positions / velocities (host arrays).

        ``x`` is given in absolute coordinates and stored in the internal
        centroid frame (see __init__)."""
        if x is not None:
            xc = (np.ascontiguousarray(x, np.float64) - self._origin)
            xc[self._fixed_host] = self.X.numpy()[self._fixed_host]  # clamp fixed
            self.x = wp.array(xc.astype(np.float32),
                              dtype=wp.vec3, device=self.device)
        if v is not None:
            vv = np.ascontiguousarray(v, np.float32)
            vv[self._fixed_host] = 0.0
            self.v = wp.array(vv, dtype=wp.vec3, device=self.device)
