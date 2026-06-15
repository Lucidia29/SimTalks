"""Minimal SIMP topology optimisation (compliance minimisation) on Tet4 FEM.

D-line MVP. Reuses the fp64 differentiable Tet4 forward `DiffFemForward`
(simtalks/solid/fem_diff.py) — its per-element stiffness/strain physics extended
to a per-element modulus leaf — as the linear-elastic state solver, and drives a
classic SIMP outer loop:

  design var   rho_e in [rho_min, 1]          (per element)
  material     E_e = E_min + rho_e**p (E0 - E_min)     (modified SIMP, p=3)
  state        K(rho) u = f                    (solved to static equilibrium)
  objective    c = f^T u                        (compliance, minimise)
  sensitivity  dc/drho_e = -p rho_e^(p-1) (E0 - E_min) * (u_e^T k0_e u_e)
               (SELF-ADJOINT closed form; k0_e = unit-modulus element stiffness)
  regularise   Sigmund sensitivity filter, radius r_min  -> mesh-independent,
               anti-checkerboard (smooths the OC search direction only)
  update       Optimality Criteria (OC) + bisection on the Lagrange multiplier
               for the volume constraint

State solver (two interchangeable paths, verified to agree to ~1e-10 in
compliance):
  "direct" (default, loop): assemble K = sum_e E_e(rho) k0_e and solve K u = f
     exactly (fp64 dense, Dirichlet eliminated). Same operator the differentiable
     forward integrates, but ~1000x faster -> the SIMP loop is usable on CPU.
  "relax": the literal reused fem_diff explicit run_to_rest (K u = f via the
     differentiable forward). Correct but ~10^5 steps/solve; used to cross-
     validate the direct solver, not as the hot loop.

The Sigmund sensitivity filter smooths only the OC search direction; the
material map E(rho), the objective c, and the volume V all stay functions of the
RAW design rho, so the closed-form per-element sensitivity above is exactly
finite-difference-checkable (perturb one rho_e, re-solve, FD of c) — the
double-blind gate.

The compliance problem is self-adjoint, so the sensitivity is the negative of
(p rho^{p-1}(E0-Emin)) times the element strain energy evaluated at *unit*
modulus — no adjoint solve is needed (the closed form is the standard 99-line
result, Bendsoe & Sigmund, *Topology Optimization*, 2003; Sigmund 2001).

The per-element modulus is the only extension to fem_diff: DiffFemForward gained
an optional E_elem leaf + a per-element internal-force kernel
(_diff_internal_force_pe); the original single-(E,nu) path (and adjoint_fem) is
untouched.

fp64 throughout (consistent with fem_diff). CPU-friendly (~20x10x4 elems runs in
a couple of minutes). Project-local I/O only; no network, no deps beyond
numpy/warp/matplotlib (matplotlib only in the plotting helper, imported lazily).
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .fem_explicit import _tet_grad_volume
from .fem_diff import DiffFemForward


# ==========================================================================
# Geometry / problem setup
# ==========================================================================
_HEX_TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
             (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def cantilever_scene(nx=20, ny=10, nz=4, L=2.0, H=1.0, W=0.4, F=1.0,
                     rho_phys=1.0, device="cpu"):
    """Standard 3D cantilever benchmark.

    A structured box [0,L] x [0,H] x [0,W] meshed into nx*ny*nz hexes, each
    split into 6 Tet4 (so n_elem = 6*nx*ny*nz). The x=0 face is fully fixed
    (clamped); a downward (-y) point-equivalent load F is applied, distributed
    over the nodes of the free-end mid-height edge (x=L, y=H/2 line) — the
    classic MBB/cantilever tip load.

    Returns a dict consumable by SimpTopOpt: mesh, BCs, load, the hex grouping
    of tets (for reporting/plotting), element centroids and the nominal element
    size.
    """
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(0.0, H, ny + 1)
    zs = np.linspace(0.0, W, nz + 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    n_node = (nx + 1) * (ny + 1) * (nz + 1)
    nodes = np.zeros((n_node, 3), np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = (xs[i], ys[j], zs[k])

    elems = []
    hex_of_elem = []          # which hex each tet came from (for plotting)
    h = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [nid(i, j, k), nid(i + 1, j, k),
                     nid(i + 1, j + 1, k), nid(i, j + 1, k),
                     nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX_TETS:
                    elems.append([c[t[0]], c[t[1]], c[t[2]], c[t[3]]])
                    hex_of_elem.append(h)
                h += 1
    elements = np.asarray(elems, np.int64)
    hex_of_elem = np.asarray(hex_of_elem, np.int64)

    # clamp the whole x=0 face
    fixed = [nid(0, j, k) for j in range(ny + 1) for k in range(nz + 1)]

    # tip load: free-end (x=L) nodes nearest mid-height y=H/2, all z
    jmid = ny // 2
    load_nodes = [nid(nx, jmid, k) for k in range(nz + 1)]
    f_ext = np.zeros((n_node, 3), np.float64)
    f_ext[load_nodes, 1] = -F / len(load_nodes)

    # element centroids + nominal element size (for the density filter radius)
    centroids = nodes[elements].mean(axis=1)
    elem_size = float(min(L / nx, H / ny, W / nz))

    return {
        "nodes": nodes, "elements": elements, "fixed_nodes": np.asarray(fixed),
        "f_ext": f_ext, "rho": rho_phys, "device": device,
        "hex_of_elem": hex_of_elem, "centroids": centroids,
        "elem_size": elem_size, "grid": (nx, ny, nz),
        "dims": (L, H, W), "load_nodes": np.asarray(load_nodes),
    }


# ==========================================================================
# Shared structured-box mesher (Hex grid -> 6 Tet4 each) for the benchmarks
# ==========================================================================
def _box_mesh(nx, ny, nz, L, H, W):
    """Mesh the box [0,L]x[0,H]x[0,W] into nx*ny*nz hexes, each split into the
    same 6 Tet4 as cantilever_scene (so n_elem = 6*nx*ny*nz and the local
    node-major DOF ordering / k0 assembly is byte-identical across all scenes).

    Returns (nodes (N,3), elements (E,4), hex_of_elem (E,), nid) where nid(i,j,k)
    -> the linear node index of grid corner (i,j,k). Factored out so the MBB and
    L-bracket scenes share exactly cantilever_scene's element geometry and only
    differ in BCs / load / kept-region — keeps k0_e provably the same operator."""
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(0.0, H, ny + 1)
    zs = np.linspace(0.0, W, nz + 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    n_node = (nx + 1) * (ny + 1) * (nz + 1)
    nodes = np.zeros((n_node, 3), np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = (xs[i], ys[j], zs[k])

    elems, hex_of_elem, h = [], [], 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [nid(i, j, k), nid(i + 1, j, k),
                     nid(i + 1, j + 1, k), nid(i, j + 1, k),
                     nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX_TETS:
                    elems.append([c[t[0]], c[t[1]], c[t[2]], c[t[3]]])
                    hex_of_elem.append(h)
                h += 1
    return (np.asarray(elems, np.int64), nodes,
            np.asarray(hex_of_elem, np.int64), nid)


def _dof_mask_from_nodes(node_ids, comp, n_node):
    """Boolean (3*n_node,) mask pinning component `comp` (0=x,1=y,2=z) of the
    given node ids. Helper for the partial/symmetry BCs of the benchmark scenes
    (node-major DOF layout 3n+c)."""
    m = np.zeros(3 * n_node, bool)
    ids = np.asarray(list(node_ids), np.int64)
    if ids.size:
        m[3 * ids + comp] = True
    return m


def mbb_beam_scene(nx=60, ny=20, nz=2, L=3.0, H=1.0, W=0.1, F=1.0,
                   rho_phys=1.0, device="cpu"):
    """Standard MBB beam benchmark (half-model, exploiting left-right symmetry).

    The MBB beam is the canonical topology-optimisation testcase: a simply
    supported beam with a central top load, whose optimum is the classic
    symmetric Michell-like truss. Only the LEFT HALF is modelled (Bendsoe &
    Sigmund, *Topology Optimization*, 2003; Sigmund's 99-line uses exactly this
    half + symmetry), domain [0,L] x [0,H] x [0,W]:

      * x = 0 plane  : SYMMETRY roller -> pin u_x = 0 (the cut plane cannot move
                       in x). This is a *partial* BC (only the x-component), so
                       it is supplied via `fixed_dofs`, not `fixed_nodes`.
      * (x=L, y=0)   : the right-hand simple support -> pin u_y = 0 along the
                       bottom-right edge (all z).  u_x there stays free (roller).
      * one node     : pin u_z = 0 along the bottom-right support edge to remove
                       the z rigid-body / drift mode (3D out-of-plane); W is thin
                       so this barely perturbs the in-plane MBB result.
      * load         : downward (-y) F on the TOP-LEFT edge (x=0, y=H, all z) —
                       half of the full beam's central load, sitting on the
                       symmetry plane. Distributed over the z nodes.

    Returns the same dict shape as cantilever_scene, plus `fixed_dofs` (the
    partial-BC mask) so SimpTopOpt/the solvers impose the roller correctly."""
    elements, nodes, hex_of_elem, nid = _box_mesh(nx, ny, nz, L, H, W)
    n_node = nodes.shape[0]

    # symmetry plane x=0: pin u_x only (roller)
    sym_nodes = [nid(0, j, k) for j in range(ny + 1) for k in range(nz + 1)]
    fixed_dofs = _dof_mask_from_nodes(sym_nodes, 0, n_node)
    # bottom-right simple support (x=L, y=0): pin u_y (all z)
    supp_nodes = [nid(nx, 0, k) for k in range(nz + 1)]
    fixed_dofs |= _dof_mask_from_nodes(supp_nodes, 1, n_node)
    # remove out-of-plane z drift: pin u_z on the support edge
    fixed_dofs |= _dof_mask_from_nodes(supp_nodes, 2, n_node)

    # central load (top-left edge x=0, y=H), distributed over z
    load_nodes = [nid(0, ny, k) for k in range(nz + 1)]
    f_ext = np.zeros((n_node, 3), np.float64)
    f_ext[load_nodes, 1] = -F / len(load_nodes)

    centroids = nodes[elements].mean(axis=1)
    elem_size = float(min(L / nx, H / ny, W / nz))
    return {
        "nodes": nodes, "elements": elements,
        "fixed_nodes": np.asarray([], np.int64),   # all BCs are partial (rollers)
        "fixed_dofs": fixed_dofs,
        "f_ext": f_ext, "rho": rho_phys, "device": device,
        "hex_of_elem": hex_of_elem, "centroids": centroids,
        "elem_size": elem_size, "grid": (nx, ny, nz),
        "dims": (L, H, W), "load_nodes": np.asarray(load_nodes),
    }


def lbracket_scene(nx=40, ny=40, nz=2, L=1.0, H=1.0, W=0.05, F=1.0,
                   cut=0.6, rho_phys=1.0, device="cpu"):
    """Classic L-bracket benchmark (re-entrant corner, stress concentration).

    A non-convex L-shaped design domain: the full box [0,L]x[0,H]x[0,W] with the
    upper-right block removed. The removed (void) elements are deactivated by
    pinning their design density at rho_min via a `passive_void` mask — the
    optimiser cannot place material there, so the L-shape (and its re-entrant
    corner, the textbook stress-concentration site) is enforced.

      * geometry : keep elements whose centroid is NOT in the upper-right block
                   x > cut*L AND y > cut*H  (so the kept region is an L).
      * support  : the TOP edge of the vertical arm (y = H, all x<=cut*L) is fully
                   clamped (the bracket hangs from the ceiling).
      * load     : downward (-y) F at the tip of the horizontal arm — the free
                   end (x = L) at the vertical mid-height of that arm (y ~ cut/2),
                   distributed over z.

    `cut` is the fraction of L/H at which the corner is cut (0.6 -> arms are 40%
    of the side, the common ratio). Returns cantilever_scene's dict shape plus
    `passive_void` (bool over elements, True = forced void)."""
    elements, nodes, hex_of_elem, nid = _box_mesh(nx, ny, nz, L, H, W)
    n_node = nodes.shape[0]
    centroids = nodes[elements].mean(axis=1)

    # passive void = upper-right block (makes the domain an L)
    xc, yc = centroids[:, 0], centroids[:, 1]
    passive_void = (xc > cut * L) & (yc > cut * H)

    # clamp the top of the vertical arm (y = H, x <= cut*L): full fixity
    eps = 1e-9
    fixed = [nid(i, ny, k)
             for i in range(nx + 1) if nodes[nid(i, ny, 0), 0] <= cut * L + eps
             for k in range(nz + 1)]

    # load at the tip of the horizontal arm: x = L, y closest to cut*H/2
    jload = int(round((cut * 0.5 * H) / (H / ny)))
    jload = max(0, min(ny, jload))
    load_nodes = [nid(nx, jload, k) for k in range(nz + 1)]
    f_ext = np.zeros((n_node, 3), np.float64)
    f_ext[load_nodes, 1] = -F / len(load_nodes)

    elem_size = float(min(L / nx, H / ny, W / nz))
    return {
        "nodes": nodes, "elements": elements,
        "fixed_nodes": np.asarray(fixed, np.int64), "f_ext": f_ext,
        "rho": rho_phys, "device": device, "hex_of_elem": hex_of_elem,
        "centroids": centroids, "elem_size": elem_size, "grid": (nx, ny, nz),
        "dims": (L, H, W), "load_nodes": np.asarray(load_nodes),
        "passive_void": passive_void, "cut": cut,
    }


# ==========================================================================
# Heaviside projection (3-field SIMP: design rho -> filtered -> projected)
# ==========================================================================
def heaviside_project(rho_tilde, beta, eta=0.5):
    """Smoothed-Heaviside projection of the filtered density (Wang, Lazarov &
    Sigmund 2011 / Guest, Prevost & Belytschko 2004):

        rho_bar = ( tanh(beta*eta) + tanh(beta*(rho_tilde - eta)) )
                  / ( tanh(beta*eta) + tanh(beta*(1 - eta)) )

    Maps the smooth filtered field rho_tilde in [0,1] toward a sharp 0/1 step at
    the threshold eta; beta controls the steepness (beta->0 is the identity,
    beta->inf is a hard Heaviside). Volume-preserving threshold eta in (0,1).
    """
    tb_eta = np.tanh(beta * eta)
    num = tb_eta + np.tanh(beta * (rho_tilde - eta))
    den = tb_eta + np.tanh(beta * (1.0 - eta))
    return num / den


def heaviside_deriv(rho_tilde, beta, eta=0.5):
    """d rho_bar / d rho_tilde for the smoothed-Heaviside projection above:

        d rho_bar/d rho_tilde = beta * (1 - tanh^2(beta*(rho_tilde - eta)))
                                / ( tanh(beta*eta) + tanh(beta*(1 - eta)) )

    This is the extra factor the chain rule inserts between dc/d rho_bar and the
    filter transpose (the NEW differentiable maths the FD gate must confirm)."""
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    sech2 = 1.0 - np.tanh(beta * (rho_tilde - eta)) ** 2
    return beta * sech2 / den


# ==========================================================================
# Unit-modulus element stiffness k0_e (for the self-adjoint sensitivity)
# ==========================================================================
def unit_element_stiffness(Xe, nu):
    """12x12 Tet4 element stiffness at UNIT Young's modulus (E=1), Poisson nu.

    Constant-strain Tet4: K_e = V_e * B^T C B with B built from the constant
    shape-function gradients. Written here in the same tensor (lam,mu) block
    form used by fem_explicit._element_critical_dt so it is provably the same
    operator the forward assembles — evaluated at E=1 so that, by linearity in
    E, the element strain energy of the real solve is
        U_e = 1/2 E_e * (u_e^T k0_e u_e),
    and u_e^T k0_e u_e is exactly the factor in the SIMP sensitivity.
    """
    grad, vol = _tet_grad_volume(Xe)
    mu = 1.0 / (2.0 * (1.0 + nu))
    lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    Ke = np.zeros((12, 12), np.float64)
    eye = np.eye(3)
    for a in range(4):
        ga = grad[a]
        for b in range(4):
            gb = grad[b]
            block = vol * (lam * np.outer(ga, gb)
                           + mu * np.outer(gb, ga)
                           + mu * float(np.dot(ga, gb)) * eye)
            Ke[3 * a:3 * a + 3, 3 * b:3 * b + 3] = block
    return Ke, vol


# ==========================================================================
# Direct linear static reference (for the FD sensitivity gate & cross-check)
# ==========================================================================
def assemble_global_K(elements, k0, E_elem, n_node):
    """Assemble the global stiffness K = sum_e E_e * k0_e as a dense (3N x 3N)
    fp64 matrix. Used ONLY as a clean reference: a direct solve has no explicit-
    relaxation residual, so finite-differencing its compliance gives a noise-
    free sensitivity check (the gate target 1e-3 is then a pure FD-truncation
    limit, not an fp/relaxation artefact). k0 is the per-element unit-modulus
    stiffness (same operator the forward assembles), so K here == the forward's
    effective stiffness by construction. Dense is fine for the small gate mesh.

    Vectorised: per-element 12x12 contributions E_e*k0_e are scattered into the
    global matrix in one np.add.at over the (12x12) outer product of each
    element's global DOFs (edof from _element_dof_map — the same node-major
    ordering k0 is built in). No Python loop over elements, so the dense solver
    is fast enough to drive the showcase benchmarks (still O(ndof^2) memory, so
    cg_static_solve remains the path for genuinely large meshes)."""
    ndof = 3 * n_node
    K = np.zeros((ndof, ndof), np.float64)
    edof = _element_dof_map(elements)                      # (n_elem, 12)
    Ke = E_elem[:, None, None] * k0                        # (n_elem, 12, 12)
    rows = np.broadcast_to(edof[:, :, None], Ke.shape)     # (n_elem,12,12)
    cols = np.broadcast_to(edof[:, None, :], Ke.shape)
    np.add.at(K, (rows.ravel(), cols.ravel()), Ke.ravel())
    return K


def direct_static_solve(elements, k0, E_elem, f_ext, fixed_nodes, n_node,
                        fixed_dofs=None):
    """Solve K(E) u = f directly (dense, fp64) with the fixed DOFs eliminated.

    Returns u (n_node, 3) and compliance c = f^T u. This is the noise-free
    static reference for the sensitivity FD gate and a cross-check that
    run_to_rest relaxes to the same equilibrium.

    fixed_dofs (optional): a boolean mask over the 3*n_node global DOFs (True =
    Dirichlet-fixed). It is OR-ed with the full-node clamps from `fixed_nodes`,
    so a scene can impose *partial* BCs — e.g. a symmetry plane that pins only
    u_x, or a roller that pins only u_y (MBB / L-bracket). When None the
    behaviour is identical to the original full-node-clamp solver."""
    K = assemble_global_K(elements, k0, E_elem, n_node)
    f = np.ascontiguousarray(f_ext, np.float64).reshape(-1)
    fixed_mask = ~_free_dof_mask(fixed_nodes, n_node, fixed_dofs)
    free_dof = np.where(~fixed_mask)[0]
    u = np.zeros(3 * n_node, np.float64)
    Kff = K[np.ix_(free_dof, free_dof)]
    u[free_dof] = np.linalg.solve(Kff, f[free_dof])
    c = float(f @ u)
    return u.reshape(n_node, 3), c


# ==========================================================================
# Matrix-free CG static solve (scalable; no global matrix assembled)
# ==========================================================================
def _element_dof_map(elements):
    """Per-element global DOF indices, shape (n_elem, 12), NODE-MAJOR:
    [n0_x,n0_y,n0_z, n1_x,..., n3_z]. This is the SAME local ordering used by
    `unit_element_stiffness` (Ke block a,b at rows/cols 3a..3a+2 / 3b..3b+2)
    and by `_compliance_and_sens` (u[conn].reshape(n_elem,12)), so k0_e acts on
    the gathered element displacement vector exactly as assembled. Global DOF of
    node n component c is 3n+c."""
    conn = np.ascontiguousarray(elements, np.int64)          # (n_elem, 4)
    base = 3 * conn                                           # (n_elem, 4)
    # broadcast node bases to the 3 components -> (n_elem, 4, 3) -> (n_elem, 12)
    edof = (base[:, :, None] + np.arange(3, dtype=np.int64)[None, None, :])
    return edof.reshape(conn.shape[0], 12)


def _free_dof_mask(fixed_nodes, n_node, fixed_dofs=None):
    """Boolean (3*n_node,) mask of FREE DOFs (True = free). Dirichlet DOFs of
    the fixed nodes are False -> they are projected out of the CG subspace.

    fixed_dofs (optional): an additional boolean (3*n_node,) mask of DOFs to pin
    (True = fixed). It is OR-ed with the per-node clamps so a scene can mix
    full-node clamps with *partial* DOF constraints (symmetry rollers etc.). The
    node-major DOF layout is 3n+c (node n, component c) — the same ordering used
    everywhere else (k0 blocks, element gather)."""
    fixed = np.zeros(n_node, bool)
    if fixed_nodes is not None:
        idx = np.asarray(list(fixed_nodes), np.int64)
        if idx.size:
            fixed[idx] = True
    dof_fixed = np.repeat(fixed, 3)
    if fixed_dofs is not None:
        fd = np.asarray(fixed_dofs, bool).reshape(-1)
        if fd.shape[0] != 3 * n_node:
            raise ValueError(
                f"fixed_dofs has length {fd.shape[0]}, expected {3 * n_node}")
        dof_fixed = dof_fixed | fd
    return ~dof_fixed


def _make_matvec(k0, E_elem, edof, ndof, free):
    """Build the matrix-free operator x -> (K x) restricted to free DOFs.

    K x = sum_e E_e * (k0_e @ x_e), x_e = x gathered on the element's 12 DOFs,
    result scattered back (np.add.at). No global (ndof x ndof) matrix is ever
    formed -> O(n) memory. The fixed DOFs are zeroed on input and output so the
    operator is the SPD free-DOF block K_ff (Dirichlet eliminated), matching
    direct_static_solve's K[ix(free,free)]."""
    Ke = (E_elem[:, None, None] * k0)            # (n_elem, 12, 12) scaled stiff.
    edof_flat = edof.ravel()                      # precomputed flat scatter index

    def matvec(x):
        xx = x * free                            # restrict to free DOFs
        xe = xx[edof]                            # (n_elem, 12) gather
        fe = np.einsum("eij,ej->ei", Ke, xe)     # (n_elem, 12) local K_e x_e
        # scatter-add to global via bincount (≈6x faster than np.add.at and
        # bit-identical: bincount sums weights by index, the same reduction)
        out = np.bincount(edof_flat, weights=fe.ravel(), minlength=ndof)
        return out * free                        # project result to free DOFs

    return matvec


def _jacobi_diag(k0, E_elem, edof, ndof, free):
    """Jacobi (diagonal) preconditioner diag(K) = sum_e E_e * diag(k0_e),
    scattered to global DOFs. Cheap: one (n_elem,12) gather of the element
    diagonals. On fixed DOFs the diagonal is forced to 1 so M^{-1} there is a
    harmless identity (those DOFs are already projected out by `free`)."""
    diag_e = np.einsum("eii->ei", k0) * E_elem[:, None]   # (n_elem, 12)
    d = np.bincount(edof.ravel(), weights=diag_e.ravel(), minlength=ndof)
    d = np.where(free, d, 1.0)
    # guard against any zero/negative diagonal (shouldn't happen for SPD K_ff
    # with E_e>0, but keep the preconditioner well-defined)
    d = np.where(d > 0.0, d, 1.0)
    return d


def cg_static_solve(elements, k0, E_elem, f_ext, fixed_nodes, n_node,
                    *, tol=1e-10, maxiter=None, x0=None, return_info=False,
                    fixed_dofs=None):
    """Solve K(E) u = f matrix-free with Jacobi-preconditioned CG.

    Signature/returns MIRROR `direct_static_solve`: returns (u (n_node,3),
    compliance c = f^T u). The third return slot (CG info dict) is opt-in via
    return_info=True so the function is a drop-in for the dense solver.

    Matrix-free: K never assembled (O(n) memory). matvec does
        K x = sum_e E_e * (k0_e x_e)
    by element gather / local multiply / scatter (`_make_matvec`). Dirichlet BCs
    are imposed by projecting the fixed DOFs out of the operator and the RHS, so
    CG runs on the SPD free-DOF subspace (the same K_ff direct_static_solve
    eliminates). Jacobi (diagonal) preconditioning accelerates convergence on
    the high-contrast SIMP stiffness.

    Parameters
    ----------
    tol : relative residual stopping tolerance ||r||/||b|| (preconditioned-CG
        loop checks the *true* residual norm). Default 1e-10 so the CG solution
        matches the dense solve tightly enough for the FD sensitivity gate.
    maxiter : CG iteration cap (default = n_free_dof, the theoretical CG bound).
    x0 : optional initial guess u (n_node,3) or flat (3*n_node,) — WARM START
        (e.g. the previous OC iterate); fixed DOFs are re-zeroed.
    return_info : if True, also return a dict {iters, res, converged, n_free}.
    """
    elements = np.ascontiguousarray(elements, np.int64)
    E_elem = np.ascontiguousarray(E_elem, np.float64)
    ndof = 3 * n_node
    edof = _element_dof_map(elements)
    free = _free_dof_mask(fixed_nodes, n_node, fixed_dofs).astype(np.float64)
    n_free = int(free.sum())

    matvec = _make_matvec(k0, E_elem, edof, ndof, free)
    Minv = 1.0 / _jacobi_diag(k0, E_elem, edof, ndof, free)

    b = np.ascontiguousarray(f_ext, np.float64).reshape(-1) * free
    bnorm = float(np.sqrt(b @ b))
    if bnorm == 0.0:                              # zero load -> zero solution
        u = np.zeros(ndof, np.float64)
        if return_info:
            return (u.reshape(n_node, 3), 0.0,
                    {"iters": 0, "res": 0.0, "converged": True, "n_free": n_free})
        return u.reshape(n_node, 3), 0.0

    # initial guess (warm start), projected to the free subspace
    if x0 is not None:
        x = np.ascontiguousarray(x0, np.float64).reshape(-1).copy() * free
    else:
        x = np.zeros(ndof, np.float64)

    if maxiter is None:
        maxiter = max(1, n_free)

    # Preconditioned CG (Jacobi). Standard Hestenes-Stiefel with M = diag(K).
    r = b - matvec(x)
    z = Minv * r
    p = z.copy()
    rz = float(r @ z)
    iters = 0
    res = float(np.sqrt(r @ r)) / (bnorm + 1e-300)
    converged = res < tol
    while iters < maxiter and not converged:
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 0.0:                           # SPD violated -> stop (report)
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        iters += 1
        res = float(np.sqrt(r @ r)) / (bnorm + 1e-300)
        if res < tol:
            converged = True
            break
        z = Minv * r
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new

    u = x * free
    c = float(b @ u)                             # = f^T u (f already free-masked)
    if return_info:
        info = {"iters": iters, "res": res, "converged": converged,
                "n_free": n_free}
        return u.reshape(n_node, 3), c, info
    return u.reshape(n_node, 3), c


# ==========================================================================
# Density filter (radius r_min, linear cone weights)
# ==========================================================================
class DensityFilter:
    """Linear (cone) neighbourhood filter on element centroids, radius r_min.

    Builds the standard SIMP weight operator H with w_ef = max(0, r_min - dist)
    and row-normalises (H_s = H / sum_f H_ef). Applied to BOTH the density
    field (filtered_rho = H_s @ rho) and, by the chain rule, to the
    sensitivity: dc/drho_phys -> H_s^T @ dc/drho_phys. Using the same operator
    for both is the consistent "density filter" (Bourdin 2001 / Bruns-Tortorelli),
    which removes mesh dependence and checkerboarding.

    Neighbours are found with a uniform spatial hash so cost is ~O(n_elem) for a
    local radius (no n^2 distance matrix) — keeps the 20x10x4*6 = 4800-element
    mesh light on CPU.
    """

    def __init__(self, centroids, r_min):
        c = np.ascontiguousarray(centroids, np.float64)
        n = c.shape[0]
        self.n = n
        self.r_min = float(r_min)
        # spatial hash on a grid of cell size r_min
        cell = max(r_min, 1e-12)
        keys = np.floor(c / cell).astype(np.int64)
        buckets: dict[tuple, list[int]] = {}
        for e in range(n):
            buckets.setdefault(tuple(keys[e]), []).append(e)

        rows, cols, wts = [], [], []
        offs = [(-1, 0, 1)] * 3
        for e in range(n):
            ke = keys[e]
            ce = c[e]
            wsum = 0.0
            loc_c, loc_w = [], []
            for dx in offs[0]:
                for dy in offs[1]:
                    for dz in offs[2]:
                        b = buckets.get((ke[0] + dx, ke[1] + dy, ke[2] + dz))
                        if not b:
                            continue
                        for f in b:
                            d = float(np.linalg.norm(ce - c[f]))
                            w = r_min - d
                            if w > 0.0:
                                loc_c.append(f)
                                loc_w.append(w)
                                wsum += w
            inv = 1.0 / wsum if wsum > 0.0 else 0.0
            for f, w in zip(loc_c, loc_w):
                rows.append(e)
                cols.append(f)
                wts.append(w * inv)       # row-normalised
        self.rows = np.asarray(rows, np.int64)
        self.cols = np.asarray(cols, np.int64)
        self.wts = np.asarray(wts, np.float64)

    def apply(self, x):
        """H_s @ x  (row-normalised cone average). bincount scatter (≈6x faster
        than np.add.at, same index-sum reduction)."""
        return np.bincount(self.rows, weights=self.wts * x[self.cols],
                           minlength=self.n)

    def applyT(self, x):
        """H_s^T @ x  (transpose, for the sensitivity chain rule)."""
        return np.bincount(self.cols, weights=self.wts * x[self.rows],
                           minlength=self.n)


# ==========================================================================
# SIMP topology optimiser
# ==========================================================================
class SimpTopOpt:
    """Compliance-minimising SIMP on a Tet4 mesh, self-adjoint sensitivity.

    Two regularisation schemes are supported, selected by `projection`:

    * projection=None (default) -- the original SENSITIVITY-FILTER scheme. The
      material map E(rho), objective and volume are all functions of the RAW
      design rho; the Sigmund filter smooths only the OC search direction. The
      closed-form sensitivity stays exactly FD-checkable against rho. (All the
      legacy behaviour / tests are this path, unchanged.)

    * projection="heaviside" -- the standard 3-FIELD SIMP (Wang-Lazarov-Sigmund
      2011): design rho --DENSITY FILTER--> rho_tilde --HEAVISIDE--> rho_bar, and
      E / objective / volume are functions of the PROJECTED rho_bar (giving sharp
      near-0/1 designs). The sensitivity then carries the chain rule
          dc/drho = H_s^T ( drho_bar/drho_tilde  *  dc/drho_bar ),
      with dc/drho_bar the usual self-adjoint SIMP term evaluated at rho_bar.
      beta sharpens via continuation in run(); the volume constraint is enforced
      on rho_bar (see _oc_update).

    Parameters
    ----------
    scene : dict from cantilever_scene / mbb_beam_scene / lbracket_scene (keys:
        nodes, elements, fixed_nodes, f_ext, rho, device, centroids, elem_size;
        optionally fixed_dofs for partial/symmetry BCs and passive_void for
        forced-void elements).
    vol_frac : target volume fraction (sum rho_phys_e V_e / sum V_e), on the
        physical field (rho_bar under projection, else rho).
    p : SIMP penalty exponent (3 classic).
    r_min : filter radius (absolute length; default 1.5 * elem_size).
    E0, E_min : solid / void modulus. E_min>0 keeps K non-singular.
    nu : Poisson ratio (shared across elements).
    rho_min : design-variable floor (kept = E_min/E0-ish small but >0).
    move : OC move limit per iteration.
    projection : None (sensitivity filter) or "heaviside" (3-field).
    beta : initial Heaviside steepness (projection="heaviside" only).
    eta : Heaviside threshold in (0,1) (0.5 = volume-preserving).
    """

    def __init__(self, scene, *, vol_frac=0.4, p=3.0, r_min=None,
                 E0=1.0, E_min=1e-9, nu=0.3, rho_min=1e-3, move=0.2,
                 solver="direct", rest_tol=1e-9, max_rest_steps=600000,
                 cg_tol=1e-10, cg_maxiter=None,
                 projection=None, beta=1.0, eta=0.5):
        self.scene = scene
        self.nodes = np.ascontiguousarray(scene["nodes"], np.float64)
        self.elements = np.ascontiguousarray(scene["elements"], np.int64)
        self.f_ext = np.ascontiguousarray(scene["f_ext"], np.float64)
        self.device = scene.get("device", "cpu")
        self.n_elem = self.elements.shape[0]
        self.n_node = self.nodes.shape[0]

        self.vol_frac = float(vol_frac)
        self.p = float(p)
        self.E0 = float(E0)
        self.E_min = float(E_min)
        self.nu = float(nu)
        self.rho_min = float(rho_min)
        self.move = float(move)
        self.solver = str(solver)
        self.rest_tol = float(rest_tol)
        self.max_rest_steps = int(max_rest_steps)
        self.cg_tol = float(cg_tol)
        self.cg_maxiter = None if cg_maxiter is None else int(cg_maxiter)
        self._u_prev = None              # CG warm-start cache (flat 3*n_node)
        self.last_cg_info = None         # diagnostics from the last cg solve
        es = scene.get("elem_size", 1.0)
        self.r_min = float(r_min) if r_min is not None else 1.5 * es

        # --- 3-field (Heaviside-projection) configuration -------------------
        if projection not in (None, "heaviside"):
            raise ValueError(f"unknown projection {projection!r}")
        self.projection = projection
        self.beta = float(beta)          # current Heaviside steepness (mutated by
        #                                  continuation in run())
        self.eta = float(eta)            # projection threshold

        # --- precompute unit-modulus element stiffness k0_e + volumes -------
        self.k0 = np.empty((self.n_elem, 12, 12), np.float64)
        self.vol = np.empty(self.n_elem, np.float64)
        for e in range(self.n_elem):
            Xe = self.nodes[self.elements[e]]
            self.k0[e], self.vol[e] = unit_element_stiffness(Xe, self.nu)
        self.vol_total = float(self.vol.sum())

        # --- density filter -------------------------------------------------
        self.filter = DensityFilter(scene["centroids"], self.r_min)

        # --- design variables ----------------------------------------------
        self.rho = np.full(self.n_elem, self.vol_frac, np.float64)
        self.fixed_nodes = scene.get("fixed_nodes")
        # partial / symmetry Dirichlet DOFs (e.g. MBB rollers); None for the
        # full-node-clamp scenes -> solver behaviour unchanged there.
        self.fixed_dofs = scene.get("fixed_dofs")
        # forced-void elements (e.g. the L-bracket re-entrant cut): their design
        # density is pinned at rho_min every iteration so no material is placed.
        pv = scene.get("passive_void")
        self.passive_void = (None if pv is None
                             else np.asarray(pv, bool).reshape(self.n_elem))
        if self.passive_void is not None:
            self.rho[self.passive_void] = self.rho_min

        # --- state solver -----------------------------------------------------
        # "direct": assemble K = sum_e E_e(rho) k0_e and solve K u = f exactly
        #   (fp64 dense, eliminated Dirichlet DOFs). This is the SAME operator the
        #   differentiable forward integrates — verified to match run_to_rest to
        #   ~1e-10 in compliance — but ~1000x faster, so the SIMP loop is usable
        #   on CPU. This is the default loop solver. Dense -> O(n^2) memory, so it
        #   only scales to small meshes (kept as default + small-mesh cross-check).
        # "cg": matrix-free Jacobi-preconditioned conjugate gradients
        #   (cg_static_solve). Same SPD free-DOF operator K_ff as "direct" but K
        #   is never assembled (O(n) memory) and the OC loop warm-starts each
        #   solve from the previous iterate -> scales to large meshes the dense
        #   path cannot hold. CG converges to tol=cg_tol; with a tight tol it
        #   reproduces the direct solution (and its FD-checkable sensitivity).
        # "relax": the reused fem_diff explicit forward run_to_rest (the literal
        #   "K u = f via the differentiable forward" path). Correct but slow
        #   (~10^5 steps/solve); kept for cross-validation, not the hot loop.
        self.fem = None
        self.dt = None
        if self.solver == "relax":
            self._build_fem()

        self.history = {"compliance": [], "vol_frac": [], "change": [],
                        "grayness": [], "beta": []}

    def _build_fem(self):
        """Lazily construct the reused fp64 differentiable forward (built at E0
        so its CFL/damping bound is the stiffest-material bound; per-element E is
        pushed each design iteration)."""
        if self.fem is None:
            self.fem = DiffFemForward(
                self.nodes, self.elements, E=self.E0, nu=self.nu,
                rho=self.scene["rho"], f_ext=self.f_ext,
                fixed_nodes=self.fixed_nodes, device=self.device,
                E_elem=self._E_of_rho(self._rho_phys(self.rho)))
            self.dt = self.fem.stable_dt(0.5)

    # ------------------------------------------------------------------
    def _E_of_rho(self, rho):
        """Modified SIMP interpolation E_e = E_min + rho^p (E0 - E_min).

        NOTE: this is the pure material interpolation of whatever density field
        is passed in. Under projection="heaviside" the caller passes the PROJECTED
        rho_bar (so E follows the sharp field); under the sensitivity-filter
        scheme it is the raw design rho. The argument is the physical density —
        use _rho_phys() to map a design rho to it."""
        return self.E_min + rho ** self.p * (self.E0 - self.E_min)

    def _rho_phys(self, rho):
        """Physical (material) density for a given design rho.

        * projection=None      -> rho itself (sensitivity-filter scheme: the
          material map uses the raw design directly).
        * projection="heaviside" -> rho_bar = Heaviside( H_s @ rho ): density
          filter then smoothed-Heaviside projection at the current beta/eta. This
          is the field E / objective / volume all see (3-field SIMP)."""
        if self.projection != "heaviside":
            return rho
        rho_tilde = self.filter.apply(rho)
        return heaviside_project(rho_tilde, self.beta, self.eta)

    def _solve_state_for(self, rho, warm_start=False, solver=None):
        """Solve the elastic state for an ARBITRARY design rho (not necessarily
        self.rho). Material modulus is E(_rho_phys(rho)). Returns (u, info).

        Used both by the OC loop (rho = self.rho) and by the FD sensitivity gate
        (rho = a perturbed copy) so the whole design->physical->E->state map is a
        pure function of rho, exactly finite-differenceable."""
        E_elem = self._E_of_rho(self._rho_phys(rho))
        solver = solver or self.solver
        if solver == "direct":
            u, c = direct_static_solve(
                self.elements, self.k0, E_elem,
                self.f_ext, self.fixed_nodes, self.n_node,
                fixed_dofs=self.fixed_dofs)
            return u, {"solver": "direct", "compliance": c}
        if solver == "cg":
            x0 = self._u_prev if warm_start else None
            u, c, info = cg_static_solve(
                self.elements, self.k0, E_elem,
                self.f_ext, self.fixed_nodes, self.n_node,
                tol=self.cg_tol, maxiter=self.cg_maxiter, x0=x0,
                return_info=True, fixed_dofs=self.fixed_dofs)
            if warm_start:
                self._u_prev = u.reshape(-1).copy()
            self.last_cg_info = info
            info = dict(info)
            info.update({"solver": "cg", "compliance": c})
            return u, info
        # relax path (reused differentiable forward)
        self._build_fem()
        self.fem.update_E_elem(E_elem)
        if not warm_start:
            self.fem.reset_state()
        info = self.fem.run_to_rest(dt=self.dt, tol=self.rest_tol,
                                    max_steps=self.max_rest_steps)
        info["solver"] = "relax"
        u = self.fem.displacements()           # (n_node, 3)
        return u, info

    def _solve_state(self, warm_start=False, solver=None):
        """Solve the elastic state for the current design rho. Returns
        (u (n_node,3), info dict).

        solver="direct" (default): exact dense fp64 K(rho) u = f.
        solver="cg": matrix-free Jacobi-PCG K(rho) u = f (no global assembly,
        O(n) memory). warm_start uses the previous OC iterate as the CG initial
        guess (designs vary slowly -> far fewer CG iterations); the FD gate uses
        warm_start=False so each solve is independent (cold-started -> the CG
        solution is a pure function of rho, exactly FD-checkable).
        solver="relax": reused fem_diff explicit run_to_rest. warm_start keeps
        the previous rest state as the initial guess (cuts steps when designs are
        similar); the FD gate uses warm_start=False so each solve is independent.

        Thin wrapper over _solve_state_for(self.rho) (the modulus uses the
        physical density _rho_phys(self.rho), so this transparently follows the
        projected field under projection="heaviside")."""
        return self._solve_state_for(self.rho, warm_start=warm_start,
                                     solver=solver)

    def _compliance_and_sens(self, u):
        """Compliance c = f^T u and the sensitivity w.r.t. the PHYSICAL density
        dc/drho_phys_e = -p rho_phys^{p-1} (E0-Emin) * u_e^T k0_e u_e.

        Returns (c, dc_phys, ue_k0_ue) with dc_phys shape (n_elem,).
        ue_k0_ue (>=0) is the per-element unit strain energy (diagnostics).

        rho_phys = _rho_phys(self.rho):
          * projection=None      -> self.rho, so dc_phys == dc/d(design rho)
            exactly (the legacy FD-checkable closed form, unchanged).
          * projection="heaviside" -> rho_bar, so dc_phys == dc/d rho_bar; the
            map to the DESIGN sensitivity dc/drho is then done by _design_sens
            (filter-transpose o Heaviside-derivative chain rule)."""
        f = self.f_ext.reshape(-1)
        uflat = u.reshape(-1)
        c = float(f @ uflat)

        conn = self.elements
        ue = u[conn]                            # (n_elem, 4, 3)
        ue = ue.reshape(self.n_elem, 12)        # node-major: [n0(xyz),n1,...]
        # u_e^T k0_e u_e  per element (Einstein sum, vectorised)
        ke_ue = np.einsum("eij,ej->ei", self.k0, ue)
        ue_k0_ue = np.einsum("ei,ei->e", ue, ke_ue)   # >= 0 (k0 PSD)
        rho_phys = self._rho_phys(self.rho)
        dEdrho = self.p * rho_phys ** (self.p - 1.0) * (self.E0 - self.E_min)
        dc = -dEdrho * ue_k0_ue
        return c, dc, ue_k0_ue

    def _design_sens(self, dc_phys):
        """Map the physical-density sensitivity dc/drho_phys to the DESIGN-variable
        sensitivity dc/drho used by OC.

        * projection=None       -> identity (dc_phys is already dc/drho; OC then
          applies the Sigmund sensitivity filter via _filter_sens, as before).
        * projection="heaviside" -> the 3-field chain rule
              dc/drho = H_s^T ( drho_bar/drho_tilde  *  dc/drho_bar )
          with rho_tilde = H_s @ rho the filtered field and drho_bar/drho_tilde
          the smoothed-Heaviside derivative (heaviside_deriv) at the current beta.
          This is the NEW differentiable maths gated by the FD check."""
        if self.projection != "heaviside":
            return dc_phys
        rho_tilde = self.filter.apply(self.rho)
        dproj = heaviside_deriv(rho_tilde, self.beta, self.eta)   # drho_bar/drho_tilde
        return self.filter.applyT(dproj * dc_phys)

    def _filter_sens(self, dc):
        """Sigmund sensitivity filter (1997/2001), the canonical mesh-independence
        / anti-checkerboard regulariser:

            dc_filt_e = ( sum_f Hhat_ef rho_f dc_f ) / max(gamma, rho_e)

        where Hhat is the row-normalised cone weight (DensityFilter.apply). This
        smooths only the SEARCH DIRECTION used by OC — material E(rho), objective
        c, and the volume all stay functions of the raw rho, so the closed-form
        per-element sensitivity stays exactly FD-checkable (gate 1). gamma is a
        small floor so void elements don't blow up the division.
        """
        gamma = 1e-3
        num = self.filter.apply(self.rho * dc)
        return num / np.maximum(gamma, self.rho)

    def _oc_update(self, dc):
        """Optimality-Criteria update with bisection on the volume Lagrange
        multiplier. Standard 99-line scheme: rho_new = clip(rho * sqrt(-dc/lam))
        with move limits and [rho_min,1] box; lam found by bisection so the volume
        hits the target.

        Volume constraint:
          * projection=None       -> constrain the RAW rho (= the material map:
            E uses raw rho under the sensitivity-filter scheme, so this is the
            TRUE material volume; no filtered/raw bookkeeping mismatch).
          * projection="heaviside" -> constrain the PHYSICAL rho_bar =
            _rho_phys(cand). The Heaviside projection is a nonlinear monotone map,
            so rho_bar (hence its volume) is recomputed for the candidate at every
            bisection step. The OC heuristic itself still updates the DESIGN rho.

        Passive-void elements (L-bracket cut) are pinned to rho_min in the
        candidate before the volume is measured, so they consume no material and
        never receive any from the update."""
        rho = self.rho
        l1, l2 = 1e-12, 1e12
        move = self.move
        target_vol = self.vol_frac * self.vol_total
        proj = (self.projection == "heaviside")
        rho_new = rho.copy()
        # OC uses B_e = -dc/lam; dc<=0 so -dc>=0 -> well-defined sqrt.
        neg_dc = np.maximum(-dc, 0.0)
        for _ in range(80):
            lmid = 0.5 * (l1 + l2)
            be = np.sqrt(neg_dc / (lmid + 1e-30))
            cand = rho * be
            cand = np.minimum(rho + move, cand)
            cand = np.minimum(1.0, cand)
            cand = np.maximum(rho - move, cand)
            cand = np.maximum(self.rho_min, cand)
            if self.passive_void is not None:
                cand[self.passive_void] = self.rho_min
            # measure the volume of the *physical* field (rho_bar under
            # projection, else the candidate itself)
            cand_phys = self._rho_phys(cand) if proj else cand
            vol = float(cand_phys @ self.vol)
            if vol > target_vol:
                l1 = lmid
            else:
                l2 = lmid
            rho_new = cand
            if (l2 - l1) / (0.5 * (l1 + l2) + 1e-30) < 1e-6:
                break
        return rho_new

    # ------------------------------------------------------------------
    def step(self, warm_start=True):
        """One full SIMP design iteration. Returns a per-iter record.

        warm_start defaults True (relax solver: re-use the previous rest state
        as the initial guess; ignored by the direct solver).

        Sensitivity path:
          * projection=None       -> Sigmund sensitivity FILTER of the raw
            closed-form dc (legacy; smooths only the search direction).
          * projection="heaviside" -> the 3-field CHAIN RULE via _design_sens
            (filter-transpose o Heaviside-derivative); no sensitivity filter (the
            density filter inside _rho_phys already regularises)."""
        u, info = self._solve_state(warm_start=warm_start)
        c, dc_phys, ue_k0_ue = self._compliance_and_sens(u)
        if self.projection == "heaviside":
            dc = self._design_sens(dc_phys)        # chain rule to design rho
        else:
            dc = self._filter_sens(dc_phys)        # Sigmund sensitivity filter
        rho_old = self.rho.copy()
        self.rho = self._oc_update(dc)
        change = float(np.max(np.abs(self.rho - rho_old)))

        # report the PHYSICAL volume fraction & grayness (what the model sees)
        rho_phys = self._rho_phys(self.rho)
        vf = float(rho_phys @ self.vol) / self.vol_total
        gray = self.grayness()
        self.history["compliance"].append(c)
        self.history["vol_frac"].append(vf)
        self.history["change"].append(change)
        self.history["grayness"].append(gray)
        self.history["beta"].append(self.beta)
        return {"compliance": c, "vol_frac": vf, "change": change,
                "grayness": gray, "beta": self.beta,
                "rest": info, "max_se": float(ue_k0_ue.max())}

    def run(self, max_iter=60, tol=0.01, verbose=True,
            beta_max=None, beta_factor=2.0, beta_iters=25, c_tol=2e-3,
            c_window=6):
        """Main loop, stops on a settled design (or max_iter).

        Heaviside beta continuation (projection="heaviside" only): beta starts at
        the constructor value and is multiplied by `beta_factor` (capped at
        `beta_max`) whenever EITHER the design has settled OR `beta_iters`
        iterations have elapsed at the current beta. Sharpening beta re-introduces
        grayness-driven movement, so the stop only fires once beta has reached
        beta_max (otherwise we would stop on a still-gray intermediate). Default
        beta_max=None disables continuation (fixed beta); for projection=None the
        beta machinery is inert. A common schedule is beta: 1 -> 2 -> 4 -> ... ->
        ~16-32 (Wang-Lazarov-Sigmund 2011).

        Convergence ("settled") is EITHER:
          * max design change < tol (the classic OC criterion), OR
          * the compliance has flat-lined: BOTH the phase-matched relative change
            |c[k]-c[k-2]|/|c[k]| AND the same one step back are < c_tol, over a
            window of `c_window` iters.
        The second test is what stops the high-beta phase: a sharp Heaviside
        projection makes a few elements sitting exactly on the eta threshold flip
        every iteration, so max|delta rho| stays pinned at the move limit forever
        and the compliance settles into a small PERIOD-2 ripple (alternating
        between two nearly-constant values) even though the structure is
        converged. Comparing c[k] to c[k-2] (same phase of the ripple) sees
        through that — both phases must be individually flat — so we don't burn
        all of beta_iters/max_iter on a cosmetic 1-2% toggle. c_tol=0 disables it
        (recover the pure change<tol behaviour)."""
        rec = None
        do_cont = (self.projection == "heaviside" and beta_max is not None)
        iters_at_beta = 0

        def _settled():
            if rec["change"] < tol:
                return True
            c = self.history["compliance"]
            # need c_window lag-2 pairs at the CURRENT beta and enough history
            if (c_tol > 0.0 and iters_at_beta >= c_window + 2
                    and len(c) >= c_window + 2):
                # phase-matched (lag-2) relative changes over the recent window:
                # robust to the period-2 high-beta ripple (each phase flat).
                rels = [abs(c[-i] - c[-i - 2]) / max(abs(c[-i]), 1e-300)
                        for i in range(1, c_window + 1)]
                if max(rels) < c_tol:
                    return True
            return False

        for it in range(max_iter):
            rec = self.step()
            iters_at_beta += 1
            if verbose:
                extra = (f"  rest_steps={rec['rest']['steps']}"
                         if "steps" in rec["rest"] else "")
                gext = (f"  gray={rec['grayness']:.4f}  beta={rec['beta']:.1f}"
                        if self.projection == "heaviside" else "")
                print(f"  it {it+1:3d}  c={rec['compliance']:.6e}  "
                      f"vf={rec['vol_frac']:.4f}  change={rec['change']:.4f}"
                      f"{gext}{extra}")
            settled = _settled()
            if do_cont and self.beta < beta_max and (settled or
                                                     iters_at_beta >= beta_iters):
                self.beta = min(beta_max, self.beta * beta_factor)
                iters_at_beta = 0
                if verbose:
                    print(f"    -> beta continuation: beta = {self.beta:.1f}")
                continue            # don't stop; the sharper beta needs iterating
            at_final_beta = (not do_cont) or self.beta >= beta_max
            if settled and at_final_beta:
                if verbose:
                    print(f"  converged (change {rec['change']:.4f}, "
                          f"compliance flat"
                          f"{', beta=%.1f' % self.beta if do_cont else ''})")
                break
        return rec

    # ------------------------------------------------------------------
    def physical_density(self):
        """The material density field actually in the model, shape (n_elem,).

        * projection=None       -> self.rho (sensitivity-filter scheme: the
          material map E(rho) uses the raw design rho directly; the filter smooths
          only the OC search direction, so the physical field IS self.rho —
          already smooth because the filtered gradient drives it that way).
        * projection="heaviside" -> rho_bar = Heaviside(H_s @ rho), the sharp
          near-0/1 projected field that E / objective / volume all see.
        (Returned as a copy / fresh array.)"""
        return self._rho_phys(self.rho).copy()

    def grayness(self):
        """Grayness of the physical density field: mean(4 rho_phys (1-rho_phys)).

        This is the standard "measure of non-discreteness" (Sigmund 2007): it is
        0 for a perfectly 0/1 field and 1 for an all-0.5 field, peaking on
        intermediate ("gray") densities. The Heaviside projection drives it down
        (sharper 0/1) as beta grows — the headline number for gate 2. Computed on
        the PHYSICAL field, so for projection=None it measures the raw rho."""
        rp = self._rho_phys(self.rho)
        return float(np.mean(4.0 * rp * (1.0 - rp)))

    def _hex_density(self):
        """Filtered density averaged onto the structured hex grid (nx,ny,nz)."""
        grid = self.scene.get("grid")
        hex_of = self.scene.get("hex_of_elem")
        if grid is None or hex_of is None:
            return None
        nx, ny, nz = grid
        rho_phys = self.physical_density()
        nhex = nx * ny * nz
        hx = np.zeros(nhex, np.float64)
        cnt = np.zeros(nhex, np.float64)
        np.add.at(hx, hex_of, rho_phys)
        np.add.at(cnt, hex_of, 1.0)
        return (hx / np.maximum(cnt, 1.0)).reshape(nx, ny, nz)

    def checkerboard_metric(self):
        """Checkerboard indicator: mean |rho - face-neighbour-average| / mean rho
        on the structured hex grid (the discrete-Laplacian / highest-frequency
        measure, Diaz & Sigmund 1995). A true checkerboard puts every cell
        opposite its 6 face neighbours, maximising this; a smooth field (even
        one with sharp but coherent member boundaries) keeps it low because each
        cell agrees with most neighbours. More discriminating than a plain
        edge-jump sum, which sharp member edges inflate regardless of
        checkerboarding.
        """
        cube = self._hex_density()
        if cube is None:
            return float("nan")
        # 6-neighbour average via shifted sums (replicate edges -> boundary cells
        # use only their in-domain neighbours, so the metric isn't biased high
        # at the box faces).
        nb_sum = np.zeros_like(cube)
        nb_cnt = np.zeros_like(cube)
        for ax in range(3):
            for s in (+1, -1):
                shifted = np.roll(cube, s, axis=ax)
                valid = np.ones_like(cube, bool)
                idx = [slice(None)] * 3
                idx[ax] = (0 if s == +1 else -1)
                valid[tuple(idx)] = False     # wrapped face is not a real neighbour
                nb_sum += np.where(valid, shifted, 0.0)
                nb_cnt += valid
        nb_avg = nb_sum / np.maximum(nb_cnt, 1.0)
        dev = np.abs(cube - nb_avg)
        mean_rho = float(cube.mean()) or 1.0
        return float(dev.mean()) / mean_rho


# ==========================================================================
# Plotting (lazy matplotlib import; PNG out)
# ==========================================================================
def save_density_png(opt, path, title="SIMP cantilever density"):
    """Render the optimised physical density as a 3D voxel-ish scatter +
    a mid-plane slice, save PNG. Uses the hex grouping so the picture is the
    structured design grid (not the raw tets)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = opt.scene["grid"]
    nx, ny, nz = grid
    hex_of = opt.scene["hex_of_elem"]
    rho_phys = opt.physical_density()
    nhex = nx * ny * nz
    hx = np.zeros(nhex, np.float64)
    cnt = np.zeros(nhex, np.float64)
    np.add.at(hx, hex_of, rho_phys)
    np.add.at(cnt, hex_of, 1.0)
    cube = (hx / np.maximum(cnt, 1.0)).reshape(nx, ny, nz)

    fig = plt.figure(figsize=(12, 4.5))

    # (1) z-averaged density map (the engineering "side view" of the cantilever)
    ax1 = fig.add_subplot(1, 3, 1)
    side = cube.mean(axis=2).T            # (ny, nx), y up
    im1 = ax1.imshow(side, origin="lower", cmap="gray_r", vmin=0, vmax=1,
                     aspect="auto", extent=[0, nx, 0, ny])
    ax1.set_title("density (z-averaged side view)")
    ax1.set_xlabel("x (elem)"); ax1.set_ylabel("y (elem)")
    fig.colorbar(im1, ax=ax1, fraction=0.046)

    # (2) mid-z slice
    ax2 = fig.add_subplot(1, 3, 2)
    mid = cube[:, :, nz // 2].T
    im2 = ax2.imshow(mid, origin="lower", cmap="gray_r", vmin=0, vmax=1,
                     aspect="auto", extent=[0, nx, 0, ny])
    ax2.set_title(f"mid-z slice (k={nz//2})")
    ax2.set_xlabel("x (elem)"); ax2.set_ylabel("y (elem)")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    # (3) 3D solid voxels above a threshold
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    filled = cube > 0.5
    if filled.any():
        colors = np.empty(filled.shape + (4,), dtype=float)
        norm = cube
        colors[..., 0] = 0.2; colors[..., 1] = 0.3; colors[..., 2] = 0.7
        colors[..., 3] = np.clip(norm, 0.3, 1.0)
        ax3.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.1))
    ax3.set_title("solid voxels (rho>0.5)")
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")
    try:
        ax3.set_box_aspect((nx, ny, nz))
    except Exception:
        pass

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
