"""Geometric multigrid for the cell-centred, pure-Neumann pressure Poisson.

The fractional-step projection of an incompressible flow on a MAC grid needs,
once per step, the solution of

    div( grad p ) = (rho/dt) div u*          in  Omega = [0,Lx]x[0,Ly]
    dp/dn = 0                                on  dOmega        (all walls)

discretised with a standard cell-centred finite-volume 5-point Laplacian.  For
an enclosed domain every boundary face is a no-penetration wall, so the
operator is **pure Neumann**: it is singular with a one-dimensional null space
(the constant), and the right-hand side must be compatible (zero mean).  Both
facts are handled explicitly here (the classic lid-driven-cavity multigrid
pitfall):

  * the RHS is projected to zero mean before solving, and the restricted
    residual is re-projected to zero mean on every coarse level (round-off
    drift control);
  * the coarsest grid is *not* solved by a singular direct inverse but by many
    smoothing sweeps followed by mean removal;
  * the returned pressure has its mean removed to fix the gauge.

Independent implementation from public-domain multigrid theory:
  - Brandt, "Multi-level adaptive solutions to boundary-value problems",
    Math. Comp. 31 (1977);
  - Trottenberg, Oosterlee & Schueller, *Multigrid* (2001), Ch. 2-3
    (cell-centred coarsening, full-weighting restriction, bilinear
    prolongation, red-black Gauss-Seidel smoother);
  - the singular-Neumann compatibility treatment is textbook (project out the
    constant null space each cycle).
  # provenance: see register (CFD core)

Precision: fp64 throughout.  This is a verification-grade solver; the pressure
Poisson is the accuracy-critical part of a projection method, and fp64 lets the
manufactured-solution test separate discretisation error (O(h^2)) from the
algebraic residual cleanly.  An fp32 production variant is a later optimisation.

Differentiability note (stream E): the per-cell kernels do no host round-trips
and branch only on *static* grid position, never on data.  The outer
"iterate V-cycles until the residual drops" loop is a host-side convergence
check and is deliberately NOT meant to be taped through: differentiating an
iterative Poisson solve is done by the adjoint-at-convergence (implicit
function theorem), not by unrolling the smoother.
"""

import math

import numpy as np
import warp as wp


# --------------------------------------------------------------------------
# Warp kernels (fp64).  All operate on 2-D cell-centred arrays of shape (n,n).
# Neumann walls: a neighbour that would fall outside the grid simply drops out
# of the 5-point stencil and the diagonal count shrinks (2 at corners, 3 on
# edges, 4 in the interior) -- this *is* the zero-flux boundary condition.
# --------------------------------------------------------------------------


@wp.kernel
def _smooth_rb(p: wp.array2d(dtype=wp.float64),
               b: wp.array2d(dtype=wp.float64),
               h2: wp.float64, nx: int, ny: int, color: int):
    i, j = wp.tid()
    if (i + j) % 2 != color:
        return
    s = wp.float64(0.0)
    d = wp.float64(0.0)
    one = wp.float64(1.0)
    if i > 0:
        s = s + p[i - 1, j]
        d = d + one
    if i < nx - 1:
        s = s + p[i + 1, j]
        d = d + one
    if j > 0:
        s = s + p[i, j - 1]
        d = d + one
    if j < ny - 1:
        s = s + p[i, j + 1]
        d = d + one
    # (s - d*p)/h2 = b  ->  p = (s - b*h2) / d
    p[i, j] = (s - b[i, j] * h2) / d


@wp.kernel
def _residual(r: wp.array2d(dtype=wp.float64),
              p: wp.array2d(dtype=wp.float64),
              b: wp.array2d(dtype=wp.float64),
              inv_h2: wp.float64, nx: int, ny: int):
    i, j = wp.tid()
    s = wp.float64(0.0)
    d = wp.float64(0.0)
    one = wp.float64(1.0)
    if i > 0:
        s = s + p[i - 1, j]
        d = d + one
    if i < nx - 1:
        s = s + p[i + 1, j]
        d = d + one
    if j > 0:
        s = s + p[i, j - 1]
        d = d + one
    if j < ny - 1:
        s = s + p[i, j + 1]
        d = d + one
    lp = (s - d * p[i, j]) * inv_h2
    r[i, j] = b[i, j] - lp


@wp.kernel
def _restrict(rc: wp.array2d(dtype=wp.float64),
              rf: wp.array2d(dtype=wp.float64)):
    # full-weighting restriction for 2:1 cell-centred coarsening = average of
    # the four fine cells covering one coarse cell.
    I, J = wp.tid()
    q = wp.float64(0.25)
    rc[I, J] = q * (rf[2 * I, 2 * J] + rf[2 * I + 1, 2 * J]
                    + rf[2 * I, 2 * J + 1] + rf[2 * I + 1, 2 * J + 1])


@wp.kernel
def _prolong_add(pf: wp.array2d(dtype=wp.float64),
                 ec: wp.array2d(dtype=wp.float64),
                 ncx: int, ncy: int):
    # bilinear prolongation for cell-centred grids: a fine cell sits 1/4 of a
    # coarse spacing from its parent centre, giving tensor-product weights
    # (9,3,3,1)/16 over {parent, x-neighbour, y-neighbour, diagonal}.  Indices
    # are clamped at the boundary (consistent with the Neumann/constant
    # extension).  Adds the coarse-grid correction onto the fine solution.
    i, j = wp.tid()
    Ic = i // 2
    Jc = j // 2
    sx = int(-1)
    if i % 2 == 1:
        sx = int(1)
    sy = int(-1)
    if j % 2 == 1:
        sy = int(1)
    In = Ic + sx
    if In < 0:
        In = 0
    if In > ncx - 1:
        In = ncx - 1
    Jn = Jc + sy
    if Jn < 0:
        Jn = 0
    if Jn > ncy - 1:
        Jn = ncy - 1
    w9 = wp.float64(9.0)
    w3 = wp.float64(3.0)
    w1 = wp.float64(1.0)
    w16 = wp.float64(16.0)
    val = (w9 * ec[Ic, Jc] + w3 * ec[In, Jc]
           + w3 * ec[Ic, Jn] + w1 * ec[In, Jn]) / w16
    pf[i, j] = pf[i, j] + val


# --------------------------------------------------------------------------
# Deterministic fixed-order reductions.  These replace float-atomic
# accumulation so the residual norm and the gauge mean are bit-reproducible
# on the GPU: an atomic_add into one cell sums in a hardware-dependent order,
# and fp64 non-associativity then drifts the last bits -- enough at n=16 to
# change the outer (BiCGStab) iteration count and break GPU<->GPU bitwise
# parity (platform report, case 4b, n=16: dp rel ~1e-6).
#
# Each output element sums a fixed slice in a fixed ascending order with NO
# atomics (the same atomic-free discipline as the DEM contact reduction):
# (n,n,n) --redk--> (n,n) --redj--> (n,) --redi--> scalar.  The longest
# dependent add-chain is ~n per stage (not n^3), so CPU<->GPU FMA/rounding
# differences stay well under the 1e-12 parity bar, while same-device runs
# are bit-identical.  The per-size scratch (_red2/_red1) is owned by the
# solver instance, so -- exactly like the reused level buffers -- one
# instance serves one thread at a time (not re-entrant).
# --------------------------------------------------------------------------


@wp.kernel
def _redk_sum_3d(a: wp.array3d(dtype=wp.float64),
                 out: wp.array2d(dtype=wp.float64), nk: int):
    i, j = wp.tid()
    s = wp.float64(0.0)
    for k in range(nk):
        s = s + a[i, j, k]
    out[i, j] = s


@wp.kernel
def _redk_sq_3d(a: wp.array3d(dtype=wp.float64),
                out: wp.array2d(dtype=wp.float64), nk: int):
    i, j = wp.tid()
    s = wp.float64(0.0)
    for k in range(nk):
        v = a[i, j, k]
        s = s + v * v
    out[i, j] = s


@wp.kernel
def _redj_sum_2d(a: wp.array2d(dtype=wp.float64),
                 out: wp.array(dtype=wp.float64), nj: int):
    i = wp.tid()
    s = wp.float64(0.0)
    for j in range(nj):
        s = s + a[i, j]
    out[i] = s


@wp.kernel
def _redj_sq_2d(a: wp.array2d(dtype=wp.float64),
                out: wp.array(dtype=wp.float64), nj: int):
    i = wp.tid()
    s = wp.float64(0.0)
    for j in range(nj):
        v = a[i, j]
        s = s + v * v
    out[i] = s


@wp.kernel
def _redi_1d(a: wp.array(dtype=wp.float64),
             out: wp.array(dtype=wp.float64), ni: int):
    # single thread: fixed-order final sum of the (n,) partials
    s = wp.float64(0.0)
    for m in range(ni):
        s = s + a[m]
    out[0] = s


@wp.kernel
def _sub_scalar(a: wp.array2d(dtype=wp.float64), val: wp.float64):
    i, j = wp.tid()
    a[i, j] = a[i, j] - val


class PoissonGMG2D:
    """V-cycle multigrid for the cell-centred pure-Neumann Poisson on a square.

    Parameters
    ----------
    n : int
        Cells per side (square grid).  Must be a power of two so the hierarchy
        coarsens cleanly down to 2x2.
    h : float
        Fine-grid spacing (domain side length / n).
    device : str
        Warp device ("cpu" or "cuda").
    nu1, nu2 : int
        Pre- and post-smoothing red-black Gauss-Seidel sweeps per level.
    n_coarse : int
        Smoothing sweeps on the 2x2 coarsest grid.

    Notes
    -----
    The level hierarchy is allocated once and reused across ``solve`` calls so
    that a projection method can call it every step without reallocating.
    """

    def __init__(self, n, h, device="cpu", nu1=2, nu2=2, n_coarse=40):
        if n < 2 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 2, got {n}")
        wp.init()
        self.n = int(n)
        self.h = float(h)
        self.device = device
        self.nu1 = int(nu1)
        self.nu2 = int(nu2)
        self.n_coarse = int(n_coarse)

        # build sizes n, n/2, ..., 2
        sizes = []
        s = self.n
        while s >= 2:
            sizes.append(s)
            if s == 2:
                break
            s //= 2
        self.sizes = sizes
        self.nlevels = len(sizes)

        self.levels = []
        for lvl, sz in enumerate(sizes):
            h_l = self.h * float(1 << lvl)      # spacing doubles each level
            self.levels.append({
                "n": sz,
                "h2": h_l * h_l,
                "inv_h2": 1.0 / (h_l * h_l),
                "p": wp.zeros((sz, sz), dtype=wp.float64, device=device),
                "b": wp.zeros((sz, sz), dtype=wp.float64, device=device),
                "r": wp.zeros((sz, sz), dtype=wp.float64, device=device),
            })
        self._acc = wp.zeros(1, dtype=wp.float64, device=device)
        # per-size scratch for the deterministic reduction (row partials)
        self._red1 = {sz: wp.zeros(sz, dtype=wp.float64, device=device)
                      for sz in self.sizes}

    # -- reductions (deterministic fixed-order; GPU bit-reproducible) ------
    def _det_sum(self, arr2d, n, square):
        r1 = self._red1[n]
        kern = _redj_sq_2d if square else _redj_sum_2d
        wp.launch(kern, dim=n, inputs=[arr2d, r1, n], device=self.device)
        wp.launch(_redi_1d, dim=1, inputs=[r1, self._acc, n],
                  device=self.device)
        return float(self._acc.numpy()[0])

    def _mean(self, arr2d, n):
        return self._det_sum(arr2d, n, False) / float(n * n)

    def _zero_mean(self, arr2d, n):
        m = self._mean(arr2d, n)
        wp.launch(_sub_scalar, dim=(n, n), inputs=[arr2d, wp.float64(m)],
                  device=self.device)

    def _l2(self, arr2d, n):
        return math.sqrt(self._det_sum(arr2d, n, True))

    # -- per-level ops ----------------------------------------------------
    def _smooth(self, lvl, sweeps):
        L = self.levels[lvl]
        n = L["n"]
        for _ in range(sweeps):
            wp.launch(_smooth_rb, dim=(n, n),
                      inputs=[L["p"], L["b"], wp.float64(L["h2"]), n, n, 0],
                      device=self.device)
            wp.launch(_smooth_rb, dim=(n, n),
                      inputs=[L["p"], L["b"], wp.float64(L["h2"]), n, n, 1],
                      device=self.device)

    def _compute_residual(self, lvl):
        L = self.levels[lvl]
        n = L["n"]
        wp.launch(_residual, dim=(n, n),
                  inputs=[L["r"], L["p"], L["b"], wp.float64(L["inv_h2"]), n, n],
                  device=self.device)

    def _vcycle(self, lvl):
        L = self.levels[lvl]
        if lvl == self.nlevels - 1:
            # coarsest grid: smooth heavily, then fix the constant null space
            self._smooth(lvl, self.n_coarse)
            self._zero_mean(L["p"], L["n"])
            return
        self._smooth(lvl, self.nu1)
        self._compute_residual(lvl)
        Lc = self.levels[lvl + 1]
        nc = Lc["n"]
        wp.launch(_restrict, dim=(nc, nc), inputs=[Lc["b"], L["r"]],
                  device=self.device)
        self._zero_mean(Lc["b"], nc)        # keep coarse RHS compatible
        Lc["p"].zero_()
        self._vcycle(lvl + 1)
        wp.launch(_prolong_add, dim=(L["n"], L["n"]),
                  inputs=[L["p"], Lc["p"], nc, nc], device=self.device)
        self._smooth(lvl, self.nu2)

    # -- public solve -----------------------------------------------------
    def solve(self, b, p0=None, tol=1e-10, max_cycles=50, enforce_compat=True):
        """Solve ``lap(p) = b`` (pure Neumann) and return ``(p, info)``.

        Parameters
        ----------
        b : wp.array (n,n) fp64
            Right-hand side at cell centres.
        p0 : wp.array (n,n) fp64, optional
            Initial guess (defaults to zero).
        tol : float
            Convergence threshold on ||residual|| / ||b||.
        max_cycles : int
            Maximum V-cycles.
        enforce_compat : bool
            Project the RHS to zero mean before solving (required for the
            singular pure-Neumann system to be solvable).

        Returns
        -------
        p : wp.array (n,n) fp64
            Solution with its mean removed (gauge fixed).  This is the solver's
            own internal buffer -- copy it if you need to keep it across the
            next ``solve``.
        info : dict
            ``cycles``, ``rel_residual``, ``converged`` (bool), ``history``.
        """
        L0 = self.levels[0]
        n = self.n
        wp.copy(L0["b"], b)
        if enforce_compat:
            self._zero_mean(L0["b"], n)
        if p0 is not None:
            wp.copy(L0["p"], p0)
        else:
            L0["p"].zero_()

        b_norm = self._l2(L0["b"], n)
        if b_norm == 0.0:
            L0["p"].zero_()
            return L0["p"], {"cycles": 0, "rel_residual": 0.0,
                             "converged": True, "history": []}

        history = []
        converged = False
        for _ in range(max_cycles):
            self._vcycle(0)
            self._compute_residual(0)
            rel = self._l2(L0["r"], n) / b_norm
            history.append(rel)
            if rel < tol:
                converged = True
                break

        self._zero_mean(L0["p"], n)         # fix the gauge
        info = {"cycles": len(history),
                "rel_residual": history[-1] if history else 0.0,
                "converged": converged,
                "history": history}
        return L0["p"], info


# ==========================================================================
# 3-D extension (sprint-3): identical algorithm on the 7-point Laplacian.
# Cell-centred transfer operators: full-weighting restriction = average of
# the 8 fine cells under a coarse cell; trilinear prolongation = tensor
# product of the 1-D (3/4, 1/4) cell-centred weights -> (27,9,3,1)/64 over
# {parent, 3 face-, 3 edge-, 1 corner-neighbour}.  The pure-Neumann null
# space is handled exactly as in 2-D (zero-mean RHS per level, smoothed
# coarsest grid, gauge fixed by mean removal).
# ==========================================================================


@wp.kernel
def _smooth_rb_3d(p: wp.array3d(dtype=wp.float64),
                  b: wp.array3d(dtype=wp.float64),
                  h2: wp.float64, n: int, color: int):
    i, j, k = wp.tid()
    if (i + j + k) % 2 != color:
        return
    s = wp.float64(0.0)
    d = wp.float64(0.0)
    one = wp.float64(1.0)
    if i > 0:
        s = s + p[i - 1, j, k]
        d = d + one
    if i < n - 1:
        s = s + p[i + 1, j, k]
        d = d + one
    if j > 0:
        s = s + p[i, j - 1, k]
        d = d + one
    if j < n - 1:
        s = s + p[i, j + 1, k]
        d = d + one
    if k > 0:
        s = s + p[i, j, k - 1]
        d = d + one
    if k < n - 1:
        s = s + p[i, j, k + 1]
        d = d + one
    p[i, j, k] = (s - b[i, j, k] * h2) / d


@wp.kernel
def _residual_3d(r: wp.array3d(dtype=wp.float64),
                 p: wp.array3d(dtype=wp.float64),
                 b: wp.array3d(dtype=wp.float64),
                 inv_h2: wp.float64, n: int):
    i, j, k = wp.tid()
    s = wp.float64(0.0)
    d = wp.float64(0.0)
    one = wp.float64(1.0)
    if i > 0:
        s = s + p[i - 1, j, k]
        d = d + one
    if i < n - 1:
        s = s + p[i + 1, j, k]
        d = d + one
    if j > 0:
        s = s + p[i, j - 1, k]
        d = d + one
    if j < n - 1:
        s = s + p[i, j + 1, k]
        d = d + one
    if k > 0:
        s = s + p[i, j, k - 1]
        d = d + one
    if k < n - 1:
        s = s + p[i, j, k + 1]
        d = d + one
    lp = (s - d * p[i, j, k]) * inv_h2
    r[i, j, k] = b[i, j, k] - lp


@wp.kernel
def _restrict_3d(rc: wp.array3d(dtype=wp.float64),
                 rf: wp.array3d(dtype=wp.float64)):
    I, J, K = wp.tid()
    q = wp.float64(0.125)
    rc[I, J, K] = q * (
        rf[2 * I, 2 * J, 2 * K] + rf[2 * I + 1, 2 * J, 2 * K]
        + rf[2 * I, 2 * J + 1, 2 * K] + rf[2 * I + 1, 2 * J + 1, 2 * K]
        + rf[2 * I, 2 * J, 2 * K + 1] + rf[2 * I + 1, 2 * J, 2 * K + 1]
        + rf[2 * I, 2 * J + 1, 2 * K + 1]
        + rf[2 * I + 1, 2 * J + 1, 2 * K + 1])


@wp.kernel
def _prolong_add_3d(pf: wp.array3d(dtype=wp.float64),
                    ec: wp.array3d(dtype=wp.float64),
                    nc: int):
    # trilinear cell-centred prolongation: tensor product of the 1-D
    # (3/4, 1/4) weights; neighbour indices clamped at the boundary
    # (constant extension, consistent with Neumann).
    i, j, k = wp.tid()
    Ic = i // 2
    Jc = j // 2
    Kc = k // 2
    sx = int(-1)
    if i % 2 == 1:
        sx = int(1)
    sy = int(-1)
    if j % 2 == 1:
        sy = int(1)
    sz = int(-1)
    if k % 2 == 1:
        sz = int(1)
    In = Ic + sx
    if In < 0:
        In = 0
    if In > nc - 1:
        In = nc - 1
    Jn = Jc + sy
    if Jn < 0:
        Jn = 0
    if Jn > nc - 1:
        Jn = nc - 1
    Kn = Kc + sz
    if Kn < 0:
        Kn = 0
    if Kn > nc - 1:
        Kn = nc - 1
    w27 = wp.float64(27.0)
    w9 = wp.float64(9.0)
    w3 = wp.float64(3.0)
    w1 = wp.float64(1.0)
    w64 = wp.float64(64.0)
    val = (w27 * ec[Ic, Jc, Kc]
           + w9 * (ec[In, Jc, Kc] + ec[Ic, Jn, Kc] + ec[Ic, Jc, Kn])
           + w3 * (ec[In, Jn, Kc] + ec[In, Jc, Kn] + ec[Ic, Jn, Kn])
           + w1 * ec[In, Jn, Kn]) / w64
    pf[i, j, k] = pf[i, j, k] + val


@wp.kernel
def _sub_scalar_3d(a: wp.array3d(dtype=wp.float64), val: wp.float64):
    i, j, k = wp.tid()
    a[i, j, k] = a[i, j, k] - val


# --------------------------------------------------------------------------
# Variable-coefficient kernels (sprint-3 rung #3a): div( c grad p ) = b with
# a smooth positive cell-centred coefficient field c (the fluid fraction
# eps in the two-phase projection).  Coefficients live on FACES (harmonic
# mean of the two adjacent cells); wall faces simply carry c_f = 0, which
# IS the zero-flux Neumann condition -- so the kernels need no positional
# branches at all.  Coarse levels rediscretise on 8-cell-averaged
# coefficients (adequate for smooth fields like porosity; strongly
# discontinuous coefficients would need operator-induced coarsening).
# --------------------------------------------------------------------------


@wp.kernel
def _faces_x_harmonic(c: wp.array3d(dtype=wp.float64),
                      cx: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()              # cx shape (n+1, n, n)
    if i == 0 or i == n:
        cx[i, j, k] = wp.float64(0.0)
        return
    a = c[i - 1, j, k]
    b = c[i, j, k]
    cx[i, j, k] = wp.float64(2.0) * a * b / (a + b)


@wp.kernel
def _faces_y_harmonic(c: wp.array3d(dtype=wp.float64),
                      cy: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()              # cy shape (n, n+1, n)
    if j == 0 or j == n:
        cy[i, j, k] = wp.float64(0.0)
        return
    a = c[i, j - 1, k]
    b = c[i, j, k]
    cy[i, j, k] = wp.float64(2.0) * a * b / (a + b)


@wp.kernel
def _faces_z_harmonic(c: wp.array3d(dtype=wp.float64),
                      cz: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()              # cz shape (n, n, n+1)
    if k == 0 or k == n:
        cz[i, j, k] = wp.float64(0.0)
        return
    a = c[i, j, k - 1]
    b = c[i, j, k]
    cz[i, j, k] = wp.float64(2.0) * a * b / (a + b)


@wp.kernel
def _faces_y_top_dirichlet(c: wp.array3d(dtype=wp.float64),
                           cy: wp.array3d(dtype=wp.float64), n: int):
    # outlet face j = n carries p = 0 (Dirichlet) at the face centre,
    # half a cell from the last centre: flux = c*(0 - p)/(h/2), i.e. an
    # effective face coefficient of 2*c.  With the smoother/residual
    # structure "absent neighbour adds no s-term but stays in the
    # diagonal", a nonzero outlet coefficient realises the Dirichlet
    # condition with NO kernel changes.
    i, k = wp.tid()
    cy[i, n, k] = wp.float64(2.0) * c[i, n - 1, k]


@wp.kernel
def _restrict_coeff_3d(cc: wp.array3d(dtype=wp.float64),
                       cf: wp.array3d(dtype=wp.float64)):
    I, J, K = wp.tid()
    q = wp.float64(0.125)
    cc[I, J, K] = q * (
        cf[2 * I, 2 * J, 2 * K] + cf[2 * I + 1, 2 * J, 2 * K]
        + cf[2 * I, 2 * J + 1, 2 * K] + cf[2 * I + 1, 2 * J + 1, 2 * K]
        + cf[2 * I, 2 * J, 2 * K + 1] + cf[2 * I + 1, 2 * J, 2 * K + 1]
        + cf[2 * I, 2 * J + 1, 2 * K + 1]
        + cf[2 * I + 1, 2 * J + 1, 2 * K + 1])


@wp.kernel
def _smooth_rb_var3d(p: wp.array3d(dtype=wp.float64),
                     b: wp.array3d(dtype=wp.float64),
                     cx: wp.array3d(dtype=wp.float64),
                     cy: wp.array3d(dtype=wp.float64),
                     cz: wp.array3d(dtype=wp.float64),
                     h2: wp.float64, n: int, color: int):
    i, j, k = wp.tid()
    if (i + j + k) % 2 != color:
        return
    cw = cx[i, j, k]
    ce = cx[i + 1, j, k]
    cs = cy[i, j, k]
    cn = cy[i, j + 1, k]
    cb = cz[i, j, k]
    ct = cz[i, j, k + 1]
    s = wp.float64(0.0)
    if i > 0:
        s = s + cw * p[i - 1, j, k]
    if i < n - 1:
        s = s + ce * p[i + 1, j, k]
    if j > 0:
        s = s + cs * p[i, j - 1, k]
    if j < n - 1:
        s = s + cn * p[i, j + 1, k]
    if k > 0:
        s = s + cb * p[i, j, k - 1]
    if k < n - 1:
        s = s + ct * p[i, j, k + 1]
    d = cw + ce + cs + cn + cb + ct
    p[i, j, k] = (s - b[i, j, k] * h2) / d


@wp.kernel
def _residual_var3d(r: wp.array3d(dtype=wp.float64),
                    p: wp.array3d(dtype=wp.float64),
                    b: wp.array3d(dtype=wp.float64),
                    cx: wp.array3d(dtype=wp.float64),
                    cy: wp.array3d(dtype=wp.float64),
                    cz: wp.array3d(dtype=wp.float64),
                    inv_h2: wp.float64, n: int):
    i, j, k = wp.tid()
    cw = cx[i, j, k]
    ce = cx[i + 1, j, k]
    cs = cy[i, j, k]
    cn = cy[i, j + 1, k]
    cb = cz[i, j, k]
    ct = cz[i, j, k + 1]
    s = wp.float64(0.0)
    if i > 0:
        s = s + cw * p[i - 1, j, k]
    if i < n - 1:
        s = s + ce * p[i + 1, j, k]
    if j > 0:
        s = s + cs * p[i, j - 1, k]
    if j < n - 1:
        s = s + cn * p[i, j + 1, k]
    if k > 0:
        s = s + cb * p[i, j, k - 1]
    if k < n - 1:
        s = s + ct * p[i, j, k + 1]
    d = cw + ce + cs + cn + cb + ct
    lp = (s - d * p[i, j, k]) * inv_h2
    r[i, j, k] = b[i, j, k] - lp


class PoissonGMG3D:
    """V-cycle multigrid for the cell-centred pure-Neumann Poisson on a cube.

    Same algorithm and API as :class:`PoissonGMG2D`, on the 7-point
    Laplacian with 3-D cell-centred transfer operators.  ``n`` is the cell
    count per side (power of two), ``h`` the fine-grid spacing.
    """

    def __init__(self, n, h, device="cpu", nu1=2, nu2=2, n_coarse=40):
        if n < 2 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 2, got {n}")
        wp.init()
        self.n = int(n)
        self.h = float(h)
        self.device = device
        self.nu1 = int(nu1)
        self.nu2 = int(nu2)
        self.n_coarse = int(n_coarse)

        sizes = []
        s = self.n
        while s >= 2:
            sizes.append(s)
            if s == 2:
                break
            s //= 2
        self.sizes = sizes
        self.nlevels = len(sizes)

        self.levels = []
        for lvl, sz in enumerate(sizes):
            h_l = self.h * float(1 << lvl)
            self.levels.append({
                "n": sz,
                "h2": h_l * h_l,
                "inv_h2": 1.0 / (h_l * h_l),
                "p": wp.zeros((sz, sz, sz), dtype=wp.float64, device=device),
                "b": wp.zeros((sz, sz, sz), dtype=wp.float64, device=device),
                "r": wp.zeros((sz, sz, sz), dtype=wp.float64, device=device),
            })
        self._acc = wp.zeros(1, dtype=wp.float64, device=device)
        # per-size scratch for the deterministic reduction (slab/row partials)
        self._red2 = {sz: wp.zeros((sz, sz), dtype=wp.float64, device=device)
                      for sz in self.sizes}
        self._red1 = {sz: wp.zeros(sz, dtype=wp.float64, device=device)
                      for sz in self.sizes}

    # -- reductions (deterministic fixed-order; GPU bit-reproducible) ------
    def _det_sum(self, arr, n, square):
        r2 = self._red2[n]
        r1 = self._red1[n]
        kern = _redk_sq_3d if square else _redk_sum_3d
        wp.launch(kern, dim=(n, n), inputs=[arr, r2, n], device=self.device)
        wp.launch(_redj_sum_2d, dim=n, inputs=[r2, r1, n], device=self.device)
        wp.launch(_redi_1d, dim=1, inputs=[r1, self._acc, n],
                  device=self.device)
        return float(self._acc.numpy()[0])

    def _mean(self, arr, n):
        return self._det_sum(arr, n, False) / float(n ** 3)

    def _zero_mean(self, arr, n):
        m = self._mean(arr, n)
        wp.launch(_sub_scalar_3d, dim=(n, n, n),
                  inputs=[arr, wp.float64(m)], device=self.device)

    def _l2(self, arr, n):
        return math.sqrt(self._det_sum(arr, n, True))

    # -- per-level ops ----------------------------------------------------
    def _smooth(self, lvl, sweeps):
        L = self.levels[lvl]
        n = L["n"]
        for _ in range(sweeps):
            wp.launch(_smooth_rb_3d, dim=(n, n, n),
                      inputs=[L["p"], L["b"], wp.float64(L["h2"]), n, 0],
                      device=self.device)
            wp.launch(_smooth_rb_3d, dim=(n, n, n),
                      inputs=[L["p"], L["b"], wp.float64(L["h2"]), n, 1],
                      device=self.device)

    def _compute_residual(self, lvl):
        L = self.levels[lvl]
        n = L["n"]
        wp.launch(_residual_3d, dim=(n, n, n),
                  inputs=[L["r"], L["p"], L["b"],
                          wp.float64(L["inv_h2"]), n],
                  device=self.device)

    def _vcycle(self, lvl):
        L = self.levels[lvl]
        if lvl == self.nlevels - 1:
            self._smooth(lvl, self.n_coarse)
            self._zero_mean(L["p"], L["n"])
            return
        self._smooth(lvl, self.nu1)
        self._compute_residual(lvl)
        Lc = self.levels[lvl + 1]
        nc = Lc["n"]
        wp.launch(_restrict_3d, dim=(nc, nc, nc), inputs=[Lc["b"], L["r"]],
                  device=self.device)
        self._zero_mean(Lc["b"], nc)
        Lc["p"].zero_()
        self._vcycle(lvl + 1)
        wp.launch(_prolong_add_3d, dim=(L["n"], L["n"], L["n"]),
                  inputs=[L["p"], Lc["p"], nc], device=self.device)
        self._smooth(lvl, self.nu2)

    # -- public solve -----------------------------------------------------
    def solve(self, b, p0=None, tol=1e-10, max_cycles=50,
              enforce_compat=True):
        """Solve ``lap(p) = b`` (pure Neumann) on the cube; same contract
        as :meth:`PoissonGMG2D.solve` (returns the solver's own buffer)."""
        L0 = self.levels[0]
        n = self.n
        wp.copy(L0["b"], b)
        if enforce_compat:
            self._zero_mean(L0["b"], n)
        if p0 is not None:
            wp.copy(L0["p"], p0)
        else:
            L0["p"].zero_()

        b_norm = self._l2(L0["b"], n)
        if b_norm == 0.0:
            L0["p"].zero_()
            return L0["p"], {"cycles": 0, "rel_residual": 0.0,
                             "converged": True, "history": []}

        history = []
        converged = False
        for _ in range(max_cycles):
            self._vcycle(0)
            self._compute_residual(0)
            rel = self._l2(L0["r"], n) / b_norm
            history.append(rel)
            if rel < tol:
                converged = True
                break

        self._zero_mean(L0["p"], n)
        info = {"cycles": len(history),
                "rel_residual": history[-1] if history else 0.0,
                "converged": converged,
                "history": history}
        return L0["p"], info


# (PoissonGMGVar3D below also supports an open-outlet variant; the gauge
# steps inside its V-cycle are guarded by ``top_open``.)


class PoissonGMGVar3D:
    """V-cycle multigrid for  div( c grad p ) = b  (pure Neumann) on a cube.

    The variable-coefficient generalisation of :class:`PoissonGMG3D` for
    the two-phase projection, where c is the (smooth, positive) fluid
    fraction field.  Face coefficients are harmonic means of the adjacent
    cells; wall faces carry c_f = 0, which realises the zero-flux boundary
    without positional branches.  Coarse levels rediscretise on 8-cell
    averaged coefficients -- adequate for smooth fields like porosity
    (documented limit: strongly discontinuous c would need
    operator-induced coarsening).

    Call :meth:`set_coefficients` whenever c changes (cheap, all-device),
    then :meth:`solve` with the same contract as the constant-coefficient
    solvers.

    ``top_open=True`` switches the y = 1 face from zero-flux to a p = 0
    Dirichlet outlet (fluidised-bed configuration).  The operator is then
    non-singular: no compatibility projection and no gauge fixing.
    """

    def __init__(self, n, h, device="cpu", nu1=2, nu2=2, n_coarse=40,
                 top_open=False):
        if n < 2 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 2, got {n}")
        wp.init()
        self.n = int(n)
        self.h = float(h)
        self.device = device
        self.nu1 = int(nu1)
        self.nu2 = int(nu2)
        self.n_coarse = int(n_coarse)
        self.top_open = bool(top_open)

        sizes = []
        s = self.n
        while s >= 2:
            sizes.append(s)
            if s == 2:
                break
            s //= 2
        self.sizes = sizes
        self.nlevels = len(sizes)

        self.levels = []
        for lvl, sz in enumerate(sizes):
            h_l = self.h * float(1 << lvl)
            z = lambda shp: wp.zeros(shp, dtype=wp.float64, device=device)
            self.levels.append({
                "n": sz,
                "h2": h_l * h_l,
                "inv_h2": 1.0 / (h_l * h_l),
                "p": z((sz, sz, sz)),
                "b": z((sz, sz, sz)),
                "r": z((sz, sz, sz)),
                "c": z((sz, sz, sz)),
                "cx": z((sz + 1, sz, sz)),
                "cy": z((sz, sz + 1, sz)),
                "cz": z((sz, sz, sz + 1)),
            })
        self._acc = wp.zeros(1, dtype=wp.float64, device=device)
        # per-size scratch for the deterministic reduction (slab/row partials)
        self._red2 = {sz: wp.zeros((sz, sz), dtype=wp.float64, device=device)
                      for sz in self.sizes}
        self._red1 = {sz: wp.zeros(sz, dtype=wp.float64, device=device)
                      for sz in self.sizes}
        self._coeff_set = False

    # -- coefficient hierarchy (all device) --------------------------------
    def set_coefficients(self, c):
        """Load the cell-centred coefficient field (wp.array3d (n,n,n),
        fp64, c > 0) and rebuild the face/coarse hierarchy."""
        wp.copy(self.levels[0]["c"], c)
        for lvl in range(self.nlevels):
            L = self.levels[lvl]
            n = L["n"]
            if lvl > 0:
                wp.launch(_restrict_coeff_3d, dim=(n, n, n),
                          inputs=[L["c"], self.levels[lvl - 1]["c"]],
                          device=self.device)
            wp.launch(_faces_x_harmonic, dim=(n + 1, n, n),
                      inputs=[L["c"], L["cx"], n], device=self.device)
            wp.launch(_faces_y_harmonic, dim=(n, n + 1, n),
                      inputs=[L["c"], L["cy"], n], device=self.device)
            wp.launch(_faces_z_harmonic, dim=(n, n, n + 1),
                      inputs=[L["c"], L["cz"], n], device=self.device)
            if self.top_open:
                wp.launch(_faces_y_top_dirichlet, dim=(n, n),
                          inputs=[L["c"], L["cy"], n], device=self.device)
        self._coeff_set = True

    # -- reductions (shared shapes with the constant solver) ---------------
    def _det_sum(self, arr, n, square):
        r2 = self._red2[n]
        r1 = self._red1[n]
        kern = _redk_sq_3d if square else _redk_sum_3d
        wp.launch(kern, dim=(n, n), inputs=[arr, r2, n], device=self.device)
        wp.launch(_redj_sum_2d, dim=n, inputs=[r2, r1, n], device=self.device)
        wp.launch(_redi_1d, dim=1, inputs=[r1, self._acc, n],
                  device=self.device)
        return float(self._acc.numpy()[0])

    def _mean(self, arr, n):
        return self._det_sum(arr, n, False) / float(n ** 3)

    def _zero_mean(self, arr, n):
        m = self._mean(arr, n)
        wp.launch(_sub_scalar_3d, dim=(n, n, n),
                  inputs=[arr, wp.float64(m)], device=self.device)

    def _l2(self, arr, n):
        return math.sqrt(self._det_sum(arr, n, True))

    # -- per-level ops ------------------------------------------------------
    def _smooth(self, lvl, sweeps):
        L = self.levels[lvl]
        n = L["n"]
        for _ in range(sweeps):
            for color in (0, 1):
                wp.launch(_smooth_rb_var3d, dim=(n, n, n),
                          inputs=[L["p"], L["b"], L["cx"], L["cy"], L["cz"],
                                  wp.float64(L["h2"]), n, color],
                          device=self.device)

    def _compute_residual(self, lvl):
        L = self.levels[lvl]
        n = L["n"]
        wp.launch(_residual_var3d, dim=(n, n, n),
                  inputs=[L["r"], L["p"], L["b"], L["cx"], L["cy"], L["cz"],
                          wp.float64(L["inv_h2"]), n],
                  device=self.device)

    def _vcycle(self, lvl):
        L = self.levels[lvl]
        if lvl == self.nlevels - 1:
            self._smooth(lvl, self.n_coarse)
            if not self.top_open:
                self._zero_mean(L["p"], L["n"])
            return
        self._smooth(lvl, self.nu1)
        self._compute_residual(lvl)
        Lc = self.levels[lvl + 1]
        nc = Lc["n"]
        wp.launch(_restrict_3d, dim=(nc, nc, nc), inputs=[Lc["b"], L["r"]],
                  device=self.device)
        if not self.top_open:
            self._zero_mean(Lc["b"], nc)
        Lc["p"].zero_()
        self._vcycle(lvl + 1)
        wp.launch(_prolong_add_3d, dim=(L["n"], L["n"], L["n"]),
                  inputs=[L["p"], Lc["p"], nc], device=self.device)
        self._smooth(lvl, self.nu2)

    # -- public solve --------------------------------------------------------
    def solve(self, b, p0=None, tol=1e-10, max_cycles=50,
              enforce_compat=True):
        """Solve ``div(c grad p) = b``; same contract as
        :meth:`PoissonGMG3D.solve`.  ``set_coefficients`` must have been
        called first.  With ``top_open`` the system is non-singular and the
        compatibility / gauge steps are skipped automatically."""
        if not self._coeff_set:
            raise RuntimeError("set_coefficients() before solve()")
        L0 = self.levels[0]
        n = self.n
        wp.copy(L0["b"], b)
        if enforce_compat and not self.top_open:
            self._zero_mean(L0["b"], n)
        if p0 is not None:
            wp.copy(L0["p"], p0)
        else:
            L0["p"].zero_()

        b_norm = self._l2(L0["b"], n)
        if b_norm == 0.0:
            L0["p"].zero_()
            return L0["p"], {"cycles": 0, "rel_residual": 0.0,
                             "converged": True, "history": []}

        history = []
        converged = False
        for _ in range(max_cycles):
            self._vcycle(0)
            self._compute_residual(0)
            rel = self._l2(L0["r"], n) / b_norm
            history.append(rel)
            if rel < tol:
                converged = True
                break

        if not self.top_open:
            self._zero_mean(L0["p"], n)     # gauge only in the singular case
        info = {"cycles": len(history),
                "rel_residual": history[-1] if history else 0.0,
                "converged": converged,
                "history": history}
        return L0["p"], info
