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


@wp.kernel
def _acc_sum(a: wp.array2d(dtype=wp.float64), acc: wp.array(dtype=wp.float64)):
    i, j = wp.tid()
    wp.atomic_add(acc, 0, a[i, j])


@wp.kernel
def _acc_sq(a: wp.array2d(dtype=wp.float64), acc: wp.array(dtype=wp.float64)):
    i, j = wp.tid()
    wp.atomic_add(acc, 0, a[i, j] * a[i, j])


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

    # -- reductions -------------------------------------------------------
    def _mean(self, arr2d, n):
        self._acc.zero_()
        wp.launch(_acc_sum, dim=(n, n), inputs=[arr2d, self._acc],
                  device=self.device)
        return float(self._acc.numpy()[0]) / float(n * n)

    def _zero_mean(self, arr2d, n):
        m = self._mean(arr2d, n)
        wp.launch(_sub_scalar, dim=(n, n), inputs=[arr2d, wp.float64(m)],
                  device=self.device)

    def _l2(self, arr2d, n):
        self._acc.zero_()
        wp.launch(_acc_sq, dim=(n, n), inputs=[arr2d, self._acc],
                  device=self.device)
        return math.sqrt(float(self._acc.numpy()[0]))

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
def _acc_sum_3d(a: wp.array3d(dtype=wp.float64),
                acc: wp.array(dtype=wp.float64)):
    i, j, k = wp.tid()
    wp.atomic_add(acc, 0, a[i, j, k])


@wp.kernel
def _acc_sq_3d(a: wp.array3d(dtype=wp.float64),
               acc: wp.array(dtype=wp.float64)):
    i, j, k = wp.tid()
    wp.atomic_add(acc, 0, a[i, j, k] * a[i, j, k])


@wp.kernel
def _sub_scalar_3d(a: wp.array3d(dtype=wp.float64), val: wp.float64):
    i, j, k = wp.tid()
    a[i, j, k] = a[i, j, k] - val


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

    # -- reductions -------------------------------------------------------
    def _mean(self, arr, n):
        self._acc.zero_()
        wp.launch(_acc_sum_3d, dim=(n, n, n), inputs=[arr, self._acc],
                  device=self.device)
        return float(self._acc.numpy()[0]) / float(n ** 3)

    def _zero_mean(self, arr, n):
        m = self._mean(arr, n)
        wp.launch(_sub_scalar_3d, dim=(n, n, n),
                  inputs=[arr, wp.float64(m)], device=self.device)

    def _l2(self, arr, n):
        self._acc.zero_()
        wp.launch(_acc_sq_3d, dim=(n, n, n), inputs=[arr, self._acc],
                  device=self.device)
        return math.sqrt(float(self._acc.numpy()[0]))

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
