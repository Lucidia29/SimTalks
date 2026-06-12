"""2-D incompressible Navier-Stokes on a MAC staggered grid (stream C).

Fractional-step (Chorin) projection method on the marker-and-cell staggered
arrangement (Harlow & Welch, Phys. Fluids 8 (1965)):

    pressure p   at cell centres            shape (n, n)
    u (x-vel)    at vertical   x-faces      shape (n+1, n)
    v (y-vel)    at horizontal y-faces      shape (n, n+1)

One step:
    1. predictor  u* = u + dt(-(u.grad)u + nu lap u)      (FTCS, no pressure)
    2. projection lap(p) = (1/dt) div(u*)                 (pure Neumann)
    3. corrector  u(n+1) = u* - dt grad(p)

The MAC divergence/gradient pair makes the projection's operator exactly the
cell-centred pure-Neumann 5-point Laplacian solved by ``PoissonGMG2D``, so no
separate pressure operator is needed.  Because normal velocities live *on* the
walls and are fixed by no-penetration, dp/dn = 0 is automatic.

Discretisation is second-order central (FTCS).  It is stable for the lid-driven
cavity while the cell Reynolds number Re_h = U h / nu <= 2 and the time step
respects the advective/viscous limits; for Re=100 this holds comfortably on
64^2 / 128^2.  Higher Re needs proportionally finer grids (or an upwind-biased
deferred correction -- a later increment).

Differentiability (stream E coding rules G-1/G-3/G-4/G-6): every kernel writes
each output cell exactly once from inputs (no read-modify-write aliasing), does
no host round-trip, and branches only on *static* grid position (wall indices),
never on data values.  The host-side march-to-steady loop and the iterative
Poisson solve are deliberately outside any future tape (the steady state would
be differentiated by the adjoint of the fixed-point, not by unrolling).

Independent implementation from public literature (provenance: see register):
Harlow & Welch 1965 (MAC); Chorin, Math. Comp. 22 (1968) (projection);
standard staggered-grid finite-volume discretisation.
"""

import numpy as np
import warp as wp

from .poisson_gmg import PoissonGMG2D


# --------------------------------------------------------------------------
# Predictor: u-momentum on the (n+1, n) x-face grid.
# Walls i==0 (left) and i==n (right) carry no-penetration u=0 (fixed).
# y-direction ghosts encode the tangential wall condition:
#   bottom (no-slip):  u(i,-1) = -u(i,0)
#   top    (lid U):    u(i, n) = 2U - u(i,n-1)
# --------------------------------------------------------------------------
@wp.kernel
def _predict_u(u: wp.array2d(dtype=wp.float64),
               v: wp.array2d(dtype=wp.float64),
               us: wp.array2d(dtype=wp.float64),
               nu: wp.float64, h: wp.float64, dt: wp.float64,
               u_lid: wp.float64, n: int):
    i, j = wp.tid()
    zero = wp.float64(0.0)
    if i == 0 or i == n:                 # left / right wall: u = 0
        us[i, j] = zero
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    two = wp.float64(2.0)
    four = wp.float64(4.0)

    # y-neighbours with static wall ghosts
    if j == 0:
        u_jm = -u[i, 0]
    else:
        u_jm = u[i, j - 1]
    if j == n - 1:
        u_jp = two * u_lid - u[i, n - 1]
    else:
        u_jp = u[i, j + 1]

    # v interpolated to this u-location (i*h, (j+0.5)h): average of 4 v-faces
    v_here = wp.float64(0.25) * (v[i - 1, j] + v[i, j]
                                 + v[i - 1, j + 1] + v[i, j + 1])

    dudx = (u[i + 1, j] - u[i - 1, j]) * inv2h
    dudy = (u_jp - u_jm) * inv2h
    adv = u[i, j] * dudx + v_here * dudy
    lap = (u[i + 1, j] + u[i - 1, j] + u_jp + u_jm - four * u[i, j]) * invh2
    us[i, j] = u[i, j] + dt * (-adv + nu * lap)


# --------------------------------------------------------------------------
# Predictor: v-momentum on the (n, n+1) y-face grid.
# Walls j==0 (bottom) and j==n (top) carry no-penetration v=0 (fixed).
# x-direction ghosts encode no-slip side walls: v(-1,j)=-v(0,j), v(n,j)=-v(n-1,j)
# --------------------------------------------------------------------------
@wp.kernel
def _predict_v(u: wp.array2d(dtype=wp.float64),
               v: wp.array2d(dtype=wp.float64),
               vs: wp.array2d(dtype=wp.float64),
               nu: wp.float64, h: wp.float64, dt: wp.float64, n: int):
    i, j = wp.tid()
    zero = wp.float64(0.0)
    if j == 0 or j == n:                 # bottom / top wall: v = 0
        vs[i, j] = zero
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    two = wp.float64(2.0)
    four = wp.float64(4.0)

    if i == 0:
        v_im = -v[0, j]
    else:
        v_im = v[i - 1, j]
    if i == n - 1:
        v_ip = -v[n - 1, j]
    else:
        v_ip = v[i + 1, j]

    # u interpolated to this v-location ((i+0.5)h, j*h): average of 4 u-faces
    u_here = wp.float64(0.25) * (u[i, j - 1] + u[i, j]
                                 + u[i + 1, j - 1] + u[i + 1, j])

    dvdx = (v_ip - v_im) * inv2h
    dvdy = (v[i, j + 1] - v[i, j - 1]) * inv2h
    adv = u_here * dvdx + v[i, j] * dvdy
    lap = (v_ip + v_im + v[i, j + 1] + v[i, j - 1] - four * v[i, j]) * invh2
    vs[i, j] = v[i, j] + dt * (-adv + nu * lap)


@wp.kernel
def _divergence(us: wp.array2d(dtype=wp.float64),
                vs: wp.array2d(dtype=wp.float64),
                rhs: wp.array2d(dtype=wp.float64),
                inv_h_dt: wp.float64):
    # b = (1/dt) div(u*) at cell centres; the MAC divergence is exact.
    i, j = wp.tid()
    rhs[i, j] = (us[i + 1, j] - us[i, j] + vs[i, j + 1] - vs[i, j]) * inv_h_dt


@wp.kernel
def _correct_u(u: wp.array2d(dtype=wp.float64),
               us: wp.array2d(dtype=wp.float64),
               p: wp.array2d(dtype=wp.float64),
               dt_over_h: wp.float64, n: int):
    i, j = wp.tid()
    if i == 0 or i == n:
        u[i, j] = wp.float64(0.0)
        return
    u[i, j] = us[i, j] - dt_over_h * (p[i, j] - p[i - 1, j])


@wp.kernel
def _correct_v(v: wp.array2d(dtype=wp.float64),
               vs: wp.array2d(dtype=wp.float64),
               p: wp.array2d(dtype=wp.float64),
               dt_over_h: wp.float64, n: int):
    i, j = wp.tid()
    if j == 0 or j == n:
        v[i, j] = wp.float64(0.0)
        return
    v[i, j] = vs[i, j] - dt_over_h * (p[i, j] - p[i, j - 1])


class MACSolver2D:
    """Lid-driven-cavity incompressible Navier-Stokes on the unit square.

    Parameters
    ----------
    n : int
        Cells per side (power of two so the multigrid coarsens cleanly).
    Re : float
        Reynolds number  U*L/nu  with U=L=1, hence nu = 1/Re.
    u_lid : float
        Top-wall tangential velocity (default 1).
    device : str
        Warp device.
    cfl : float
        Safety factor for the explicit time-step estimate.
    """

    def __init__(self, n, Re, u_lid=1.0, device="cpu", cfl=0.5):
        if n < 4 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 4, got {n}")
        wp.init()
        self.n = int(n)
        self.Re = float(Re)
        self.u_lid = float(u_lid)
        self.device = device
        self.h = 1.0 / n
        self.nu = u_lid * 1.0 / Re                 # nu = U L / Re, L=1

        # explicit stability: advective dt < h/U and viscous dt < h^2/(4 nu)
        dt_adv = self.h / max(u_lid, 1e-12)
        dt_vis = 0.25 * self.h * self.h / max(self.nu, 1e-12)
        self.dt = cfl * min(dt_adv, dt_vis)

        z = lambda shp: wp.zeros(shp, dtype=wp.float64, device=device)
        self.u = z((n + 1, n))
        self.v = z((n, n + 1))
        self.us = z((n + 1, n))
        self.vs = z((n, n + 1))
        self.rhs = z((n, n))
        self.p = z((n, n))                          # persistent (warm start)

        self.poisson = PoissonGMG2D(n, self.h, device=device)

    # -- one projection step ---------------------------------------------
    def step(self, p_tol=1e-7, p_max_cycles=15):
        n, h, dt = self.n, self.h, self.dt
        wp.launch(_predict_u, dim=(n + 1, n),
                  inputs=[self.u, self.v, self.us, wp.float64(self.nu),
                          wp.float64(h), wp.float64(dt),
                          wp.float64(self.u_lid), n], device=self.device)
        wp.launch(_predict_v, dim=(n, n + 1),
                  inputs=[self.u, self.v, self.vs, wp.float64(self.nu),
                          wp.float64(h), wp.float64(dt), n], device=self.device)
        wp.launch(_divergence, dim=(n, n),
                  inputs=[self.us, self.vs, self.rhs,
                          wp.float64(1.0 / (h * dt))], device=self.device)
        p_sol, info = self.poisson.solve(self.rhs, p0=self.p,
                                         tol=p_tol, max_cycles=p_max_cycles)
        wp.copy(self.p, p_sol)                      # warm start next step
        wp.launch(_correct_u, dim=(n + 1, n),
                  inputs=[self.u, self.us, self.p, wp.float64(dt / h), n],
                  device=self.device)
        wp.launch(_correct_v, dim=(n, n + 1),
                  inputs=[self.v, self.vs, self.p, wp.float64(dt / h), n],
                  device=self.device)
        return info

    # -- march to steady state -------------------------------------------
    def run_to_steady(self, steady_tol=1e-6, max_steps=200000,
                      check_every=200, verbose=False):
        """Advance until the unsteady residual max|du/dt|/U drops below
        ``steady_tol``.  Returns a dict with step count and the residual."""
        u_prev = self.u.numpy().copy()
        v_prev = self.v.numpy().copy()
        res = float("inf")
        step = 0
        while step < max_steps:
            for _ in range(check_every):
                self.step()
            step += check_every
            un = self.u.numpy()
            vn = self.v.numpy()
            du = np.max(np.abs(un - u_prev))
            dv = np.max(np.abs(vn - v_prev))
            # unsteady residual = max|du/dt| / U over the just-run window
            window = check_every * self.dt * max(self.u_lid, 1e-12)
            res = max(du, dv) / window
            u_prev, v_prev = un.copy(), vn.copy()
            if verbose:
                print(f"step {step:7d}  unsteady-residual {res:.3e}")
            if res < steady_tol:
                break
        return {"steps": step, "residual": res, "dt": self.dt}

    # -- centreline extraction (MAC faces sit exactly on the centrelines) -
    def centerline_u(self):
        """u along the vertical centreline x=0.5: returns (y, u)."""
        n = self.n
        u = self.u.numpy()                  # (n+1, n)
        ys = (np.arange(n) + 0.5) * self.h
        return ys, u[n // 2, :].copy()      # x-face at i=n/2 is exactly x=0.5

    def centerline_v(self):
        """v along the horizontal centreline y=0.5: returns (x, v)."""
        n = self.n
        v = self.v.numpy()                  # (n, n+1)
        xs = (np.arange(n) + 0.5) * self.h
        return xs, v[:, n // 2].copy()      # y-face at j=n/2 is exactly y=0.5
