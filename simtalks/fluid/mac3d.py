"""3-D incompressible Navier-Stokes on a MAC staggered grid (stream C).

Direct extension of the validated 2-D solver (mac2d.py) to the cube:

    pressure p   at cell centres          shape (n, n, n)
    u (x-vel)    at x-faces               shape (n+1, n, n)
    v (y-vel)    at y-faces               shape (n, n+1, n)
    w (z-vel)    at z-faces               shape (n, n, n+1)

Fractional-step (Chorin) projection per step: FTCS central predictor
(advection + diffusion, no pressure), pressure Poisson
lap(p) = (1/dt) div(u*) solved by PoissonGMG3D (pure Neumann -- automatic
from no-penetration on all six walls), MAC gradient corrector.

Geometry: the lid-driven cubic cavity.  The lid is the y = 1 wall moving
with u = u_lid along +x; all other walls are no-slip, EXCEPT the two
spanwise walls (z = 0, z = 1) whose tangential condition is selectable:

    spanwise="noslip"    full 3-D cavity (physical);
    spanwise="freeslip"  mirror ghosts, zero shear: a z-invariant 2-D
                         cavity flow is then an EXACT solution of this
                         3-D problem, so the solver must reproduce the
                         validated 2-D solution plane-by-plane -- the
                         strongest cross-verification available with no
                         external reference data (used by the V&V gate).

Discretisation, stability limits, warm-started projection, and the
differentiability posture (static-position ghost branches only, no host
round-trips inside a step, steady-state via host loop outside any future
tape) all follow mac2d.py.  The viscous limit tightens to h^2/(6 nu) in
3-D.

Independent implementation from public literature (provenance: see
register #26, extended to 3-D): Harlow & Welch 1965 (MAC); Chorin 1968
(projection); standard staggered finite-volume discretisation.
"""

import numpy as np
import warp as wp

from .poisson_gmg import PoissonGMG3D


# --------------------------------------------------------------------------
# Predictors.  Ghost conventions (tangential components at a wall):
#   no-slip   : ghost = -interior          (zero wall velocity)
#   lid       : ghost = 2 u_lid - interior (moving wall, u only)
#   free-slip : ghost = +interior          (zero shear)
# Normal components sit ON the wall and are pinned to 0 by the kernels.
# spanwise_fs: 1 -> z-walls free-slip for tangential u, v; 0 -> no-slip.
# --------------------------------------------------------------------------


@wp.kernel
def _predict_u_3d(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  us: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  u_lid: wp.float64, n: int, spanwise_fs: int):
    i, j, k = wp.tid()
    if i == 0 or i == n:                       # x-walls: u = 0
        us[i, j, k] = wp.float64(0.0)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    two = wp.float64(2.0)
    six = wp.float64(6.0)

    # y-ghosts: bottom no-slip, top lid
    if j == 0:
        u_jm = -u[i, 0, k]
    else:
        u_jm = u[i, j - 1, k]
    if j == n - 1:
        u_jp = two * u_lid - u[i, n - 1, k]
    else:
        u_jp = u[i, j + 1, k]
    # z-ghosts: spanwise walls
    if k == 0:
        if spanwise_fs != 0:
            u_km = u[i, j, 0]
        else:
            u_km = -u[i, j, 0]
    else:
        u_km = u[i, j, k - 1]
    if k == n - 1:
        if spanwise_fs != 0:
            u_kp = u[i, j, n - 1]
        else:
            u_kp = -u[i, j, n - 1]
    else:
        u_kp = u[i, j, k + 1]

    # v, w interpolated to the u-location (4-point averages)
    v_here = wp.float64(0.25) * (v[i - 1, j, k] + v[i, j, k]
                                 + v[i - 1, j + 1, k] + v[i, j + 1, k])
    w_here = wp.float64(0.25) * (w[i - 1, j, k] + w[i, j, k]
                                 + w[i - 1, j, k + 1] + w[i, j, k + 1])

    dudx = (u[i + 1, j, k] - u[i - 1, j, k]) * inv2h
    dudy = (u_jp - u_jm) * inv2h
    dudz = (u_kp - u_km) * inv2h
    adv = u[i, j, k] * dudx + v_here * dudy + w_here * dudz
    lap = (u[i + 1, j, k] + u[i - 1, j, k] + u_jp + u_jm + u_kp + u_km
           - six * u[i, j, k]) * invh2
    us[i, j, k] = u[i, j, k] + dt * (-adv + nu * lap)


@wp.kernel
def _predict_v_3d(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  vs: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  n: int, spanwise_fs: int):
    i, j, k = wp.tid()
    if j == 0 or j == n:                       # y-walls: v = 0
        vs[i, j, k] = wp.float64(0.0)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    six = wp.float64(6.0)

    # x-ghosts: no-slip side walls
    if i == 0:
        v_im = -v[0, j, k]
    else:
        v_im = v[i - 1, j, k]
    if i == n - 1:
        v_ip = -v[n - 1, j, k]
    else:
        v_ip = v[i + 1, j, k]
    # z-ghosts: spanwise walls
    if k == 0:
        if spanwise_fs != 0:
            v_km = v[i, j, 0]
        else:
            v_km = -v[i, j, 0]
    else:
        v_km = v[i, j, k - 1]
    if k == n - 1:
        if spanwise_fs != 0:
            v_kp = v[i, j, n - 1]
        else:
            v_kp = -v[i, j, n - 1]
    else:
        v_kp = v[i, j, k + 1]

    u_here = wp.float64(0.25) * (u[i, j - 1, k] + u[i, j, k]
                                 + u[i + 1, j - 1, k] + u[i + 1, j, k])
    w_here = wp.float64(0.25) * (w[i, j - 1, k] + w[i, j, k]
                                 + w[i, j - 1, k + 1] + w[i, j, k + 1])

    dvdx = (v_ip - v_im) * inv2h
    dvdy = (v[i, j + 1, k] - v[i, j - 1, k]) * inv2h
    dvdz = (v_kp - v_km) * inv2h
    adv = u_here * dvdx + v[i, j, k] * dvdy + w_here * dvdz
    lap = (v_ip + v_im + v[i, j + 1, k] + v[i, j - 1, k] + v_kp + v_km
           - six * v[i, j, k]) * invh2
    vs[i, j, k] = v[i, j, k] + dt * (-adv + nu * lap)


@wp.kernel
def _predict_w_3d(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  ws: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  n: int):
    i, j, k = wp.tid()
    if k == 0 or k == n:                       # z-walls: w = 0
        ws[i, j, k] = wp.float64(0.0)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    six = wp.float64(6.0)

    # x-ghosts no-slip; y-ghosts no-slip (the lid's tangential w is 0)
    if i == 0:
        w_im = -w[0, j, k]
    else:
        w_im = w[i - 1, j, k]
    if i == n - 1:
        w_ip = -w[n - 1, j, k]
    else:
        w_ip = w[i + 1, j, k]
    if j == 0:
        w_jm = -w[i, 0, k]
    else:
        w_jm = w[i, j - 1, k]
    if j == n - 1:
        w_jp = -w[i, n - 1, k]
    else:
        w_jp = w[i, j + 1, k]

    u_here = wp.float64(0.25) * (u[i, j, k - 1] + u[i, j, k]
                                 + u[i + 1, j, k - 1] + u[i + 1, j, k])
    v_here = wp.float64(0.25) * (v[i, j, k - 1] + v[i, j, k]
                                 + v[i, j + 1, k - 1] + v[i, j + 1, k])

    dwdx = (w_ip - w_im) * inv2h
    dwdy = (w_jp - w_jm) * inv2h
    dwdz = (w[i, j, k + 1] - w[i, j, k - 1]) * inv2h
    adv = u_here * dwdx + v_here * dwdy + w[i, j, k] * dwdz
    lap = (w_ip + w_im + w_jp + w_jm + w[i, j, k + 1] + w[i, j, k - 1]
           - six * w[i, j, k]) * invh2
    ws[i, j, k] = w[i, j, k] + dt * (-adv + nu * lap)


@wp.kernel
def _divergence_3d(us: wp.array3d(dtype=wp.float64),
                   vs: wp.array3d(dtype=wp.float64),
                   ws: wp.array3d(dtype=wp.float64),
                   rhs: wp.array3d(dtype=wp.float64),
                   inv_h_dt: wp.float64):
    i, j, k = wp.tid()
    rhs[i, j, k] = (us[i + 1, j, k] - us[i, j, k]
                    + vs[i, j + 1, k] - vs[i, j, k]
                    + ws[i, j, k + 1] - ws[i, j, k]) * inv_h_dt


@wp.kernel
def _correct_u_3d(u: wp.array3d(dtype=wp.float64),
                  us: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  dt_over_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if i == 0 or i == n:
        u[i, j, k] = wp.float64(0.0)
        return
    u[i, j, k] = us[i, j, k] - dt_over_h * (p[i, j, k] - p[i - 1, j, k])


@wp.kernel
def _correct_v_3d(v: wp.array3d(dtype=wp.float64),
                  vs: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  dt_over_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if j == 0 or j == n:
        v[i, j, k] = wp.float64(0.0)
        return
    v[i, j, k] = vs[i, j, k] - dt_over_h * (p[i, j, k] - p[i, j - 1, k])


@wp.kernel
def _correct_w_3d(w: wp.array3d(dtype=wp.float64),
                  ws: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  dt_over_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if k == 0 or k == n:
        w[i, j, k] = wp.float64(0.0)
        return
    w[i, j, k] = ws[i, j, k] - dt_over_h * (p[i, j, k] - p[i, j, k - 1])


class MACSolver3D:
    """Lid-driven cubic-cavity incompressible Navier-Stokes on [0,1]^3.

    Parameters
    ----------
    n : int
        Cells per side (power of two for the multigrid).
    Re : float
        Reynolds number U L / nu with U = L = 1.
    u_lid : float
        Lid (y = 1 wall) velocity along +x.
    spanwise : str
        Tangential condition on the z = 0, 1 walls: "noslip" (physical
        3-D cavity) or "freeslip" (z-invariant cross-verification mode).
    device : str
        Warp device.
    cfl : float
        Safety factor on the explicit stability estimate.
    """

    def __init__(self, n, Re, u_lid=1.0, spanwise="noslip", device="cpu",
                 cfl=0.5):
        if n < 4 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 4, got {n}")
        if spanwise not in ("noslip", "freeslip"):
            raise ValueError(f"unknown spanwise condition '{spanwise}'")
        wp.init()
        self.n = int(n)
        self.Re = float(Re)
        self.u_lid = float(u_lid)
        self.spanwise = spanwise
        self.device = device
        self.h = 1.0 / n
        self.nu = u_lid * 1.0 / Re

        dt_adv = self.h / max(u_lid, 1e-12)
        dt_vis = self.h * self.h / (6.0 * max(self.nu, 1e-12))
        self.dt = cfl * min(dt_adv, dt_vis)

        z = lambda shp: wp.zeros(shp, dtype=wp.float64, device=device)
        self.u = z((n + 1, n, n))
        self.v = z((n, n + 1, n))
        self.w = z((n, n, n + 1))
        self.us = z((n + 1, n, n))
        self.vs = z((n, n + 1, n))
        self.ws = z((n, n, n + 1))
        self.rhs = z((n, n, n))
        self.p = z((n, n, n))

        self.poisson = PoissonGMG3D(n, self.h, device=device)

    # -- one projection step ---------------------------------------------
    def step(self, p_tol=1e-7, p_max_cycles=15):
        n, h, dt = self.n, self.h, self.dt
        fs = 1 if self.spanwise == "freeslip" else 0
        wp.launch(_predict_u_3d, dim=(n + 1, n, n),
                  inputs=[self.u, self.v, self.w, self.us,
                          wp.float64(self.nu), wp.float64(h), wp.float64(dt),
                          wp.float64(self.u_lid), n, fs], device=self.device)
        wp.launch(_predict_v_3d, dim=(n, n + 1, n),
                  inputs=[self.u, self.v, self.w, self.vs,
                          wp.float64(self.nu), wp.float64(h), wp.float64(dt),
                          n, fs], device=self.device)
        wp.launch(_predict_w_3d, dim=(n, n, n + 1),
                  inputs=[self.u, self.v, self.w, self.ws,
                          wp.float64(self.nu), wp.float64(h), wp.float64(dt),
                          n], device=self.device)
        wp.launch(_divergence_3d, dim=(n, n, n),
                  inputs=[self.us, self.vs, self.ws, self.rhs,
                          wp.float64(1.0 / (h * dt))], device=self.device)
        p_sol, info = self.poisson.solve(self.rhs, p0=self.p,
                                         tol=p_tol, max_cycles=p_max_cycles)
        wp.copy(self.p, p_sol)
        wp.launch(_correct_u_3d, dim=(n + 1, n, n),
                  inputs=[self.u, self.us, self.p, wp.float64(dt / h), n],
                  device=self.device)
        wp.launch(_correct_v_3d, dim=(n, n + 1, n),
                  inputs=[self.v, self.vs, self.p, wp.float64(dt / h), n],
                  device=self.device)
        wp.launch(_correct_w_3d, dim=(n, n, n + 1),
                  inputs=[self.w, self.ws, self.p, wp.float64(dt / h), n],
                  device=self.device)
        return info

    # -- march to steady state -------------------------------------------
    def run_to_steady(self, steady_tol=1e-6, max_steps=200000,
                      check_every=200, verbose=False):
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
            window = check_every * self.dt * max(self.u_lid, 1e-12)
            res = max(du, dv) / window
            u_prev, v_prev = un.copy(), vn.copy()
            if verbose:
                print(f"step {step:7d}  unsteady-residual {res:.3e}")
            if res < steady_tol:
                break
        return {"steps": step, "residual": res, "dt": self.dt}

    # -- centreline extraction (mid-plane k = n/2 by default) -------------
    def centerline_u(self, k=None):
        """u(y) on the vertical centreline x=0.5 of plane k (default mid)."""
        n = self.n
        if k is None:
            k = n // 2
        u = self.u.numpy()
        ys = (np.arange(n) + 0.5) * self.h
        return ys, u[n // 2, :, k].copy()

    def centerline_v(self, k=None):
        """v(x) on the horizontal centreline y=0.5 of plane k (default mid)."""
        n = self.n
        if k is None:
            k = n // 2
        v = self.v.numpy()
        xs = (np.arange(n) + 0.5) * self.h
        return xs, v[:, n // 2, k].copy()
