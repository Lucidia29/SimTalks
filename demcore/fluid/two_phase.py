"""Two-phase (porosity-weighted) transient fluid solver, 3-D MAC grid.

Sprint-3 rung #3b: the fluid side of unresolved CFD-DEM.  Locally-averaged
incompressible Navier-Stokes in the fluid fraction eps (Anderson & Jackson
1967, "Model A" pressure split), on the staggered cube of mac3d.py:

    du/dt + (u.grad)u = -(1/rho_f) grad p + nu lap u + g
                        - beta/(rho_f eps) (u - v_p)
    div( eps u ) = 0                      (eps frozen per step, v1)

Fractional step per dt -- INCREMENTAL-PRESSURE form (essential here, not a
refinement: with a point-implicit drag divisor 1 + dt K ~ O(10^3) in a
dense bed, a non-incremental split applies the balancing pressure gradient
AFTER the divisor and the steady momentum balance picks up a spurious
(1 + dt K) factor on grad p; putting the old grad p inside the predictor
restores the exact steady balance  K u = g - grad p / rho_f  and removes
the per-step g*dt excursion that otherwise rides through the projection):
  1. FTCS predictor (advection + diffusion + gravity + OLD grad p);
  2. drag, POINT-IMPLICIT (Patankar):  u** = (u* + dt K v_p) / (1 + dt K),
     K = beta/(rho_f eps) at faces.  Unconditionally stable -- the bed's
     explicit drag scale rho_f eps / beta is ~1e-4 s while the solver runs
     dt orders larger (asserted in the V&V);
  3. projection of the pressure INCREMENT phi:
         div( eps grad phi ) = (rho_f/dt) div( eps u** ),
     the variable-coefficient open-top operator of PoissonGMGVar3D
     (phi -> 0 at steady state, so the projection becomes noise-free);
  4. corrector  u = u** - (dt/rho_f) grad phi;   p += phi.

Geometry & BCs (fluidised-bed column, y up):
  - inlet  y=0: distributor, v = u_s pinned (superficial velocity; the
    inlet region should be particle-free so eps=1 there), u = w tangential
    no-slip mirrors;
  - outlet y=1: p = 0 (Dirichlet, via top_open GMG), zero-gradient
    velocity; the outlet face coefficient 2*eps makes the outlet cell
    divergence-consistent, so global mass is conserved by the projection;
  - side walls x, z: free-slip (zero normal velocity, mirror tangential)
    -- a plug-flow column then has an EXACT quasi-1D solution
    eps(y) v(y) = u_s, u = w = 0, used as the V&V anchor.

Drag closure: Gidaspow (Ergun eps<0.8 / Wen-Yu eps>=0.8), identical
formulae to coupling/porous_drag.py; beta is rebuilt each step from the
local |u - v_p|.  v1 scope: eps and v_p are PRESCRIBED fields (frozen or
P2G-fed between steps by the coupling layer); the moving-particle two-way
loop is the next rung.

Differentiability posture: kernels branch on static position and on the
eps<0.8 closure switch (quasi-static field, same caveat as porous_drag);
no host round-trips inside step(); fp64.

Independent implementation from public literature (provenance: see
register): Anderson & Jackson, I&EC Fund. 6 (1967); Patankar, *Numerical
Heat Transfer and Fluid Flow* (1980) for the point-implicit source
treatment; Gidaspow (1994); Harlow & Welch (1965); Chorin (1968).
"""

import numpy as np
import warp as wp

from .poisson_gmg import PoissonGMGVar3D


# --------------------------------------------------------------------------
# face-averaged porosity builders (arithmetic mean; boundary faces copy the
# adjacent cell -- inlet/outlet/walls)
# --------------------------------------------------------------------------


@wp.kernel
def _faces_avg_x(c: wp.array3d(dtype=wp.float64),
                 fx: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()
    if i == 0:
        fx[i, j, k] = c[0, j, k]
    elif i == n:
        fx[i, j, k] = c[n - 1, j, k]
    else:
        fx[i, j, k] = wp.float64(0.5) * (c[i - 1, j, k] + c[i, j, k])


@wp.kernel
def _faces_avg_y(c: wp.array3d(dtype=wp.float64),
                 fy: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()
    if j == 0:
        fy[i, j, k] = c[i, 0, k]
    elif j == n:
        fy[i, j, k] = c[i, n - 1, k]
    else:
        fy[i, j, k] = wp.float64(0.5) * (c[i, j - 1, k] + c[i, j, k])


@wp.kernel
def _faces_avg_z(c: wp.array3d(dtype=wp.float64),
                 fz: wp.array3d(dtype=wp.float64), n: int):
    i, j, k = wp.tid()
    if k == 0:
        fz[i, j, k] = c[i, j, 0]
    elif k == n:
        fz[i, j, k] = c[i, j, n - 1]
    else:
        fz[i, j, k] = wp.float64(0.5) * (c[i, j, k - 1] + c[i, j, k])


# --------------------------------------------------------------------------
# Gidaspow interphase coefficient at cell centres from the local speed
# --------------------------------------------------------------------------


@wp.kernel
def _beta_gidaspow(eps: wp.array3d(dtype=wp.float64),
                   u: wp.array3d(dtype=wp.float64),
                   v: wp.array3d(dtype=wp.float64),
                   w: wp.array3d(dtype=wp.float64),
                   vp_x: wp.array3d(dtype=wp.float64),
                   vp_y: wp.array3d(dtype=wp.float64),
                   vp_z: wp.array3d(dtype=wp.float64),
                   beta: wp.array3d(dtype=wp.float64),
                   d_p: wp.float64, n: int,
                   params: wp.array(dtype=float)):
    i, j, k = wp.tid()
    e = eps[i, j, k]
    if e > wp.float64(0.999999):
        beta[i, j, k] = wp.float64(0.0)        # no solids, no drag
        return
    # slip speed |u_f - v_p| at the cell centre
    uc = wp.float64(0.5) * (u[i, j, k] + u[i + 1, j, k]) - vp_x[i, j, k]
    vc = wp.float64(0.5) * (v[i, j, k] + v[i, j + 1, k]) - vp_y[i, j, k]
    wc = wp.float64(0.5) * (w[i, j, k] + w[i, j, k + 1]) - vp_z[i, j, k]
    speed = wp.sqrt(uc * uc + vc * vc + wc * wc) + wp.float64(1.0e-12)
    # closure constants from the SAME params block the G2P drag reads
    # (E-INFO-1: calibration keeps the two-phase momentum exchange in sync;
    #  otherwise the fluid-side beta and the particle-side force desync
    #  silently under a recalibrated leaf)
    a_v = wp.float64(params[0])     # 150  Ergun viscous
    a_i = wp.float64(params[1])     # 1.75 Ergun inertial
    sn_c = wp.float64(params[2])    # 0.15 Schiller-Naumann coeff
    sn_e = wp.float64(params[3])    # 0.687 Schiller-Naumann exponent
    wy_e = wp.float64(params[4])    # 2.65 Wen-Yu voidage exponent
    cd_hi = wp.float64(params[5])   # 0.44 Newton-regime drag
    mu_f = wp.float64(params[6])
    rho_f = wp.float64(params[7])
    om = wp.float64(1.0) - e
    if e < wp.float64(0.8):
        beta[i, j, k] = (a_v * om * om * mu_f / (e * d_p * d_p)
                         + a_i * om * rho_f * speed / d_p)
    else:
        re = e * rho_f * d_p * speed / mu_f
        if re < wp.float64(1000.0):
            re_s = wp.max(re, wp.float64(1.0e-12))
            # pre-cancelled Wen-Yu (E-INFO-2): cd=24/re*(1+sn_c re^sn_e)
            # folded with 0.75 rho_f speed/d so the 24/re * speed product
            # never forms in fp -> 18 mu/d^2 (1+sn_c re^sn_e)(1-e) e^-wy_e
            # (18 = 0.75*24); kills the catastrophic adjoint cancellation
            beta[i, j, k] = (wp.float64(18.0) * mu_f / (d_p * d_p)
                             * (wp.float64(1.0) + sn_c * wp.pow(re_s, sn_e))
                             * om * wp.pow(e, -wy_e))
        else:
            beta[i, j, k] = (wp.float64(0.75) * cd_hi * e * om
                             * rho_f * speed / d_p * wp.pow(e, -wy_e))


# --------------------------------------------------------------------------
# predictors (FTCS + gravity).  Ghost conventions:
#   x/z walls          : normal pinned 0, tangential mirror (+) = free-slip
#   y=0 inlet          : v pinned u_s, tangential mirror (-) (no-slip plug)
#   y=1 outlet         : zero-gradient ghosts (+)
# --------------------------------------------------------------------------


@wp.kernel
def _tp_predict_u(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  us: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  inv_rho_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if i == 0 or i == n:                        # x walls: u = 0
        us[i, j, k] = wp.float64(0.0)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    six = wp.float64(6.0)

    if j == 0:
        u_jm = -u[i, 0, k]                      # inlet: no-slip mirror
    else:
        u_jm = u[i, j - 1, k]
    if j == n - 1:
        u_jp = u[i, n - 1, k]                   # outlet: zero-gradient
    else:
        u_jp = u[i, j + 1, k]
    if k == 0:
        u_km = u[i, j, 0]                       # free-slip z wall
    else:
        u_km = u[i, j, k - 1]
    if k == n - 1:
        u_kp = u[i, j, n - 1]
    else:
        u_kp = u[i, j, k + 1]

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
    gradp = (p[i, j, k] - p[i - 1, j, k]) * inv_rho_h
    us[i, j, k] = u[i, j, k] + dt * (-adv + nu * lap - gradp)


@wp.kernel
def _tp_predict_v(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  vs: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  inv_rho_h: wp.float64,
                  g_y: wp.float64, u_s: wp.float64, n: int):
    i, j, k = wp.tid()
    if j == 0:                                  # inlet face: pinned
        vs[i, j, k] = u_s
        return
    if j == n:                                  # outlet face: gravity and
        # the OLD pressure gradient (one-sided, p = 0 at the face) balance
        # at the hydrostatic steady state; advection/diffusion dropped
        # (zero-gradient outflow approximation)
        gradp_o = (wp.float64(0.0) - p[i, n - 1, k]) \
            * wp.float64(2.0) * inv_rho_h
        vs[i, j, k] = v[i, j, k] + dt * (g_y - gradp_o)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    six = wp.float64(6.0)

    if i == 0:
        v_im = v[0, j, k]                       # free-slip x wall
    else:
        v_im = v[i - 1, j, k]
    if i == n - 1:
        v_ip = v[n - 1, j, k]
    else:
        v_ip = v[i + 1, j, k]
    if k == 0:
        v_km = v[i, j, 0]                       # free-slip z wall
    else:
        v_km = v[i, j, k - 1]
    if k == n - 1:
        v_kp = v[i, j, n - 1]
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
    gradp = (p[i, j, k] - p[i, j - 1, k]) * inv_rho_h
    vs[i, j, k] = v[i, j, k] + dt * (-adv + nu * lap + g_y - gradp)


@wp.kernel
def _tp_predict_w(u: wp.array3d(dtype=wp.float64),
                  v: wp.array3d(dtype=wp.float64),
                  w: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  ws: wp.array3d(dtype=wp.float64),
                  nu: wp.float64, h: wp.float64, dt: wp.float64,
                  inv_rho_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if k == 0 or k == n:                        # z walls: w = 0
        ws[i, j, k] = wp.float64(0.0)
        return
    inv2h = wp.float64(1.0) / (wp.float64(2.0) * h)
    invh2 = wp.float64(1.0) / (h * h)
    six = wp.float64(6.0)

    if i == 0:
        w_im = w[0, j, k]                       # free-slip x wall
    else:
        w_im = w[i - 1, j, k]
    if i == n - 1:
        w_ip = w[n - 1, j, k]
    else:
        w_ip = w[i + 1, j, k]
    if j == 0:
        w_jm = -w[i, 0, k]                      # inlet: no-slip mirror
    else:
        w_jm = w[i, j - 1, k]
    if j == n - 1:
        w_jp = w[i, n - 1, k]                   # outlet zero-gradient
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
    gradp = (p[i, j, k] - p[i, j, k - 1]) * inv_rho_h
    ws[i, j, k] = w[i, j, k] + dt * (-adv + nu * lap - gradp)


# --------------------------------------------------------------------------
# Patankar point-implicit drag:  u** = (u* + dt K v_p) / (1 + dt K),
# K = beta/(rho_f eps) at the face.  v1: v_p = 0.
# --------------------------------------------------------------------------


@wp.kernel
def _tp_drag_u(us: wp.array3d(dtype=wp.float64),
               beta_x: wp.array3d(dtype=wp.float64),
               eps_x: wp.array3d(dtype=wp.float64),
               vpf_x: wp.array3d(dtype=wp.float64),
               den_x: wp.array3d(dtype=wp.float64),
               rho_f: wp.float64, dt: wp.float64):
    i, j, k = wp.tid()
    kf = beta_x[i, j, k] / (rho_f * eps_x[i, j, k])
    inv_den = wp.float64(1.0) / (wp.float64(1.0) + dt * kf)
    den_x[i, j, k] = inv_den
    us[i, j, k] = (us[i, j, k] + dt * kf * vpf_x[i, j, k]) * inv_den


@wp.kernel
def _tp_drag_v(vs: wp.array3d(dtype=wp.float64),
               beta_y: wp.array3d(dtype=wp.float64),
               eps_y: wp.array3d(dtype=wp.float64),
               vpf_y: wp.array3d(dtype=wp.float64),
               den_y: wp.array3d(dtype=wp.float64),
               rho_f: wp.float64, dt: wp.float64, u_s: wp.float64, n: int):
    i, j, k = wp.tid()
    kf = beta_y[i, j, k] / (rho_f * eps_y[i, j, k])
    inv_den = wp.float64(1.0) / (wp.float64(1.0) + dt * kf)
    den_y[i, j, k] = inv_den
    if j == 0:
        vs[i, j, k] = u_s                       # inlet stays pinned
        return
    vs[i, j, k] = (vs[i, j, k] + dt * kf * vpf_y[i, j, k]) * inv_den


@wp.kernel
def _tp_drag_w(ws: wp.array3d(dtype=wp.float64),
               beta_z: wp.array3d(dtype=wp.float64),
               eps_z: wp.array3d(dtype=wp.float64),
               vpf_z: wp.array3d(dtype=wp.float64),
               den_z: wp.array3d(dtype=wp.float64),
               rho_f: wp.float64, dt: wp.float64):
    i, j, k = wp.tid()
    kf = beta_z[i, j, k] / (rho_f * eps_z[i, j, k])
    inv_den = wp.float64(1.0) / (wp.float64(1.0) + dt * kf)
    den_z[i, j, k] = inv_den
    ws[i, j, k] = (ws[i, j, k] + dt * kf * vpf_z[i, j, k]) * inv_den


@wp.kernel
def _tp_poisson_coeff(eps: wp.array3d(dtype=wp.float64),
                      beta: wp.array3d(dtype=wp.float64),
                      c_out: wp.array3d(dtype=wp.float64),
                      rho_f: wp.float64, dt: wp.float64):
    # projection coefficient eps/(1 + dt K), K = beta/(rho eps):  the drag
    # divisor must live INSIDE the pressure operator, or the divergence
    # signal is damped by (1 + dt K) and the pressure build-up crawls.
    i, j, k = wp.tid()
    e = eps[i, j, k]
    kf = beta[i, j, k] / (rho_f * e)
    c_out[i, j, k] = e / (wp.float64(1.0) + dt * kf)


@wp.kernel
def _tp_div_eps(us: wp.array3d(dtype=wp.float64),
                vs: wp.array3d(dtype=wp.float64),
                ws: wp.array3d(dtype=wp.float64),
                eps_x: wp.array3d(dtype=wp.float64),
                eps_y: wp.array3d(dtype=wp.float64),
                eps_z: wp.array3d(dtype=wp.float64),
                rhs: wp.array3d(dtype=wp.float64),
                rho_over_h_dt: wp.float64):
    i, j, k = wp.tid()
    rhs[i, j, k] = rho_over_h_dt * (
        eps_x[i + 1, j, k] * us[i + 1, j, k] - eps_x[i, j, k] * us[i, j, k]
        + eps_y[i, j + 1, k] * vs[i, j + 1, k]
        - eps_y[i, j, k] * vs[i, j, k]
        + eps_z[i, j, k + 1] * ws[i, j, k + 1]
        - eps_z[i, j, k] * ws[i, j, k])


@wp.kernel
def _tp_correct_u(u: wp.array3d(dtype=wp.float64),
                  us: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  den_x: wp.array3d(dtype=wp.float64),
                  dt_over_rho_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if i == 0 or i == n:
        u[i, j, k] = wp.float64(0.0)
        return
    u[i, j, k] = us[i, j, k] - dt_over_rho_h * den_x[i, j, k] * (
        p[i, j, k] - p[i - 1, j, k])


@wp.kernel
def _tp_correct_v(v: wp.array3d(dtype=wp.float64),
                  vs: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  den_y: wp.array3d(dtype=wp.float64),
                  dt_over_rho_h: wp.float64, u_s: wp.float64, n: int):
    i, j, k = wp.tid()
    if j == 0:
        v[i, j, k] = u_s                        # inlet pinned
        return
    if j == n:
        # outlet face: p = 0 Dirichlet half a cell above the last centre
        v[i, j, k] = vs[i, j, k] - dt_over_rho_h * den_y[i, j, k] * (
            wp.float64(2.0) * (wp.float64(0.0) - p[i, n - 1, k]))
        return
    v[i, j, k] = vs[i, j, k] - dt_over_rho_h * den_y[i, j, k] * (
        p[i, j, k] - p[i, j - 1, k])


@wp.kernel
def _tp_correct_w(w: wp.array3d(dtype=wp.float64),
                  ws: wp.array3d(dtype=wp.float64),
                  p: wp.array3d(dtype=wp.float64),
                  den_z: wp.array3d(dtype=wp.float64),
                  dt_over_rho_h: wp.float64, n: int):
    i, j, k = wp.tid()
    if k == 0 or k == n:
        w[i, j, k] = wp.float64(0.0)
        return
    w[i, j, k] = ws[i, j, k] - dt_over_rho_h * den_z[i, j, k] * (
        p[i, j, k] - p[i, j, k - 1])


@wp.kernel
def _tp_accumulate(p: wp.array3d(dtype=wp.float64),
                   phi: wp.array3d(dtype=wp.float64)):
    i, j, k = wp.tid()
    p[i, j, k] = p[i, j, k] + phi[i, j, k]


class TwoPhaseFluid3D:
    """Porosity-weighted transient incompressible solver on [0, L]^3.

    Parameters
    ----------
    n : int
        Cells per side (power of two).
    L : float
        Domain edge length [m] (y is the column axis, gravity -y).
    rho_f, mu_f : float
        Fluid density [kg/m^3] and dynamic viscosity [Pa s].
    d_p : float
        Particle diameter [m] for the Gidaspow closure.
    u_superficial : float
        Inlet superficial velocity [m/s].
    g : float
        Gravity magnitude [m/s^2] (acts along -y).
    dt : float, optional
        Time step; default 0.25 * advective limit on the interstitial
        velocity estimate (drag is point-implicit, so no drag limit).
    """

    def __init__(self, n, L, rho_f, mu_f, d_p, u_superficial, g=9.81,
                 dt=None, device="cpu"):
        if n < 4 or (n & (n - 1)) != 0:
            raise ValueError(f"n must be a power of two >= 4, got {n}")
        wp.init()
        self.n = int(n)
        self.L = float(L)
        self.h = self.L / n
        self.rho_f = float(rho_f)
        self.mu_f = float(mu_f)
        self.nu = self.mu_f / self.rho_f
        self.d_p = float(d_p)
        self.u_s = float(u_superficial)
        self.g = float(g)
        self.device = device

        if dt is None:
            u_ref = max(3.0 * self.u_s, 1e-6)   # interstitial estimate
            dt_adv = self.h / u_ref
            dt_vis = self.h * self.h / (6.0 * max(self.nu, 1e-12))
            dt = 0.25 * min(dt_adv, dt_vis)
        self.dt = float(dt)

        z = lambda shp: wp.zeros(shp, dtype=wp.float64, device=device)
        self.u = z((n + 1, n, n))
        self.v = z((n, n + 1, n))
        self.w = z((n, n, n + 1))
        self.us = z((n + 1, n, n))
        self.vs = z((n, n + 1, n))
        self.ws = z((n, n, n + 1))
        self.p = z((n, n, n))               # accumulated pressure
        self.phi = z((n, n, n))             # per-step increment
        self.rhs = z((n, n, n))
        self.eps = wp.full((n, n, n), 1.0, dtype=wp.float64, device=device)
        self.beta = z((n, n, n))
        self.eps_x = z((n + 1, n, n))
        self.eps_y = z((n, n + 1, n))
        self.eps_z = z((n, n, n + 1))
        self.beta_x = z((n + 1, n, n))
        self.beta_y = z((n, n + 1, n))
        self.beta_z = z((n, n, n + 1))
        self.den_x = z((n + 1, n, n))       # 1/(1+dt K) at faces
        self.den_y = z((n, n + 1, n))
        self.den_z = z((n, n, n + 1))
        self.c_proj = z((n, n, n))          # eps/(1+dt K) projection coeff
        # particle-velocity field (cell-centred components; zero = frozen
        # bed).  The coupling layer writes these device-side via P2G.
        self.vp_cx = z((n, n, n))
        self.vp_cy = z((n, n, n))
        self.vp_cz = z((n, n, n))
        self.vpf_x = z((n + 1, n, n))       # face-averaged for the drag
        self.vpf_y = z((n, n + 1, n))
        self.vpf_z = z((n, n, n + 1))

        # Gidaspow closure constants + fluid properties (G-2 calibration
        # leaves).  This is THE shared block: a coupling layer points its
        # G2P drag at the same array so a recalibrated leaf stays consistent
        # across both phases (E-INFO-1).
        self.params = wp.array(
            [150.0, 1.75, 0.15, 0.687, 2.65, 0.44, mu_f, rho_f],
            dtype=float, device=device)

        self.poisson = PoissonGMGVar3D(n, self.h, device=device,
                                       top_open=True)
        self.set_porosity(np.ones((n, n, n)))

    # -- configuration ------------------------------------------------------
    def set_porosity(self, eps_np):
        """Load the cell-centred fluid-fraction field (n,n,n), 0<eps<=1."""
        e = np.asarray(eps_np, dtype=np.float64)
        if e.shape != (self.n, self.n, self.n):
            raise ValueError(f"porosity shape {e.shape} != "
                             f"{(self.n, self.n, self.n)}")
        if e.min() <= 0.0 or e.max() > 1.0 + 1e-12:
            raise ValueError("porosity must lie in (0, 1]")
        wp.copy(self.eps, wp.array(e, dtype=wp.float64, device=self.device))
        self.refresh_porosity()

    def refresh_porosity(self):
        """Rebuild the face porosities after ``self.eps`` was updated
        in place (device-side path for the P2G coupling layer; no host
        round-trip).  The projection hierarchy is rebuilt every step from
        eps and beta anyway."""
        n = self.n
        wp.launch(_faces_avg_x, dim=(n + 1, n, n),
                  inputs=[self.eps, self.eps_x, n], device=self.device)
        wp.launch(_faces_avg_y, dim=(n, n + 1, n),
                  inputs=[self.eps, self.eps_y, n], device=self.device)
        wp.launch(_faces_avg_z, dim=(n, n, n + 1),
                  inputs=[self.eps, self.eps_z, n], device=self.device)
        self.poisson.set_coefficients(self.eps)

    # -- one projection step -------------------------------------------------
    def step(self, p_tol=1e-8, p_max_cycles=20):
        n, h, dt = self.n, self.h, self.dt
        f64 = wp.float64
        # drag coefficient from the current slip velocity
        wp.launch(_beta_gidaspow, dim=(n, n, n),
                  inputs=[self.eps, self.u, self.v, self.w,
                          self.vp_cx, self.vp_cy, self.vp_cz, self.beta,
                          f64(self.d_p), n, self.params],
                  device=self.device)
        wp.launch(_faces_avg_x, dim=(n + 1, n, n),
                  inputs=[self.beta, self.beta_x, n], device=self.device)
        wp.launch(_faces_avg_y, dim=(n, n + 1, n),
                  inputs=[self.beta, self.beta_y, n], device=self.device)
        wp.launch(_faces_avg_z, dim=(n, n, n + 1),
                  inputs=[self.beta, self.beta_z, n], device=self.device)
        wp.launch(_faces_avg_x, dim=(n + 1, n, n),
                  inputs=[self.vp_cx, self.vpf_x, n], device=self.device)
        wp.launch(_faces_avg_y, dim=(n, n + 1, n),
                  inputs=[self.vp_cy, self.vpf_y, n], device=self.device)
        wp.launch(_faces_avg_z, dim=(n, n, n + 1),
                  inputs=[self.vp_cz, self.vpf_z, n], device=self.device)

        inv_rho_h = f64(1.0 / (self.rho_f * h))
        wp.launch(_tp_predict_u, dim=(n + 1, n, n),
                  inputs=[self.u, self.v, self.w, self.p, self.us,
                          f64(self.nu), f64(h), f64(dt), inv_rho_h, n],
                  device=self.device)
        wp.launch(_tp_predict_v, dim=(n, n + 1, n),
                  inputs=[self.u, self.v, self.w, self.p, self.vs,
                          f64(self.nu), f64(h), f64(dt), inv_rho_h,
                          f64(-self.g), f64(self.u_s), n],
                  device=self.device)
        wp.launch(_tp_predict_w, dim=(n, n, n + 1),
                  inputs=[self.u, self.v, self.w, self.p, self.ws,
                          f64(self.nu), f64(h), f64(dt), inv_rho_h, n],
                  device=self.device)

        wp.launch(_tp_drag_u, dim=(n + 1, n, n),
                  inputs=[self.us, self.beta_x, self.eps_x, self.vpf_x,
                          self.den_x, f64(self.rho_f), f64(dt)],
                  device=self.device)
        wp.launch(_tp_drag_v, dim=(n, n + 1, n),
                  inputs=[self.vs, self.beta_y, self.eps_y, self.vpf_y,
                          self.den_y, f64(self.rho_f), f64(dt),
                          f64(self.u_s), n], device=self.device)
        wp.launch(_tp_drag_w, dim=(n, n, n + 1),
                  inputs=[self.ws, self.beta_z, self.eps_z, self.vpf_z,
                          self.den_z, f64(self.rho_f), f64(dt)],
                  device=self.device)

        # the drag divisor must sit inside the pressure operator too:
        # coefficient eps/(1+dt K) (see _tp_poisson_coeff)
        wp.launch(_tp_poisson_coeff, dim=(n, n, n),
                  inputs=[self.eps, self.beta, self.c_proj,
                          f64(self.rho_f), f64(dt)], device=self.device)
        self.poisson.set_coefficients(self.c_proj)

        wp.launch(_tp_div_eps, dim=(n, n, n),
                  inputs=[self.us, self.vs, self.ws,
                          self.eps_x, self.eps_y, self.eps_z, self.rhs,
                          f64(self.rho_f / (h * dt))], device=self.device)
        # pressure INCREMENT (phi -> 0 at steady state; zero initial guess)
        phi_sol, info = self.poisson.solve(self.rhs, p0=None, tol=p_tol,
                                           max_cycles=p_max_cycles)
        wp.copy(self.phi, phi_sol)

        c = f64(dt / (self.rho_f * h))
        wp.launch(_tp_correct_u, dim=(n + 1, n, n),
                  inputs=[self.u, self.us, self.phi, self.den_x, c, n],
                  device=self.device)
        wp.launch(_tp_correct_v, dim=(n, n + 1, n),
                  inputs=[self.v, self.vs, self.phi, self.den_y, c,
                          f64(self.u_s), n], device=self.device)
        wp.launch(_tp_correct_w, dim=(n, n, n + 1),
                  inputs=[self.w, self.ws, self.phi, self.den_z, c, n],
                  device=self.device)
        wp.launch(_tp_accumulate, dim=(n, n, n),
                  inputs=[self.p, self.phi], device=self.device)
        return info

    # -- march to steady state ------------------------------------------------
    def run_to_steady(self, steady_tol=1e-7, max_steps=100000,
                      check_every=100, verbose=False):
        v_prev = self.v.numpy().copy()
        res = float("inf")
        step = 0
        while step < max_steps:
            for _ in range(check_every):
                self.step()
            step += check_every
            vn = self.v.numpy()
            dv = np.max(np.abs(vn - v_prev))
            window = check_every * self.dt * max(abs(self.u_s), 1e-12)
            res = dv / window
            v_prev = vn.copy()
            if verbose:
                print(f"step {step:7d}  unsteady-residual {res:.3e}")
            if res < steady_tol:
                break
        return {"steps": step, "residual": res, "dt": self.dt}

    # -- diagnostics ------------------------------------------------------------
    def pressure_profile(self):
        """Column-averaged p(y) at cell centres [Pa] (outlet face = 0)."""
        return self.p.numpy().mean(axis=(0, 2))

    def axial_velocity_profile(self):
        """Column-averaged v(y) at the y-faces."""
        return self.v.numpy().mean(axis=(0, 2))

    def superficial_flux_profile(self):
        """Column-averaged eps_f * v at the y-faces -- constant (= u_s) at
        an exactly mass-conserving steady state."""
        ey = self.eps_y.numpy()
        return (ey * self.v.numpy()).mean(axis=(0, 2))
