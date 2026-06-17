"""Two-way unresolved CFD-DEM coupling (stream C, sprint-3 rung #4 / MVP).

Closes the loop between the DEM solver and the two-phase fluid solver
(simtalks.fluid.two_phase.TwoPhaseFluid3D) through the FieldPlugin hook:

    P2G   particles -> cell porosity eps and particle-velocity field v_p
          (volume-weighted), written device-side into the fluid solver;
    CFD   one fluid step every ``n_sub`` DEM steps (subcycling: the fluid
          time step IS n_sub * dt_DEM, asserted at runtime);
    G2P   per-particle fluid force at every DEM step from the latest
          fluid state:  F_i = betaF * V_p * (u_f - v_i)  -  V_p grad p,
          injected at post_force (the pressure-gradient term carries
          buoyancy, Anderson-Jackson set-II).

Architecture-redline compliance:
  - P2G is ATOMIC-FREE for all floating-point fields: each fluid cell
    GATHERS the particles whose centres fall in its box via the hash grid
    the mechanical step already built (deterministic traversal order ->
    bit-level reproducible, T0-16 discipline); only the loud porosity
    clamp counter uses an integer atomic (order-independent).
  - G-6: the per-particle Gidaspow coefficient betaF = beta/(1-eps) is
    implemented in its MULTIPLICATIVE form (beta carries (1-eps) in both
    branches, so the quotient is algebraically division-free) -- no
    (1-eps) denominator anywhere, exactly where fluidised beds live
    (eps -> 1 dilute tails).
  - G-1: zero host round-trips in the per-step path; G-2: closure
    constants + fluid properties live in a wp.array parameter block
    (calibration leaves); G-4: slip speed floored before length/pow.

v1 scope (documented):
  - CIC (trilinear) volume splitting both ways: a particle's volume is
    shared over its 8 neighbouring cells with position-continuous weights
    (PCM cell-jump steps in eps were measured to shock the pressure field
    when a lattice layer crossed a cell face), and the fluid quantities
    are sampled back with the same trilinear basis (analytic gradient for
    the pressure force); out-of-domain weights fold into boundary cells
    (volume-conserving near walls);
  - the DEM box must lie inside the fluid domain [lo, lo+L]^3; particles
    outside are clamped to the boundary cell (loud counter);
  - momentum exchange is conservative at closure level: the fluid sees
    the SAME Gidaspow closure through (eps, v_p) that the particles feel
    through betaF -- exact discrete action=reaction bookkeeping between
    the phases (a shared exchange-field formulation) is the next
    refinement.

Provenance: see register #30 (Gidaspow 1994; Anderson & Jackson 1967;
PCM mapping per Zhu et al. 2007 review; subcycling is standard
unresolved CFD-DEM practice, e.g. Tsuji, Kawaguchi & Tanaka 1993).
"""

import numpy as np
import warp as wp

from ..core.plugins import FieldPlugin
from ..particle.engine import INACTIVE

SPEED_FLOOR = 1.0e-9      # m/s; same G-4 floor as the other drag kernels


@wp.kernel
def _p2g_gather(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    lo: wp.vec3,
    h: float,
    n: int,
    eps_min: float,
    eps_field: wp.array3d(dtype=wp.float64),
    vp_x: wp.array3d(dtype=wp.float64),
    vp_y: wp.array3d(dtype=wp.float64),
    vp_z: wp.array3d(dtype=wp.float64),
    clamped: wp.array(dtype=wp.int32),
):
    # CIC (trilinear) volume splitting, gather form: a particle's volume is
    # shared over its 8 neighbouring cells with weights continuous in the
    # particle position -- no porosity steps when particles cross cell
    # boundaries (the PCM failure mode), and the field is C0 in particle
    # positions (E-stream friendly).  Coordinates are clamped to the
    # cell-centre lattice, which folds out-of-domain weights back into the
    # boundary cell (volume-conserving near walls).
    i, j, k = wp.tid()
    centre = lo + wp.vec3((float(i) + 0.5) * h,
                          (float(j) + 0.5) * h,
                          (float(k) + 0.5) * h)

    solid = float(0.0)
    mx = float(0.0)
    my = float(0.0)
    mz = float(0.0)
    # deterministic hash-grid traversal (atomic-free); radius sqrt(3) h
    # covers every particle with nonzero trilinear weight for this cell
    query = wp.hash_grid_query(grid, centre, 1.7321 * h)
    p = int(0)
    nm1 = float(n - 1)
    while wp.hash_grid_query_next(query, p):
        if (flags[p] & INACTIVE) == 0:
            xp = x[p]
            # cell-centre coordinates, clamped (boundary folding)
            sx = wp.clamp((xp[0] - lo[0]) / h - 0.5, 0.0, nm1)
            sy = wp.clamp((xp[1] - lo[1]) / h - 0.5, 0.0, nm1)
            sz = wp.clamp((xp[2] - lo[2]) / h - 0.5, 0.0, nm1)
            wx = 1.0 - wp.abs(sx - float(i))
            wy = 1.0 - wp.abs(sy - float(j))
            wz = 1.0 - wp.abs(sz - float(k))
            if wx > 0.0 and wy > 0.0 and wz > 0.0:
                r = radius[p]
                vol = ((4.0 / 3.0) * 3.14159265358979 * r * r * r
                       * wx * wy * wz)
                solid += vol
                vp = v[p]
                mx += vol * vp[0]
                my += vol * vp[1]
                mz += vol * vp[2]

    vcell = h * h * h
    e = 1.0 - solid / vcell
    if e < eps_min:
        e = eps_min
        wp.atomic_add(clamped, 0, 1)   # loud, integer (order-independent)
    if e > 1.0:
        e = 1.0
    eps_field[i, j, k] = wp.float64(e)
    if solid > 0.0:
        vp_x[i, j, k] = wp.float64(mx / solid)
        vp_y[i, j, k] = wp.float64(my / solid)
        vp_z[i, j, k] = wp.float64(mz / solid)
    else:
        vp_x[i, j, k] = wp.float64(0.0)
        vp_y[i, j, k] = wp.float64(0.0)
        vp_z[i, j, k] = wp.float64(0.0)


@wp.kernel
def _g2p_drag(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    f: wp.array(dtype=wp.vec3),
    re_p: wp.array(dtype=float),
    eps_field: wp.array3d(dtype=wp.float64),
    uf: wp.array3d(dtype=wp.float64),
    vf: wp.array3d(dtype=wp.float64),
    wf: wp.array3d(dtype=wp.float64),
    pf: wp.array3d(dtype=wp.float64),
    lo: wp.vec3,
    inv_h: float,
    n: int,
    params: wp.array(dtype=float),
):
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        re_p[i] = 0.0
        return
    # trilinear (CIC) sampling on the cell-centre lattice, coordinates
    # clamped (consistent with the P2G folding); fields are then C0 in the
    # particle position -- no force steps at cell boundaries
    nm1 = float(n - 1)
    sx = wp.clamp((x[i][0] - lo[0]) * inv_h - 0.5, 0.0, nm1)
    sy = wp.clamp((x[i][1] - lo[1]) * inv_h - 0.5, 0.0, nm1)
    sz = wp.clamp((x[i][2] - lo[2]) * inv_h - 0.5, 0.0, nm1)
    bi = wp.min(int(wp.floor(sx)), n - 2)
    bj = wp.min(int(wp.floor(sy)), n - 2)
    bk = wp.min(int(wp.floor(sz)), n - 2)
    fx = sx - float(bi)
    fy = sy - float(bj)
    fz = sz - float(bk)

    e = float(0.0)
    ux = float(0.0)
    uy = float(0.0)
    uz = float(0.0)
    gx = float(0.0)
    gy = float(0.0)
    gz = float(0.0)
    for di in range(2):
        wxi = 1.0 - fx
        sxi = -1.0
        if di == 1:
            wxi = fx
            sxi = 1.0
        for dj in range(2):
            wyj = 1.0 - fy
            syj = -1.0
            if dj == 1:
                wyj = fy
                syj = 1.0
            for dk in range(2):
                wzk = 1.0 - fz
                szk = -1.0
                if dk == 1:
                    wzk = fz
                    szk = 1.0
                ci = bi + di
                cj = bj + dj
                ck = bk + dk
                w8 = wxi * wyj * wzk
                e += w8 * float(eps_field[ci, cj, ck])
                ux += w8 * 0.5 * float(uf[ci, cj, ck] + uf[ci + 1, cj, ck])
                uy += w8 * 0.5 * float(vf[ci, cj, ck] + vf[ci, cj + 1, ck])
                uz += w8 * 0.5 * float(wf[ci, cj, ck] + wf[ci, cj, ck + 1])
                pv = float(pf[ci, cj, ck])
                # analytic gradient of the trilinear interpolant
                gx += sxi * wyj * wzk * pv * inv_h
                gy += wxi * syj * wzk * pv * inv_h
                gz += wxi * wyj * szk * pv * inv_h

    mu_f = params[6]
    rho_f = params[7]
    urel = wp.vec3(ux, uy, uz) - v[i]
    speed = wp.max(wp.length(urel), SPEED_FLOOR)   # G-4

    r = radius[i]
    d = 2.0 * r
    re = e * rho_f * d * speed / mu_f
    re_p[i] = re

    # Gidaspow betaF = beta/(1-eps), multiplicative form (G-6: no (1-eps)
    # denominator; both branches carry the factor analytically)
    betaf = float(0.0)
    if e < 0.8:
        betaf = (params[0] * (1.0 - e) * mu_f / (e * d * d)
                 + params[1] * rho_f * speed / d)
    elif re < 1000.0:
        # pre-cancelled Wen-Yu (E-INFO-2): 0.75*(24/re)*rho_f*speed/d folds
        # to 18 mu/d^2, so the 24/re * speed cancellation never forms in
        # fp32 -> no catastrophic adjoint cancellation for the 4b inversion
        betaf = (18.0 * mu_f / (d * d)
                 * (1.0 + params[2] * wp.pow(re, params[3]))
                 * wp.pow(e, -params[4]))
    else:
        betaf = 0.75 * params[5] * e * rho_f * speed / d * wp.pow(e, -params[4])

    vol = (4.0 / 3.0) * 3.14159265358979 * r * r * r
    fd = betaf * vol * urel - vol * wp.vec3(gx, gy, gz)
    f[i] = f[i] + fd


class FluidDEMCoupling(FieldPlugin):
    """Two-way CFD-DEM coupling plugin (P2G porosity/velocity, subcycled
    fluid step, G2P drag + pressure-gradient force).

    Parameters
    ----------
    fluid : TwoPhaseFluid3D
        The fluid solver; its domain is [lo, lo + fluid.L]^3 and its dt is
        OVERWRITTEN to n_sub * dt_DEM on the first step (asserted constant
        afterwards).
    lo : 3-tuple
        Fluid-domain origin in DEM coordinates.
    n_sub : int
        DEM substeps per fluid step.
    eps_min : float
        Porosity clamp floor (clamps counted, never silent).
    """

    name = "fluid_dem_coupling"

    def __init__(self, fluid, lo=(0.0, 0.0, 0.0), n_sub=20, eps_min=0.35):
        if n_sub < 1:
            raise ValueError("n_sub must be >= 1")
        self.fluid = fluid
        self.lo = wp.vec3(*[float(c) for c in lo])
        self.n_sub = int(n_sub)
        self.eps_min = float(eps_min)
        self._dt_dem = None
        self._count = 0
        # G-2 calibration leaves: share the fluid solver's OWN params block
        # so the G2P particle force and the fluid-side beta read identical
        # Gidaspow constants -- recalibrating a leaf (case 4b drag inversion)
        # stays consistent across both phases (E-INFO-1).
        self.params = fluid.params
        self._clamped = wp.zeros(1, dtype=wp.int32, device=fluid.device)

    def register_fields(self, sim):
        if sim.device != self.fluid.device:
            raise ValueError("sim and fluid must live on the same device")
        sim.add_field("cfd_re_p", dtype=float, default=0.0)

    # -- hooks ---------------------------------------------------------------
    def post_force(self, sim, dt):
        fl = self.fluid
        if self._dt_dem is None:
            self._dt_dem = float(dt)
            fl.dt = self.n_sub * float(dt)      # fluid step = n_sub DEM steps
        elif abs(dt - self._dt_dem) > 1e-15:
            raise RuntimeError(
                f"DEM dt changed ({self._dt_dem} -> {dt}); the fluid "
                f"subcycle ratio would silently drift -- reattach instead")

        if self._count % self.n_sub == 0:
            n = fl.n
            wp.launch(_p2g_gather, dim=(n, n, n),
                      inputs=[sim.grid.id, sim.x, sim.v, sim.radius,
                              sim.flags, self.lo, fl.h, n, self.eps_min,
                              fl.eps, fl.vp_cx, fl.vp_cy, fl.vp_cz,
                              self._clamped],
                      device=sim.device)
            fl.refresh_porosity()
            fl.step()
        self._count += 1

        wp.launch(_g2p_drag, dim=sim.n,
                  inputs=[sim.x, sim.v, sim.radius, sim.flags, sim.f,
                          sim.cfd_re_p, fl.eps, fl.u, fl.v, fl.w, fl.p,
                          self.lo, 1.0 / fl.h, fl.n, self.params],
                  device=sim.device)

    # -- diagnostics -----------------------------------------------------------
    def clamp_count(self):
        """Porosity clamps since attach (loud, never silent)."""
        return int(self._clamped.numpy()[0])

    def reynolds(self, sim):
        """Per-particle Reynolds number from the last step (numpy)."""
        return sim.cfd_re_p.numpy()
