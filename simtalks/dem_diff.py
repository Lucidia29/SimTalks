"""Differentiable-ready DEM forward for contact-parameter calibration (B-line
S1-prep, MULTIPHYSICS_OVERNIGHT §流B). Mirrors simtalks/solid/fem_diff.py.

Generalizes case4a (E's PoC-2 repose->mu_r, scripts/showcase/_repose_sim.py,
green) along two axes the calibration family needs:

  1. PARAMETER LEAF theta = (mu_s, mu_r, e): all three contact parameters live
     in ONE calibratable `wp.array` (`requires_grad` settable) READ IN-KERNEL.
     case4a baked beta=0.4 and mu_s=0.5 and calibrated mu_r only; here the
     restitution e is a leaf too — beta(e) is derived in-kernel (smooth) so
     d(obs)/d(e) will flow once E adds the adjoint. Nothing is a Python float
     inside the kernel.
  2. OBSERVABLES + an honest finding. Three are provided: repose angle
     (moment-cone), coordination number Z, packing fraction phi. The spec asked
     for a definition-ROBUST observable (Z/phi) over the definition-SENSITIVE
     repose angle (case4a lesson). Building it surfaced the deeper truth: a
     single settled granular configuration is CHAOTIC in theta (sensitive
     dependence — finding E-14), so the bulk observables' single-config finite-
     difference gradient is microstructure NOISE, *because* their theta-signal
     is weak (the bed height barely moves). The repose angle is "sensitive"
     precisely because it has STRONG theta-signal, which makes its gradient
     CLEAN once the chaos is averaged out. So:
       - the clean per-trajectory gradient is the autodiff adjoint (E's S2,
         along ONE soft-capped trajectory — no microstructure resampling);
       - the finite-difference GOLDEN must ENSEMBLE-average over seeds
         (dem_forward_ensemble) to cancel the chaos -> stable, physical signs;
       - repose (fixed moment-cone estimator) is the strong-signal default; Z
         and phi are definition-robust but weak-signal alternatives.

Physics is the validated PoC-2 kernel verbatim (Hertz normal + Mindlin
tangential history + EPSD rolling), symplectic Euler, step-double-buffered
state (G-3, write s+1), sqrt(delta) damping/stiffness floor (E-13/G-4), and the
soft Coulomb/EPSD cap (q>0) that makes the contact gradient usable. The
adjoint itself (穿接触不连续: dissipative-phase tape window + given-pair-set)
is E's S2 — this module exposes `step()`, the params leaf, and a deterministic
forward + observable for Codex's double-blind finite-difference golden.

Does NOT touch simtalks/sim.py (A) or simtalks/calibration.py (A's G-line). A
later wires a contact-calibration observable family into calibration.py.
"""
import math

import numpy as np
import warp as wp

wp.init()

# -- fixed scenario constants (simtalks conventions; calibration sweeps theta,
#    not these) ----------------------------------------------------------------
R = 0.005                       # particle radius [m]
RHO = 2500.0                    # density [kg/m^3]
M = 4.0 / 3.0 * math.pi * R ** 3 * RHO
INV_M = 1.0 / M
INV_I = 1.0 / (0.4 * M * R * R)            # solid sphere
E_MAT = 1.0e6                   # soft Young's modulus -> workable dt [Pa]
NU = 0.3
E_STAR = E_MAT / (2.0 * (1.0 - NU * NU))
G_MAT = E_MAT / (2.0 * (1.0 + NU))
G_STAR = G_MAT / (2.0 * (2.0 - NU))
GRAV = 9.81
M_EFF_PP = 0.5 * M
R_EFF_PP = 0.5 * R
DT = 1.0e-4
DELTA_FLOOR = 1.0e-3 * R         # sqrt regularization for kt/damping (E-13)
MARGIN = 1.0 * R                 # candidate margin (claim cut 2R+MARGIN);
                                 # per-segment displacement guard is MARGIN/2
PRUNE_CUT = 2.0 * R + 1.3 * MARGIN
K_REBUILD = 10
SLOTS_PER_PARTICLE = 10
SOFT_Q = 8.0                     # soft Coulomb/EPSD cap exponent (PoC-2 recipe)
Z_RAMP = 0.25 * DELTA_FLOOR      # coordination smooth-indicator ramp width [m]

# theta leaf layout
I_MU_S, I_MU_R, I_E = 0, 1, 2
E_FLOOR, E_CEIL = 0.05, 0.999    # restitution clamp for a bounded beta(e)


# --------------------------------------------------------------------------
# in-kernel helpers
# --------------------------------------------------------------------------
@wp.func
def beta_from_e(e_in: float) -> float:
    """Hertz damping factor from restitution, in-kernel so e is a leaf:
    beta = -ln(e)/sqrt(ln^2 e + pi^2)  (standard log-restitution map). e is
    clamped to [E_FLOOR, E_CEIL] so the log and the adjoint stay bounded."""
    e = wp.clamp(e_in, E_FLOOR, E_CEIL)
    le = wp.log(e)
    return -le / wp.sqrt(le * le + 9.869604401089358)   # pi^2


@wp.func
def cap_scale(mag: float, cap: float, q: float) -> float:
    """Scale s with capped_vec = raw_vec*s. q<=0 hard clamp; q>0 smooth-min
    (overflow-stable, identical function both sides) — PoC-2 verbatim."""
    if cap <= 1.0e-12:
        return 0.0
    if mag <= 1.0e-12:
        return 1.0
    if q <= 0.0:
        if mag > cap:
            return cap / mag
        return 1.0
    t = mag / cap
    if t > 1.0:
        u = 1.0 / t
        return u * wp.pow(1.0 + wp.pow(u, q), -1.0 / q)
    return wp.pow(1.0 + wp.pow(t, q), -1.0 / q)


# --------------------------------------------------------------------------
# force + integrate kernels (theta = params[mu_s, mu_r, e] read in-kernel)
# --------------------------------------------------------------------------
@wp.kernel
def pair_forces(
    x: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    w: wp.array2d(dtype=wp.vec3),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    pi_arr: wp.array(dtype=wp.int32),
    pj_arr: wp.array(dtype=wp.int32),
    params: wp.array(dtype=float),          # theta leaf [mu_s, mu_r, e]
    f: wp.array2d(dtype=wp.vec3),
    tq: wp.array2d(dtype=wp.vec3),
    s: int,
    rad: float, m_eff: float, r_eff: float,
    e_star: float, g_star: float,
    soft_q: float, dfloor: float, dt: float,
):
    p = wp.tid()
    i = int(pi_arr[p])
    j = int(pj_arr[p])
    xi_new = wp.vec3(0.0, 0.0, 0.0)
    th_new = wp.vec3(0.0, 0.0, 0.0)
    if i >= 0:
        d = x[s, i] - x[s, j]
        dist = wp.length(d)
        delta = 2.0 * rad - dist
        if delta > 0.0 and dist > 1.0e-9:
            beta = beta_from_e(params[I_E])
            n = d / dist
            vrel = v[s, i] - v[s, j] - wp.cross(w[s, i] * rad + w[s, j] * rad, n)
            vn = wp.dot(vrel, n)
            vt = vrel - vn * n
            k_hz = 4.0 / 3.0 * e_star * wp.sqrt(r_eff * delta)
            d_reg = wp.max(delta, dfloor)
            k_dmp = 4.0 / 3.0 * e_star * wp.sqrt(r_eff * d_reg)
            fn = k_hz * delta - beta * wp.sqrt(m_eff * k_dmp) * vn
            kt = 8.0 * g_star * wp.sqrt(r_eff * d_reg)
            fvec = fn * n
            fn_pos = wp.max(fn, 0.0)
            xi = xi_t[s, p]
            xi = xi - wp.dot(xi, n) * n + vt * dt
            ft = -kt * xi
            sc = cap_scale(wp.length(ft), params[I_MU_S] * fn_pos, soft_q)
            ft = ft * sc
            xi_new = xi * sc
            fvec = fvec + ft
            arm = rad - 0.5 * delta
            ti = wp.cross(-arm * n, ft)
            tj = wp.cross(arm * n, -ft)
            th = th_r[s, p]
            w_rel = w[s, i] - w[s, j]
            w_roll = w_rel - wp.dot(w_rel, n) * n
            th = th - wp.dot(th, n) * n + w_roll * dt
            k_r = kt * r_eff * r_eff
            mv = -k_r * th
            scr = cap_scale(wp.length(mv), params[I_MU_R] * r_eff * fn_pos, soft_q)
            mv = mv * scr
            th_new = th * scr
            ti = ti + mv
            tj = tj - mv
            wp.atomic_add(f, s, i, fvec)
            wp.atomic_add(f, s, j, -fvec)
            wp.atomic_add(tq, s, i, ti)
            wp.atomic_add(tq, s, j, tj)
    xi_t[s + 1, p] = xi_new
    th_r[s + 1, p] = th_new


@wp.kernel
def plane_integrate(
    x: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    w: wp.array2d(dtype=wp.vec3),
    xi_p: wp.array2d(dtype=wp.vec3),
    th_p: wp.array2d(dtype=wp.vec3),
    params: wp.array(dtype=float),
    f: wp.array2d(dtype=wp.vec3),
    tq: wp.array2d(dtype=wp.vec3),
    s: int,
    rad: float, m_part: float,
    e_star: float, g_star: float,
    soft_q: float, dfloor: float, r_box: float,
    inv_m: float, inv_i: float, g: float, dt: float,
):
    i = wp.tid()
    xi_new = wp.vec3(0.0, 0.0, 0.0)
    th_new = wp.vec3(0.0, 0.0, 0.0)
    ftot = f[s, i]
    ttot = tq[s, i]
    beta = beta_from_e(params[I_E])
    # cylindrical confining wall (frictionless normal Hertz, inward normal):
    # turns the gravity-driven collapse into a multi-layer packed bed so the
    # coordination/packing observables are robust (a free heap of few hundred
    # spheres is a near-monolayer)
    rho = wp.sqrt(x[s, i][0] * x[s, i][0] + x[s, i][1] * x[s, i][1])
    dwall = rad - (r_box - rho)
    if dwall > 0.0 and rho > 1.0e-9:
        nw = wp.vec3(-x[s, i][0] / rho, -x[s, i][1] / rho, 0.0)
        vnw = wp.dot(v[s, i], nw)
        kw = 4.0 / 3.0 * e_star * wp.sqrt(rad * dwall)
        dwr = wp.max(dwall, dfloor)
        kwd = 4.0 / 3.0 * e_star * wp.sqrt(rad * dwr)
        ftot = ftot + (kw * dwall - beta * wp.sqrt(m_part * kwd) * vnw) * nw
    delta = rad - x[s, i][2]
    if delta > 0.0:
        n = wp.vec3(0.0, 0.0, 1.0)
        vrel = v[s, i] - wp.cross(w[s, i] * rad, n)
        vn = wp.dot(vrel, n)
        vt = vrel - vn * n
        k_hz = 4.0 / 3.0 * e_star * wp.sqrt(rad * delta)
        d_reg = wp.max(delta, dfloor)
        k_dmp = 4.0 / 3.0 * e_star * wp.sqrt(rad * d_reg)
        fn = k_hz * delta - beta * wp.sqrt(m_part * k_dmp) * vn
        kt = 8.0 * g_star * wp.sqrt(rad * d_reg)
        ftot = ftot + fn * n
        fn_pos = wp.max(fn, 0.0)
        xi = xi_p[s, i]
        xi = xi - wp.dot(xi, n) * n + vt * dt
        ft = -kt * xi
        sc = cap_scale(wp.length(ft), params[I_MU_S] * fn_pos, soft_q)
        ft = ft * sc
        xi_new = xi * sc
        ftot = ftot + ft
        arm = rad - 0.5 * delta
        ttot = ttot + wp.cross(-arm * n, ft)
        th = th_p[s, i]
        w_roll = w[s, i] - wp.dot(w[s, i], n) * n
        th = th - wp.dot(th, n) * n + w_roll * dt
        k_r = kt * rad * rad
        mv = -k_r * th
        scr = cap_scale(wp.length(mv), params[I_MU_R] * rad * fn_pos, soft_q)
        mv = mv * scr
        th_new = th * scr
        ttot = ttot + mv
    xi_p[s + 1, i] = xi_new
    th_p[s + 1, i] = th_new
    vi = v[s, i] + (ftot * inv_m + wp.vec3(0.0, 0.0, -g)) * dt
    v[s + 1, i] = vi
    x[s + 1, i] = x[s, i] + vi * dt
    w[s + 1, i] = w[s, i] + ttot * inv_i * dt


# --------------------------------------------------------------------------
# observables (device-side; differentiable-friendly)
# --------------------------------------------------------------------------
@wp.kernel
def coordination_accum(
    x: wp.array2d(dtype=wp.vec3),
    pi_arr: wp.array(dtype=wp.int32),
    pj_arr: wp.array(dtype=wp.int32),
    s: int, rad: float, ramp: float,
    z_acc: wp.array(dtype=float),
):
    """Smooth contact count over candidate pairs: w(delta) ramps 0->1 over
    [0, ramp]. Sum of 2*w (both partners) accumulated; Z = sum/N downstream.
    Smooth so the finite-difference golden (and a future adjoint) see a
    meaningful d Z / d theta instead of an integer step."""
    p = wp.tid()
    i = int(pi_arr[p])
    j = int(pj_arr[p])
    if i >= 0:
        dist = wp.length(x[s, i] - x[s, j])
        delta = 2.0 * rad - dist
        wgt = wp.clamp(delta / ramp, 0.0, 1.0)
        if wgt > 0.0:
            wp.atomic_add(z_acc, 0, 2.0 * wgt)


@wp.kernel
def sum_xy(x: wp.array2d(dtype=wp.vec3), s: int, acc: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(acc, 0, x[s, i][0])
    wp.atomic_add(acc, 1, x[s, i][1])


@wp.kernel
def sum_moments(x: wp.array2d(dtype=wp.vec3), s: int,
                cent: wp.array(dtype=float), acc2: wp.array(dtype=float)):
    i = wp.tid()
    dx = x[s, i][0] - cent[0]
    dy = x[s, i][1] - cent[1]
    wp.atomic_add(acc2, 0, x[s, i][2])
    wp.atomic_add(acc2, 1, dx * dx + dy * dy)


@wp.kernel
def finalize_alpha(acc2: wp.array(dtype=float), n_inv: float,
                   cent_acc: wp.array(dtype=float),
                   alpha_out: wp.array(dtype=float)):
    zb = acc2[0] * n_inv
    rho2 = acc2[1] * n_inv
    alpha_out[0] = wp.atan2(4.0 * zb, wp.sqrt(10.0 / 3.0 * rho2))


@wp.kernel
def finalize_centroid(acc: wp.array(dtype=float), n_inv: float,
                      cent: wp.array(dtype=float)):
    cent[0] = acc[0] * n_inv
    cent[1] = acc[1] * n_inv


# --------------------------------------------------------------------------
# host-side candidate pair table (int bookkeeping only — not differentiated)
# --------------------------------------------------------------------------
class _PairTable:
    """Persistent candidate-pair slots; claim/prune at segment boundaries
    (PoC-2 verbatim). Pair membership is a discrete bookkeeping choice held
    fixed across each segment — the given-pair-set the adjoint differentiates
    within."""

    def __init__(self, n, capacity):
        self.n, self.cap = n, capacity
        self.slot_of = {}
        self.free = list(range(capacity - 1, -1, -1))
        self.pi = np.full(capacity, -1, dtype=np.int32)
        self.pj = np.full(capacity, -1, dtype=np.int32)
        self.peak = 0

    def update(self, pos, claim_cut, prune_cut):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff * diff).sum(axis=2))
        iu, ju = np.triu_indices(self.n, k=1)
        dd = dist[iu, ju]
        cand = {(int(a), int(b)) for a, b in zip(iu[dd < claim_cut],
                                                 ju[dd < claim_cut])}
        for key in [k for k in self.slot_of if dist[k[0], k[1]] > prune_cut]:
            sl = self.slot_of.pop(key)
            self.pi[sl] = -1
            self.pj[sl] = -1
            self.free.append(sl)
        for key in sorted(cand - self.slot_of.keys()):
            if not self.free:
                raise RuntimeError(
                    f"_PairTable overflow: capacity {self.cap} exhausted -- "
                    "raise SLOTS_PER_PARTICLE")
            sl = self.free.pop()
            self.slot_of[key] = sl
            self.pi[sl], self.pj[sl] = key[0], key[1]
        self.peak = max(self.peak, len(self.slot_of))
        return self.pi.copy(), self.pj.copy()


def build_column(n_target, r_box, r, seed=42, pitch=1.05, dz_fac=1.15,
                 jitter=0.04, lift=2.0 * R):
    """Loose jittered cylindrical column of `n_target` sphere centres that FITS
    inside r_box (centres within r_box - 1.05 r) and settles under gravity into
    a multi-layer packed bed. Deterministic given seed. Vertical pitch > 1 so
    the bed compacts (no large free-fall -> the segment margin stays satisfied)."""
    rng = np.random.default_rng(seed)
    d = 2.0 * r
    r_fill = r_box - 1.05 * r
    pts = []
    z = r + lift
    while len(pts) < n_target:
        n_rings = int(r_fill / (pitch * d)) + 1
        for mring in range(n_rings):
            rho = mring * pitch * d
            if rho > r_fill:
                continue
            n_in = 1 if mring == 0 else max(1, int(2.0 * math.pi * rho / (pitch * d)))
            phase = rng.uniform(0.0, 2.0 * math.pi)
            for kk in range(n_in):
                if len(pts) >= n_target:
                    break
                ang = phase + 2.0 * math.pi * kk / n_in
                jx, jy = rng.uniform(-jitter * d, jitter * d, size=2)
                jz = rng.uniform(0.0, jitter * d)
                pts.append([rho * math.cos(ang) + jx,
                            rho * math.sin(ang) + jy, z + jz])
        z += dz_fac * d
    return np.asarray(pts[:n_target], dtype=np.float32)


def build_cone(r, theta0_deg, base_radius, seed=42, pitch=1.03, dz_fac=0.92,
               jitter=0.02, lift=2.5 * R):
    """Jittered layered cone of sphere centres at a super-critical angle that
    collapses to a heap (PoC-2 verbatim). Deterministic given seed."""
    rng = np.random.default_rng(seed)
    d = 2.0 * r
    tan0 = math.tan(math.radians(theta0_deg))
    pts = []
    layer, z = 0, r
    while True:
        rk = base_radius - (z - r) / tan0
        if rk < 0.55 * d:
            if layer > 0:
                pts.append([0.0, 0.0, z])
            break
        n_rings = int(rk / (pitch * d)) + 1
        for mring in range(n_rings):
            rho = mring * pitch * d
            if rho > rk:
                continue
            n_in_ring = 1 if mring == 0 else int(2.0 * math.pi * rho / (pitch * d))
            phase = rng.uniform(0.0, 2.0 * math.pi)
            for kk in range(n_in_ring):
                ang = phase + 2.0 * math.pi * kk / n_in_ring
                jx, jy = rng.uniform(-jitter * d, jitter * d, size=2)
                jz = rng.uniform(0.0, jitter * d)
                pts.append([rho * math.cos(ang) + jx,
                            rho * math.sin(ang) + jy, z + jz])
        z += dz_fac * d
        layer += 1
    pts = np.asarray(pts, dtype=np.float32)
    pts[:, 2] += lift
    return pts


# --------------------------------------------------------------------------
# DiffDemForward — the S1 package (mirror DiffFemForward)
# --------------------------------------------------------------------------
class DiffDemForward:
    """Differentiable-ready DEM heap forward with a (mu_s, mu_r, e) leaf.

    forward(theta) drops a super-critical cone of mono spheres onto a plane,
    relaxes under gravity, and reads a macroscopic observable at rest:
      observable_coordination()  mean smooth coordination number Z (ROBUST)
      observable_repose()        moment-cone repose angle [rad] (SENSITIVE)

    State is step-indexed (steps+1, .) and double-buffered (write s+1) so E can
    wrap `step()` in a wp.Tape. `params` is the calibratable wp.array leaf.
    """

    def __init__(self, x0, steps, *, mu_s, mu_r, e, r_box, soft_q=SOFT_Q,
                 requires_grad=False, device=None):
        x0 = np.ascontiguousarray(x0, np.float32)
        self.n = int(x0.shape[0])
        self.steps = int(steps)
        self.cap = self.n * SLOTS_PER_PARTICLE
        self.soft_q = float(soft_q)
        self.r_box = float(r_box)
        self.device = device
        self._x0 = x0.copy()
        g = dict(dtype=wp.vec3, requires_grad=requires_grad, device=device)
        ss, ps = (self.steps + 1, self.n), (self.steps + 1, self.cap)
        self.x = wp.zeros(ss, **g)
        self.v = wp.zeros(ss, **g)
        self.w = wp.zeros(ss, **g)
        self.f = wp.zeros(ss, **g)
        self.tq = wp.zeros(ss, **g)
        self.xi_t = wp.zeros(ps, **g)
        self.th_r = wp.zeros(ps, **g)
        self.xi_p = wp.zeros(ss, **g)
        self.th_p = wp.zeros(ss, **g)
        # the calibratable parameter leaf
        self.params = wp.array(np.array([mu_s, mu_r, e], np.float32),
                               dtype=float, requires_grad=requires_grad,
                               device=device)
        wp.copy(self.x, wp.array(x0, dtype=wp.vec3, device=device), 0, 0, self.n)
        self._table = _PairTable(self.n, self.cap)
        self._pi = None
        self._pj = None
        self.pairs_peak = 0
        self.margin_worst = 0.0
        self._last_pos = None

    def set_params(self, mu_s, mu_r, e):
        self.params = wp.array(np.array([mu_s, mu_r, e], np.float32),
                               dtype=float,
                               requires_grad=self.params.requires_grad,
                               device=self.device)

    def _rebuild(self, s):
        pos = self.x.numpy()[s]
        if self._last_pos is not None:
            disp = float(np.linalg.norm(pos - self._last_pos, axis=1).max())
            self.margin_worst = max(self.margin_worst, disp)
            if disp > 0.5 * MARGIN:
                raise RuntimeError(
                    f"margin violated at step {s}: max seg displacement "
                    f"{disp:.2e} > MARGIN/2 {0.5 * MARGIN:.2e}")
        self._last_pos = pos
        pi_np, pj_np = self._table.update(pos, 2.0 * R + MARGIN, PRUNE_CUT)
        self._pi = wp.array(pi_np, dtype=wp.int32, device=self.device)
        self._pj = wp.array(pj_np, dtype=wp.int32, device=self.device)

    def step(self, s, dt=DT, k_rebuild=K_REBUILD):
        """One symplectic-Euler step s -> s+1 (device-only; the adjoint reuses
        this). Pair set frozen within each k_rebuild segment."""
        if s % k_rebuild == 0:
            self._rebuild(s)
        wp.launch(pair_forces, dim=self.cap, device=self.device,
                  inputs=[self.x, self.v, self.w, self.xi_t, self.th_r,
                          self._pi, self._pj, self.params, self.f, self.tq, s,
                          R, M_EFF_PP, R_EFF_PP, E_STAR, G_STAR,
                          self.soft_q, DELTA_FLOOR, dt])
        wp.launch(plane_integrate, dim=self.n, device=self.device,
                  inputs=[self.x, self.v, self.w, self.xi_p, self.th_p,
                          self.params, self.f, self.tq, s,
                          R, M, E_STAR, G_STAR, self.soft_q, DELTA_FLOOR,
                          self.r_box, INV_M, INV_I, GRAV, dt])

    def run_to_rest(self, dt=DT):
        for s in range(self.steps):
            self.step(s, dt)
        return {"steps": self.steps, "ke_per_particle": self.ke_per_particle(),
                "pairs_peak": self._table.peak,
                "margin_worst_frac": self.margin_worst / (0.5 * MARGIN)}

    # -- observables (small readback) --------------------------------------
    def ke_per_particle(self):
        vn = self.v.numpy()[self.steps]
        return float(0.5 * M * (vn * vn).sum() / self.n)

    def observable_coordination(self):
        """Mean smooth coordination number Z at rest (ROBUST default)."""
        if self._pi is None:
            self._rebuild(self.steps)
        z_acc = wp.zeros(1, dtype=float, device=self.device)
        wp.launch(coordination_accum, dim=self.cap, device=self.device,
                  inputs=[self.x, self._pi, self._pj, self.steps, R, Z_RAMP,
                          z_acc])
        return float(z_acc.numpy()[0]) / self.n

    def observable_repose(self):
        """Moment-cone repose angle [rad] at rest (definition-SENSITIVE; see
        module docstring / case4a)."""
        n_inv = 1.0 / float(self.n)
        acc = wp.zeros(2, dtype=float, device=self.device)
        cent = wp.zeros(2, dtype=float, device=self.device)
        acc2 = wp.zeros(2, dtype=float, device=self.device)
        alpha = wp.zeros(1, dtype=float, device=self.device)
        wp.launch(sum_xy, dim=self.n, inputs=[self.x, self.steps, acc],
                  device=self.device)
        wp.launch(finalize_centroid, dim=1, inputs=[acc, n_inv, cent],
                  device=self.device)
        wp.launch(sum_moments, dim=self.n, inputs=[self.x, self.steps, cent,
                  acc2], device=self.device)
        wp.launch(finalize_alpha, dim=1, inputs=[acc2, n_inv, cent, alpha],
                  device=self.device)
        return float(alpha.numpy()[0])

    def observable_packing(self):
        """Packing fraction phi = N Vp / (pi r_box^2 H), H = 2*mean(z) (smooth
        bulk-height proxy). Needs a confined ('bed') scene (on a free heap
        r_box is huge -> phi ~ 0). Definition-robust but weak-signal."""
        z = self.x.numpy()[self.steps][:, 2]
        H = 2.0 * float(z.mean())
        vp = 4.0 / 3.0 * math.pi * R ** 3
        return self.n * vp / (math.pi * self.r_box ** 2 * H)


# --------------------------------------------------------------------------
# canonical scene + convenience forward (Codex double-blind FD golden entry)
# --------------------------------------------------------------------------
def dem_scene(kind="heap", scale="tiny", seed=42):
    """Canonical B-line calibration scene (shared by forward, Codex FD golden,
    E adjoint, A gate). Deterministic given seed.

    kind='heap' (default): a jittered super-critical cone collapsing freely on a
      plane -> repose angle observable. STRONG theta-signal (case4a), so its
      gradient is clean (ensemble-stabilised); the absolute angle is estimator-
      sensitive (case4a lesson) -> the moment-cone estimator is fixed here.
    kind='bed': a loose column settling into a frictionless cylindrical
      container -> coordination/packing observables. Definition-robust but WEAK
      theta-signal, so single-config gradients are microstructure-noisy (the
      chaotic-contact reality, E-14) — provided as a documented alternative.
    """
    if kind == "bed":
        if scale == "tiny":
            n_target, r_box, steps = 120, 6.0 * R, 3000
        else:
            n_target, r_box, steps = 400, 9.0 * R, 4500
        x0 = build_column(n_target, r_box, R, seed=seed)
        r_box_v = r_box
    else:
        base_radius = 6.5 * 2.0 * R if scale == "tiny" else 9.0 * 2.0 * R
        steps = 4000 if scale == "tiny" else 6000
        x0 = build_cone(R, 45.0, base_radius, seed=seed)
        r_box_v = 1.0e9                  # no wall: a free heap
    return {"kind": kind, "x0": x0, "steps": steps, "n": int(x0.shape[0]),
            "r_box": r_box_v, "seed": seed}


_DEFAULT_OBS = {"heap": "repose", "bed": "coordination"}


def dem_forward(scene, theta, observable=None, requires_grad=False,
                device=None):
    """Single-config forward (Codex FD golden / E adjoint entry): build from a
    scene dict + theta=(mu_s, mu_r, e), relax to rest, return scalar L.

    observable: 'repose' | 'coordination' | 'packing' (default per scene kind).
    Returns {"L", "info", "dem"}.
    """
    obs = observable or _DEFAULT_OBS.get(scene.get("kind", "heap"), "repose")
    mu_s, mu_r, e = float(theta[0]), float(theta[1]), float(theta[2])
    dem = DiffDemForward(scene["x0"], scene["steps"], mu_s=mu_s, mu_r=mu_r,
                         e=e, r_box=scene["r_box"],
                         requires_grad=requires_grad, device=device)
    info = dem.run_to_rest()
    if obs == "repose":
        L = dem.observable_repose()
    elif obs == "packing":
        L = dem.observable_packing()
    else:
        L = dem.observable_coordination()
    return {"L": L, "info": info, "dem": dem}


def dem_forward_ensemble(theta, observable=None, kind="heap", scale="tiny",
                         seeds=(42, 7, 123, 2024), device=None):
    """Ensemble forward: the seed-averaged observable. Averaging over
    independent settled configurations cancels the microstructural chaos that
    makes a single-config contact gradient noisy (E-14), so the FINITE-
    DIFFERENCE golden over this ensemble has stable, physical sensitivity signs
    (the per-trajectory clean gradient is E's autodiff adjoint). Returns
    {"L": mean, "samples": [...], "seeds": [...]}."""
    vals = [dem_forward(dem_scene(kind, scale, seed=sd), theta,
                        observable=observable, device=device)["L"]
            for sd in seeds]
    return {"L": float(np.mean(vals)), "samples": vals, "seeds": list(seeds)}
