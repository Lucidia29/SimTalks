"""Differentiable Hertz repose-angle simulation engine.

Extracted from experiments/diff/poc2_repose_mur.py (PoC-2, validated) for
self-contained showcase use. Contains the differentiable DEM kernel, pair
table, workspace, and run_repose driver — no experiment gates.

Physics: uniform spheres, Hertz normal + Mindlin tangential + EPSD rolling
resistance, symplectic Euler, double-buffered state for correct adjoint replay.
See docs/diff_feasibility.md sections 2 and 5 for the differentiability audit
and PoC-2 validation results.
"""

import math
import os
import sys
import time

import numpy as np
import warp as wp

wp.init()

# -- material & scenario constants (simtalks conventions) ---------------------
R = 0.005                      # particle radius [m]
RHO = 2500.0                   # density [kg/m^3]
M = 4.0 / 3.0 * math.pi * R**3 * RHO
INV_M = 1.0 / M
INV_I = 1.0 / (0.4 * M * R * R)          # solid sphere
E_MAT = 1.0e6                  # soft Young's modulus -> workable dt [Pa]
NU = 0.3
E_STAR = E_MAT / (2.0 * (1.0 - NU * NU))           # pair of identical mats
G_MAT = E_MAT / (2.0 * (1.0 + NU))
G_STAR = G_MAT / (2.0 * (2.0 - NU))
BETA = 0.4                     # simtalks Hertz damping factor (material 'beta')
MU_S = 0.5                     # sliding friction, fixed/known in this PoC
GRAV = 9.81                    # z-up, gravity -z
M_EFF_PP = 0.5 * M             # pair of equal spheres
R_EFF_PP = 0.5 * R
DT = 1.0e-4                    # ~ tau_hertz/25 at v~1 m/s (see check below)
THETA0_DEG = 45.0              # super-critical initial cone angle
LIFT = 2.5 * R                 # initial drop height: impact breaks the
JITTER = 0.02                  # crystalline packing so relaxation is not
                               # geometric-interlock dominated
MARGIN = 1.0 * R               # candidate margin: claim cutoff = 2R + MARGIN
DELTA_FLOOR = 1.0e-3 * R       # sqrt regularization for kt/damping ONLY
PRUNE_CUT = 2.0 * R + 1.3 * MARGIN       # hysteresis
K_REBUILD = 10                 # steps between candidate-table rebuilds
SLOTS_PER_PARTICLE = 10        # pair-table capacity = N * this
TAPE_FRAC = 0.6                # default gradient window


# -- kernels ------------------------------------------------------------------

@wp.func
def cap_scale(mag: float, cap: float, q: float) -> float:
    """Scale s so that capped_vec = raw_vec * s.

    q <= 0: hard clamp  s = min(1, cap/mag)  (sim.py:177/195 convention).
    q  > 0: smooth-min  s = (1 + t^q)^(-1/q), t = mag/cap, evaluated in the
            overflow-stable branch form (identical function both sides).
    """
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


@wp.kernel
def pair_forces(
    x: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    w: wp.array2d(dtype=wp.vec3),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    pi_arr: wp.array(dtype=wp.int32),
    pj_arr: wp.array(dtype=wp.int32),
    mu_s: wp.array(dtype=float),
    mu_r: wp.array(dtype=float),
    f: wp.array2d(dtype=wp.vec3),
    tq: wp.array2d(dtype=wp.vec3),
    s: int,
    rad: float, m_eff: float, r_eff: float,
    e_star: float, g_star: float, beta: float,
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
            ti = wp.vec3(0.0, 0.0, 0.0)
            tj = wp.vec3(0.0, 0.0, 0.0)
            xi = xi_t[s, p]
            xi = xi - wp.dot(xi, n) * n + vt * dt
            ft = -kt * xi
            sc = cap_scale(wp.length(ft), mu_s[0] * fn_pos, soft_q)
            ft = ft * sc
            xi_new = xi * sc
            fvec = fvec + ft
            arm = rad - 0.5 * delta
            ti = ti + wp.cross(-arm * n, ft)
            tj = tj + wp.cross(arm * n, -ft)
            th = th_r[s, p]
            w_rel = w[s, i] - w[s, j]
            w_roll = w_rel - wp.dot(w_rel, n) * n
            th = th - wp.dot(th, n) * n + w_roll * dt
            k_r = kt * r_eff * r_eff
            mv = -k_r * th
            scr = cap_scale(wp.length(mv), mu_r[0] * r_eff * fn_pos, soft_q)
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
    mu_s: wp.array(dtype=float),
    mu_r: wp.array(dtype=float),
    f: wp.array2d(dtype=wp.vec3),
    tq: wp.array2d(dtype=wp.vec3),
    s: int,
    rad: float, m_part: float,
    e_star: float, g_star: float, beta: float,
    soft_q: float, dfloor: float,
    inv_m: float, inv_i: float, g: float, dt: float,
):
    i = wp.tid()
    xi_new = wp.vec3(0.0, 0.0, 0.0)
    th_new = wp.vec3(0.0, 0.0, 0.0)
    ftot = f[s, i]
    ttot = tq[s, i]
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
        sc = cap_scale(wp.length(ft), mu_s[0] * fn_pos, soft_q)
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
        scr = cap_scale(wp.length(mv), mu_r[0] * rad * fn_pos, soft_q)
        mv = mv * scr
        th_new = th * scr
        ttot = ttot + mv
    xi_p[s + 1, i] = xi_new
    th_p[s + 1, i] = th_new
    vi = v[s, i] + (ftot * inv_m + wp.vec3(0.0, 0.0, -g)) * dt
    v[s + 1, i] = vi
    x[s + 1, i] = x[s, i] + vi * dt
    w[s + 1, i] = w[s, i] + ttot * inv_i * dt


@wp.kernel
def sum_xy(x: wp.array2d(dtype=wp.vec3), s: int, acc: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(acc, 0, x[s, i][0])
    wp.atomic_add(acc, 1, x[s, i][1])


@wp.kernel
def finalize_centroid(acc: wp.array(dtype=float), n_inv: float,
                      cent: wp.array(dtype=float)):
    cent[0] = acc[0] * n_inv
    cent[1] = acc[1] * n_inv


@wp.kernel
def sum_moments(x: wp.array2d(dtype=wp.vec3), s: int,
                cent: wp.array(dtype=float), acc2: wp.array(dtype=float)):
    i = wp.tid()
    dx = x[s, i][0] - cent[0]
    dy = x[s, i][1] - cent[1]
    wp.atomic_add(acc2, 0, x[s, i][2])           # sum z
    wp.atomic_add(acc2, 1, dx * dx + dy * dy)    # sum rho^2


@wp.kernel
def finalize_loss(acc2: wp.array(dtype=float), n_inv: float,
                  alpha_target: float,
                  alpha_out: wp.array(dtype=float),
                  loss_out: wp.array(dtype=float)):
    zb = acc2[0] * n_inv
    rho2 = acc2[1] * n_inv
    h_est = 4.0 * zb
    r_est = wp.sqrt(10.0 / 3.0 * rho2)
    a = wp.atan2(h_est, r_est)
    alpha_out[0] = a
    dd = a - alpha_target
    loss_out[0] = dd * dd


# -- initial configuration ----------------------------------------------------

def build_cone(r, theta0_deg, base_radius, seed=42, pitch=1.03, dz_fac=0.92,
               jitter=JITTER, lift=LIFT):
    """Jittered layered cone of sphere centers at a super-critical angle.

    Returns (N, 3) float32.
    """
    rng = np.random.default_rng(seed)
    d = 2.0 * r
    tan0 = math.tan(math.radians(theta0_deg))
    pts = []
    layer = 0
    z = r
    while True:
        rk = base_radius - (z - r) / tan0
        if rk < 0.55 * d:
            if layer > 0:
                pts.append([0.0, 0.0, z])
            break
        n_rings = int(rk / (pitch * d)) + 1
        for m in range(n_rings):
            rho = m * pitch * d
            if rho > rk:
                continue
            n_in_ring = 1 if m == 0 else int(2.0 * math.pi * rho / (pitch * d))
            phase = rng.uniform(0.0, 2.0 * math.pi)
            for kk in range(n_in_ring):
                ang = phase + 2.0 * math.pi * kk / n_in_ring
                px = rho * math.cos(ang)
                py = rho * math.sin(ang)
                jx, jy = rng.uniform(-jitter * d, jitter * d, size=2)
                jz = rng.uniform(0.0, jitter * d)
                pts.append([px + jx, py + jy, z + jz])
        z += dz_fac * d
        layer += 1
    pts = np.asarray(pts, dtype=np.float32)
    pts[:, 2] += lift
    return pts


def moment_alpha_np(x):
    """Host replica of the in-kernel moment-cone estimator (diagnostics)."""
    zb = x[:, 2].mean()
    c = x[:, :2].mean(axis=0)
    rho2 = ((x[:, :2] - c) ** 2).sum(axis=1).mean()
    return math.degrees(math.atan2(4.0 * zb, math.sqrt(10.0 / 3.0 * rho2)))


def measure_repose_flank(x, nbins=18, rmin_frac=0.25, rmax_frac=0.80):
    """T1-1-style flank fit (radial binning + 0.95-quantile surface), z-up.

    Host-side diagnostic only — NOT differentiable, never inside the tape.
    """
    cx, cy = x[:, 0].mean(), x[:, 1].mean()
    rr = np.hypot(x[:, 0] - cx, x[:, 1] - cy)
    h = x[:, 2]
    r_heap = np.quantile(rr, 0.98)
    bins = np.linspace(rmin_frac * r_heap, rmax_frac * r_heap, nbins + 1)
    rs, hs = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (rr >= b0) & (rr < b1)
        if m.sum() >= 5:
            rs.append(0.5 * (b0 + b1))
            hs.append(np.quantile(h[m], 0.95))
    if len(rs) < 5:
        return float("nan"), 0.0
    rs, hs = np.array(rs), np.array(hs)
    slope, _ = np.polyfit(rs, hs, 1)
    resid = hs - np.polyval(np.polyfit(rs, hs, 1), rs)
    r2 = 1.0 - resid.var() / hs.var() if hs.var() > 0 else 0.0
    return math.degrees(math.atan(-slope)), float(r2)


# -- host-side candidate pair table (int bookkeeping only) --------------------

class PairTable:
    """Persistent candidate-pair slots; claim/prune at segment boundaries."""

    def __init__(self, n, capacity):
        self.n = n
        self.cap = capacity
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
        for key in [k for k in self.slot_of
                    if dist[k[0], k[1]] > prune_cut]:
            s = self.slot_of.pop(key)
            self.pi[s] = -1
            self.pj[s] = -1
            self.free.append(s)
        for key in sorted(cand - self.slot_of.keys()):
            if not self.free:
                raise RuntimeError(
                    f"PairTable overflow: capacity {self.cap} exhausted "
                    f"({len(self.slot_of)} active) -- raise SLOTS_PER_PARTICLE")
            s = self.free.pop()
            self.slot_of[key] = s
            self.pi[s] = key[0]
            self.pj[s] = key[1]
        self.peak = max(self.peak, len(self.slot_of))
        return self.pi.copy(), self.pj.copy()


# -- workspace + forward driver ------------------------------------------------

class Workspace:
    """Pre-allocated step-indexed arrays, reused across runs of one config."""

    def __init__(self, n, steps, pair_cap):
        self.n, self.steps, self.cap = n, steps, pair_cap
        shape_s = (steps + 1, n)
        shape_p = (steps + 1, pair_cap)
        g = dict(dtype=wp.vec3, requires_grad=True)
        self.x = wp.zeros(shape_s, **g)
        self.v = wp.zeros(shape_s, **g)
        self.w = wp.zeros(shape_s, **g)
        self.f = wp.zeros(shape_s, **g)
        self.tq = wp.zeros(shape_s, **g)
        self.xi_t = wp.zeros(shape_p, **g)
        self.th_r = wp.zeros(shape_p, **g)
        self.xi_p = wp.zeros(shape_s, **g)
        self.th_p = wp.zeros(shape_s, **g)
        self.mu_s = wp.zeros(1, dtype=float, requires_grad=True)
        self.mu_r = wp.zeros(1, dtype=float, requires_grad=True)
        self.acc = wp.zeros(2, dtype=float, requires_grad=True)
        self.cent = wp.zeros(2, dtype=float, requires_grad=True)
        self.acc2 = wp.zeros(2, dtype=float, requires_grad=True)
        self.alpha = wp.zeros(1, dtype=float, requires_grad=True)
        self.loss = wp.zeros(1, dtype=float, requires_grad=True)

    def reset(self, x0_np):
        n = self.n
        self.x.zero_()
        self.v.zero_()
        self.w.zero_()
        self.f.zero_()
        self.tq.zero_()
        self.xi_t.zero_()
        self.th_r.zero_()
        self.xi_p.zero_()
        self.th_p.zero_()
        for a in (self.acc, self.cent, self.acc2, self.alpha, self.loss):
            a.zero_()
        for a in (self.x, self.v, self.w, self.f, self.tq, self.xi_t,
                  self.th_r, self.xi_p, self.th_p, self.mu_s, self.mu_r,
                  self.acc, self.cent, self.acc2, self.alpha, self.loss):
            if a.grad is not None:
                a.grad.zero_()
        wp.copy(self.x, wp.array(np.ascontiguousarray(x0_np),
                                 dtype=wp.vec3), 0, 0, n)


def run_repose(ws, x0_np, mu_r_val, mu_s_val=MU_S, soft_q=0.0,
               grad_of=None, tape_window=None, alpha_target=0.0,
               k_rebuild=K_REBUILD, dt=DT, verbose=False):
    """One forward (and optional backward) pass.

    grad_of: None = forward only; "alpha" or "loss" = record tape + backward.
    tape_window: None/steps = full-history tape; W < steps = truncated BPTT.
    Returns dict with alpha [rad], loss, gradients, diagnostics.
    """
    n, steps = ws.n, ws.steps
    ws.reset(x0_np)
    ws.mu_s.assign(np.array([mu_s_val], dtype=np.float32))
    ws.mu_r.assign(np.array([mu_r_val], dtype=np.float32))
    table = PairTable(n, ws.cap)
    claim_cut = 2.0 * R + MARGIN
    seg_state = {"pi": None, "pj": None, "last_pos": None}
    margin_worst = 0.0

    def rebuild(s):
        nonlocal margin_worst
        pos = ws.x.numpy()[s]
        if seg_state["last_pos"] is not None:
            disp = np.linalg.norm(pos - seg_state["last_pos"], axis=1).max()
            margin_worst = max(margin_worst, float(disp))
            if disp > 0.5 * MARGIN:
                raise RuntimeError(
                    f"margin violated at step {s}: max displacement/segment "
                    f"{disp:.2e} > MARGIN/2 {0.5 * MARGIN:.2e}")
        seg_state["last_pos"] = pos
        pi_np, pj_np = table.update(pos, claim_cut, PRUNE_CUT)
        seg_state["pi"] = wp.array(pi_np, dtype=wp.int32)
        seg_state["pj"] = wp.array(pj_np, dtype=wp.int32)

    def launch_step(s):
        if s % k_rebuild == 0:
            rebuild(s)
        wp.launch(pair_forces, dim=ws.cap,
                  inputs=[ws.x, ws.v, ws.w, ws.xi_t, ws.th_r,
                          seg_state["pi"], seg_state["pj"],
                          ws.mu_s, ws.mu_r, ws.f, ws.tq, s,
                          R, M_EFF_PP, R_EFF_PP, E_STAR, G_STAR, BETA,
                          soft_q, DELTA_FLOOR, dt])
        wp.launch(plane_integrate, dim=n,
                  inputs=[ws.x, ws.v, ws.w, ws.xi_p, ws.th_p,
                          ws.mu_s, ws.mu_r, ws.f, ws.tq, s,
                          R, M, E_STAR, G_STAR, BETA, soft_q, DELTA_FLOOR,
                          INV_M, INV_I, GRAV, dt])

    def launch_loss():
        n_inv = 1.0 / float(n)
        wp.launch(sum_xy, dim=n, inputs=[ws.x, steps, ws.acc])
        wp.launch(finalize_centroid, dim=1, inputs=[ws.acc, n_inv, ws.cent])
        wp.launch(sum_moments, dim=n, inputs=[ws.x, steps, ws.cent, ws.acc2])
        wp.launch(finalize_loss, dim=1,
                  inputs=[ws.acc2, n_inv, alpha_target, ws.alpha, ws.loss])

    t0 = time.perf_counter()
    w_tape = steps if tape_window is None else min(tape_window, steps)
    grad_mu_r = grad_mu_s = None
    if grad_of is None:
        for s in range(steps):
            launch_step(s)
        launch_loss()
        t_fwd = time.perf_counter() - t0
        t_bwd = 0.0
    else:
        for s in range(steps - w_tape):
            launch_step(s)
        tape = wp.Tape()
        with tape:
            for s in range(steps - w_tape, steps):
                launch_step(s)
            launch_loss()
        t_fwd = time.perf_counter() - t0
        tape.zero()
        tape.backward(loss=ws.alpha if grad_of == "alpha" else ws.loss)
        grad_mu_r = float(ws.mu_r.grad.numpy()[0])
        grad_mu_s = float(ws.mu_s.grad.numpy()[0])
        t_bwd = time.perf_counter() - t0 - t_fwd

    xn = ws.x.numpy()[steps]
    vn = ws.v.numpy()[steps]
    ke = float(0.5 * M * (vn * vn).sum() / n)
    flank, flank_r2 = measure_repose_flank(xn)
    alpha = float(ws.alpha.numpy()[0])
    out = {
        "mu_r": float(mu_r_val), "mu_s": float(mu_s_val),
        "soft_q": float(soft_q), "tape_window": int(w_tape),
        "alpha_rad": alpha, "alpha_deg": math.degrees(alpha),
        "loss": float(ws.loss.numpy()[0]),
        "grad_mu_r": grad_mu_r, "grad_mu_s": grad_mu_s,
        "ke_per_particle": ke,
        "flank_angle_deg": flank, "flank_r2": flank_r2,
        "pairs_peak": table.peak,
        "margin_worst_frac": margin_worst / (0.5 * MARGIN),
        "t_forward_s": round(t_fwd, 3), "t_backward_s": round(t_bwd, 3),
    }
    if verbose:
        print(f"    mu_r={mu_r_val:.4f} -> alpha={out['alpha_deg']:7.3f} deg "
              f"(flank {flank:6.2f} deg, R2 {flank_r2:.3f})  "
              f"ke/N={ke:.2e}  pairs<= {table.peak}  "
              f"fwd {t_fwd:.1f}s bwd {t_bwd:.1f}s"
              + (f"  dA/dmu_r={grad_mu_r:+.4e}" if grad_mu_r is not None
                 else ""))
    return out


# -- utilities -----------------------------------------------------------------

def _clean(o):
    """json-safe: non-finite floats -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def configs(scale):
    """(base_radius, steps) per gate scale."""
    if scale == "tiny":
        return 4.0 * 2.0 * R, 2500
    return 6.5 * 2.0 * R, 4000
