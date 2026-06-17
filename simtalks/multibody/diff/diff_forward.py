"""fp64 autodiff-ready static-sinkage forward (S1 completion for the
terramechanics line). Mirrors simtalks/solid/fem_diff.py (DiffFemForward) and
simtalks/dem_diff.py (DiffDemForward): a leaf-reading, given-contact-set,
quasi-static forward E can tape for the d(sinkage)/d(kn,mu,mu_r) frozen adjoint
(E_to_D_mbd_sinkage_diff_forward_spec.md).

Scope (spec §1): the static-sinkage configuration only — grains + a rigid
grouser wheel free in ONE DOF, vertical y_w, under a static load W. NOT the
6-DOF rig (no carriage/slider/revolute/driver, no traction). State the adjoint
differentiates is

    x = [ grain positions (n_grain, 3) ,  wheel vertical y_w (scalar) ].

Two faces, mirroring the two templates:
  * relax (run_to_rest): full fp64 dynamics — grain translation+rotation, the
    1-DOF wheel, history springs developing — to reach a faithful quasi-static
    x* whose sinkage matches the production observe() static run.
  * assemble_contact_forces(x, y_w, params): the taped functional. At v=0 with
    the contact SET, surface FACES/normals, and history springs/modes FROZEN at
    x* (given-contact-set, D2_preresearch §2-3), the net force is a smooth
    function of (x_grain, y_w, params). Fresh requires_grad outputs, leaf read
    in-kernel — E re-launches it on arbitrary x for the K-VJP / theta-VJP.

Diff hygiene copied from dem_diff: LINEAR normal fn=kn*delta (adjoint-clean, no
sqrt -> no DELTA_FLOOR), soft Coulomb/EPSD cap q=8 on the mu/mu_r cone axes,
multiplicative spring projection xi_new = xi*sc (never xi=-ft/kt). fp64
throughout; atomic-free per-grain gather (T0-16 bitwise determinism). kt =
kt_ratio*kn computed in-kernel so d/dkn flows through the tangential branch.

The clean axis is kn (normal -> vertical balance directly; D2 theta=E analog,
E gates first). mu enters via the tangential soft cap; mu_r is rolling torque
(not in the position-only translational balance) so the frozen position adjoint
LEAKS on it — the documented cone-axis leak (D2_preresearch §2), E's concern.
"""
import numpy as np
import warp as wp

from .params import GroundParams
from . import rig as R

SOFT_Q = wp.float64(8.0)
I_KN, I_MU, I_MU_R = 0, 1, 2           # = GroundParams.LEAVES order
KIND_GG, KIND_WHEEL, KIND_WALL = wp.int32(0), wp.int32(1), wp.int32(2)


@wp.func
def cap_scale(mag: wp.float64, cap: wp.float64, q: wp.float64) -> wp.float64:
    """Soft-min cap scale s (capped = raw*s), overflow-stable; dem_diff verbatim
    in fp64. Softens the Coulomb/EPSD cone kink so the mu/mu_r adjoint is finite
    at the cone edge."""
    if cap <= wp.float64(1.0e-15):
        return wp.float64(0.0)
    if mag <= wp.float64(1.0e-15):
        return wp.float64(1.0)
    t = mag / cap
    if t > wp.float64(1.0):
        u = wp.float64(1.0) / t
        return u * wp.pow(wp.float64(1.0) + wp.pow(u, q), wp.float64(-1.0) / q)
    return wp.pow(wp.float64(1.0) + wp.pow(t, q), wp.float64(-1.0) / q)


@wp.func
def contact_force(delta: wp.float64, n: wp.vec3d, vrel: wp.vec3d,
                  xi: wp.vec3d, kn: wp.float64, kt: wp.float64, mu: wp.float64,
                  cn: wp.float64, ct: wp.float64, dt: wp.float64) -> wp.vec3d:
    """Translational LINEAR-normal + soft-capped tangential force on a grain
    (n = surface/partner -> grain). Returns a plain vec3d (NOT a struct — a
    struct return silently zeroes the warp adjoint). dt=0 + vrel=0 => the static
    frozen-spring force the tape differentiates; kt=kt_ratio*kn carries d/dkn
    through the tangential branch, mu through the soft cap. Rolling is a torque
    (not translational) -> not here: the position-only adjoint's documented
    mu_r leak (D2_preresearch §2)."""
    vn = wp.dot(vrel, n)
    vt = vrel - vn * n
    fn = kn * delta - cn * vn
    fn_pos = wp.max(fn, wp.float64(0.0))
    xi2 = xi - wp.dot(xi, n) * n + vt * dt
    ft = -kt * xi2 - ct * vt
    sc = cap_scale(wp.length(ft), mu * fn_pos, SOFT_Q)
    return fn * n + ft * sc


@wp.kernel
def _assemble_forces(
    x: wp.array(dtype=wp.vec3d), y_w: wp.array(dtype=wp.float64),
    params: wp.array(dtype=wp.float64),          # leaf [kn, mu, mu_r]
    c_ptr: wp.array(dtype=wp.int32), c_kind: wp.array(dtype=wp.int32),
    c_j: wp.array(dtype=wp.int32), c_nrm: wp.array(dtype=wp.vec3d),
    c_ref: wp.array(dtype=wp.vec3d), c_xi: wp.array(dtype=wp.vec3d),
    r_p: wp.float64, kt_ratio: wp.float64, cn: wp.float64, ct: wp.float64,
    m_g: wp.float64, grav: wp.float64,
    f_grain: wp.array(dtype=wp.vec3d), wr: wp.array(dtype=wp.float64),
):
    """TAPED static force assembly: per-grain atomic-free gather over the frozen
    set at v=0 with frozen springs. Reads the leaf in-kernel; fresh outputs. The
    given-contact-set functional E differentiates for the K-VJP / theta-VJP."""
    i = wp.tid()
    kn = params[I_KN]
    kt = kt_ratio * kn
    mu = params[I_MU]
    fa = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    wre = wp.float64(0.0)
    yw = y_w[0]
    z3 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    for c in range(c_ptr[i], c_ptr[i + 1]):
        kind = c_kind[c]
        if kind == KIND_GG:
            d = x[i] - x[c_j[c]]
            dist = wp.length(d)
            delta = wp.float64(2.0) * r_p - dist
            if delta > wp.float64(0.0) and dist > wp.float64(1.0e-12):
                fa = fa + contact_force(delta, d / dist, z3, c_xi[c],
                                        kn, kt, mu, cn, ct, wp.float64(0.0))
        else:
            n = c_nrm[c]
            cp = c_ref[c]
            if kind == KIND_WHEEL:
                cp = cp + wp.vec3d(wp.float64(0.0), yw, wp.float64(0.0))
            delta = r_p - wp.dot(x[i] - cp, n)
            if delta > wp.float64(0.0):
                ff = contact_force(delta, n, z3, c_xi[c], kn, kt, mu, cn, ct,
                                   wp.float64(0.0))
                fa = fa + ff
                if kind == KIND_WHEEL:
                    wre = wre - ff[1]
    f_grain[i] = fa + wp.vec3d(wp.float64(0.0), -m_g * grav, wp.float64(0.0))
    wr[i] = wre


@wp.kernel
def _relax_accumulate(
    x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.vec3d), y_w: wp.array(dtype=wp.float64),
    params: wp.array(dtype=wp.float64),
    c_ptr: wp.array(dtype=wp.int32), c_kind: wp.array(dtype=wp.int32),
    c_j: wp.array(dtype=wp.int32), c_nrm: wp.array(dtype=wp.vec3d),
    c_ref: wp.array(dtype=wp.vec3d),
    c_xi: wp.array(dtype=wp.vec3d), c_th: wp.array(dtype=wp.vec3d),
    r_p: wp.float64, kt_ratio: wp.float64, cn: wp.float64, ct: wp.float64,
    mu_r_on: wp.float64, m_g: wp.float64, grav: wp.float64, dt: wp.float64,
    f_grain: wp.array(dtype=wp.vec3d), tq_grain: wp.array(dtype=wp.vec3d),
    wr: wp.array(dtype=wp.float64),
    c_xi_new: wp.array(dtype=wp.vec3d), c_th_new: wp.array(dtype=wp.vec3d),
):
    """NON-taped full dynamics for run_to_rest: translational force (shared
    contact_force) + tangential torque + EPSD rolling torque + history-spring
    development, so x* carries the soil shear strength (mu/mu_r) the production
    static run has. Frozen + frozen-spring at x* is then the taped assembly."""
    i = wp.tid()
    kn = params[I_KN]
    kt = kt_ratio * kn
    mu = params[I_MU]
    mu_r = params[I_MU_R]
    z3 = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    fa = z3
    ta = z3
    wre = wp.float64(0.0)
    yw = y_w[0]
    for c in range(c_ptr[i], c_ptr[i + 1]):
        kind = c_kind[c]
        active = False
        delta = wp.float64(0.0)
        n = z3
        vrel = z3
        w_rel = z3
        if kind == KIND_GG:
            j = c_j[c]
            d = x[i] - x[j]
            dist = wp.length(d)
            delta = wp.float64(2.0) * r_p - dist
            if delta > wp.float64(0.0) and dist > wp.float64(1.0e-12):
                active = True
                n = d / dist
                vrel = v[i] - v[j] - wp.cross((w[i] + w[j]) * r_p, n)
                w_rel = w[i] - w[j]
        else:
            n = c_nrm[c]
            cp = c_ref[c]
            if kind == KIND_WHEEL:
                cp = cp + wp.vec3d(wp.float64(0.0), yw, wp.float64(0.0))
            delta = r_p - wp.dot(x[i] - cp, n)
            if delta > wp.float64(0.0):
                active = True
                vrel = v[i] - wp.cross(w[i] * r_p, n)
                w_rel = w[i]
        if active:
            ff = contact_force(delta, n, vrel, c_xi[c], kn, kt, mu, cn, ct, dt)
            fa = fa + ff
            if kind == KIND_WHEEL:
                wre = wre - ff[1]
            # tangential spring + torque (for the spring buffer + grain spin)
            vn = wp.dot(vrel, n)
            vt = vrel - vn * n
            fn_pos = wp.max(kn * delta - cn * vn, wp.float64(0.0))
            xi2 = c_xi[c] - wp.dot(c_xi[c], n) * n + vt * dt
            ftv = -kt * xi2 - ct * vt
            sc = cap_scale(wp.length(ftv), mu * fn_pos, SOFT_Q)
            c_xi_new[c] = xi2 * sc
            arm = r_p - wp.float64(0.5) * delta
            ta = ta + wp.cross(-arm * n, ftv * sc)
            # EPSD rolling
            w_roll = w_rel - wp.dot(w_rel, n) * n
            th2 = c_th[c] - wp.dot(c_th[c], n) * n + w_roll * dt
            k_r = kt * r_p * r_p
            mv = -k_r * th2
            scr = cap_scale(wp.length(mv), mu_r * r_p * fn_pos, SOFT_Q)
            c_th_new[c] = th2 * scr
            ta = ta + mv * scr * mu_r_on
        else:
            c_xi_new[c] = z3
            c_th_new[c] = z3
    f_grain[i] = fa + wp.vec3d(wp.float64(0.0), -m_g * grav, wp.float64(0.0))
    tq_grain[i] = ta
    wr[i] = wre


@wp.kernel
def _reduce_wheel(wr: wp.array(dtype=wp.float64), n: wp.int32,
                  W: wp.float64, f_wheel: wp.array(dtype=wp.float64)):
    """Ascending-i sum of the per-grain wheel reaction (bitwise-deterministic),
    minus the static load W. f_wheel[0] = sum(reaction_y) - W -> 0 at rest."""
    s = wp.float64(0.0)
    for i in range(n):
        s = s + wr[i]
    f_wheel[0] = s - W


@wp.kernel
def _integrate(
    f_grain: wp.array(dtype=wp.vec3d), tq_grain: wp.array(dtype=wp.vec3d),
    f_wheel: wp.array(dtype=wp.float64),
    inv_m: wp.float64, inv_I: wp.float64, inv_mw: wp.float64,
    decay: wp.float64, decay_w: wp.float64, dt: wp.float64,
    x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.vec3d), y_w: wp.array(dtype=wp.float64),
    v_w: wp.array(dtype=wp.float64),
    x_new: wp.array(dtype=wp.vec3d), v_new: wp.array(dtype=wp.vec3d),
    w_new: wp.array(dtype=wp.vec3d),
):
    """Relaxation step with MULTIPLICATIVE velocity damping (v *= decay), double-
    buffered. Multiplicative (not force-based) so it is unconditionally stable
    across the ~1000x grain/wheel mass spread and the tiny rotational inertia
    (a force damping `-c*w` with inv_I ~ 1e8 would need c*dt*inv_I < 2, which a
    translation-tuned c violently breaks — the blow-up this replaces). Grain i;
    the single wheel DOF is updated by thread 0 (n_grain >= 1)."""
    i = wp.tid()
    vn = v[i] * decay + dt * f_grain[i] * inv_m
    v_new[i] = vn
    x_new[i] = x[i] + dt * vn
    w_new[i] = w[i] * decay + dt * tq_grain[i] * inv_I
    if i == 0:
        # the wheel mode is ~1000x slower than the grains; its own near-critical
        # decay reaches force equilibrium (f_wheel -> 0) instead of crawling
        vy = v_w[0] * decay_w + dt * f_wheel[0] * inv_mw
        v_w[0] = vy
        y_w[0] = y_w[0] + dt * vy


@wp.kernel
def _sinkage_kernel(y_w: wp.array(dtype=wp.float64), bed_top: wp.float64,
                    r_lug: wp.float64, out: wp.array(dtype=wp.float64)):
    """sinkage = bed_top + r_lug - y_w, written device-side (G-1: the tape's
    loss is this wp.array, no host readback)."""
    out[0] = bed_top + r_lug - y_w[0]


class MbdSinkageDiffForward:
    """fp64 leaf-reading static-sinkage forward (grains + 1-DOF wheel).

    Build from a production static state (grain x*, wheel y_w*); relax to the
    fp64 quasi-static x*; freeze the contact set + faces + springs; then
    assemble_contact_forces is the taped functional E differentiates.
    `params` = wp.array([kn, mu, mu_r], float64) leaf.
    """

    def __init__(self, grain_x, r_p, *, wheel_verts, wheel_faces, wheel_cx,
                 wheel_cz, y_w0, bed_top, r_lug, W, box_lo, box_hi, params,
                 kt_ratio=0.285, cn=1.0, ct=0.5, rho=R.RHO,
                 requires_grad=False, device=None):
        self.device = device
        self.n = int(len(grain_x))
        self.r_p = float(r_p)
        self.kt_ratio = float(kt_ratio)
        self.cn = float(cn)
        self.ct = float(ct)
        self.bed_top = float(bed_top)
        self.r_lug = float(r_lug)
        self.W = float(W)
        self.box_lo = np.asarray(box_lo, float)
        self.box_hi = np.asarray(box_hi, float)
        self.wheel_cx = float(wheel_cx)
        self.wheel_cz = float(wheel_cz)
        self._wheel_verts = np.ascontiguousarray(wheel_verts, np.float64)
        self._wheel_faces = np.ascontiguousarray(wheel_faces, np.int32)
        m_g = rho * (4.0 / 3.0) * np.pi * self.r_p ** 3
        self.m_g = float(m_g)
        self.inv_m = 1.0 / m_g
        self.inv_I = 1.0 / (0.4 * m_g * self.r_p ** 2)
        self.m_wheel = self.W / R.GRAV          # wheel+slider effective mass
        self.inv_mw = 1.0 / self.m_wheel

        d3 = wp.vec3d
        g = dict(dtype=d3, device=device)
        self.x = wp.array(np.ascontiguousarray(grain_x, np.float64), **g)
        self.v = wp.zeros(self.n, **g)
        self.w = wp.zeros(self.n, **g)
        self.x_new = wp.zeros(self.n, **g)
        self.v_new = wp.zeros(self.n, **g)
        self.w_new = wp.zeros(self.n, **g)
        self.y_w = wp.array(np.array([float(y_w0)], np.float64),
                            dtype=wp.float64, device=device)
        self.v_w = wp.zeros(1, dtype=wp.float64, device=device)
        self.params = wp.array(np.asarray(params, np.float64),
                               dtype=wp.float64, requires_grad=requires_grad,
                               device=device)
        self.damp_frac = 0.05          # grain per-step velocity decay
        self._frozen = False
        self._freeze()

    def _damp_frac_w(self, dt):
        """Near-critical per-step decay for the slow wheel mode (omega_w from
        its frozen contact count): c = clamp(omega_w*dt, 0.05*damp_frac, 0.3)."""
        kn0 = float(self.params.numpy()[I_KN])
        omega_w = np.sqrt(max(self.n_wheel_contacts, 1) * kn0 / self.m_wheel)
        return float(np.clip(omega_w * dt, 0.2 * self.damp_frac, 0.3))

    def set_params(self, kn, mu, mu_r):
        self.params = wp.array(np.array([kn, mu, mu_r], np.float64),
                               dtype=wp.float64,
                               requires_grad=self.params.requires_grad,
                               device=self.device)

    # -- contact set (given-contact-set; the tape never differentiates set
    #    membership / faces). Rebuilt with a LIVE set during run_to_rest so the
    #    wheel cannot tunnel through stale frozen contacts; frozen at the final
    #    x* for the taped assembly. --------------------------------------------
    def _freeze(self):
        self._build_set(self.x.numpy(), float(self.y_w.numpy()[0]))
        self._frozen = True

    def _build_set(self, xg, y_w0):
        n, r = self.n, self.r_p
        rows = [[] for _ in range(n)]          # per-grain list of contact dicts

        # grain-grain frozen pairs (numpy cell-free O(n^2); n is small here)
        diff = xg[:, None, :] - xg[None, :, :]
        dist = np.sqrt((diff * diff).sum(2))
        np.fill_diagonal(dist, 1e9)
        ii, jj = np.where(dist < 2.0 * r)
        for a, b in zip(ii, jj):                # both orders -> each grain side
            rows[int(a)].append(dict(kind=0, j=int(b),
                                     nrm=(0., 0., 0.), ref=(0., 0., 0.)))

        # grain-wheel: query the wheel mesh at the settled pose, freeze the
        # face contact point (-> a plane that translates with y_w) + normal
        verts = self._wheel_verts.astype(np.float32)
        faces = self._wheel_faces.reshape(-1)
        mesh = wp.Mesh(wp.array(verts, dtype=wp.vec3, device=self.device),
                       wp.array(faces, dtype=wp.int32, device=self.device))
        cp_out = wp.zeros(n, dtype=wp.vec3, device=self.device)
        hit = wp.zeros(n, dtype=wp.int32, device=self.device)
        wp.launch(_wheel_query, dim=n, device=self.device,
                  inputs=[mesh.id, wp.array(xg.astype(np.float32),
                          dtype=wp.vec3, device=self.device),
                          wp.float32(r), cp_out, hit])
        cpn = cp_out.numpy()
        hitn = hit.numpy()
        for i in range(n):
            if hitn[i]:
                cp = cpn[i].astype(np.float64)
                nrm = xg[i] - cp
                ln = np.linalg.norm(nrm)
                if ln > 1e-9 and (r - ln) > 0.0:
                    nrm = nrm / ln
                    # cp_local so cp_world(y_w) = cp_local + (0,y_w,0)
                    ref = cp - np.array([0.0, y_w0, 0.0])
                    rows[i].append(dict(kind=1, j=-1, nrm=tuple(nrm),
                                        ref=tuple(ref)))

        # box walls (6 axis-aligned fixed planes; frozen membership)
        for i in range(n):
            for ax in range(3):
                for side in (0, 1):
                    if side == 0:
                        d = xg[i, ax] - self.box_lo[ax]
                        nrm = np.zeros(3); nrm[ax] = 1.0
                        foot = xg[i].copy(); foot[ax] = self.box_lo[ax]
                    else:
                        d = self.box_hi[ax] - xg[i, ax]
                        nrm = np.zeros(3); nrm[ax] = -1.0
                        foot = xg[i].copy(); foot[ax] = self.box_hi[ax]
                    if d < r:
                        rows[i].append(dict(kind=2, j=-1, nrm=tuple(nrm),
                                            ref=tuple(foot)))

        # flatten to CSR
        c_ptr = np.zeros(n + 1, np.int32)
        for i in range(n):
            c_ptr[i + 1] = c_ptr[i] + len(rows[i])
        m = int(c_ptr[-1])
        c_kind = np.empty(m, np.int32)
        c_j = np.full(m, -1, np.int32)
        c_nrm = np.zeros((m, 3), np.float64)
        c_ref = np.zeros((m, 3), np.float64)
        k = 0
        for i in range(n):
            for c in rows[i]:
                c_kind[k] = c["kind"]; c_j[k] = c["j"]
                c_nrm[k] = c["nrm"]; c_ref[k] = c["ref"]; k += 1
        dev = self.device
        self.c_ptr = wp.array(c_ptr, dtype=wp.int32, device=dev)
        self.c_kind = wp.array(c_kind, dtype=wp.int32, device=dev)
        self.c_j = wp.array(c_j, dtype=wp.int32, device=dev)
        self.c_nrm = wp.array(c_nrm, dtype=wp.vec3d, device=dev)
        self.c_ref = wp.array(c_ref, dtype=wp.vec3d, device=dev)
        self.c_xi = wp.zeros(max(m, 1), dtype=wp.vec3d, device=dev)
        self.c_th = wp.zeros(max(m, 1), dtype=wp.vec3d, device=dev)
        self.c_xi_new = wp.zeros(max(m, 1), dtype=wp.vec3d, device=dev)
        self.c_th_new = wp.zeros(max(m, 1), dtype=wp.vec3d, device=dev)
        self.m = m
        self.n_wheel_contacts = int((c_kind == 1).sum())
        # scratch for force gather
        self.f_grain = wp.zeros(self.n, dtype=wp.vec3d, device=dev)
        self.tq_grain = wp.zeros(self.n, dtype=wp.vec3d, device=dev)
        self.wr = wp.zeros(self.n, dtype=wp.float64, device=dev)
        self.f_wheel = wp.zeros(1, dtype=wp.float64, device=dev)

    # -- relax (full dynamics) ---------------------------------------------
    def step(self, dt):
        wp.launch(_relax_accumulate, dim=self.n, device=self.device, inputs=[
            self.x, self.v, self.w, self.y_w, self.params, self.c_ptr,
            self.c_kind, self.c_j, self.c_nrm, self.c_ref, self.c_xi, self.c_th,
            wp.float64(self.r_p), wp.float64(self.kt_ratio),
            wp.float64(self.cn), wp.float64(self.ct), wp.float64(1.0),
            wp.float64(self.m_g), wp.float64(R.GRAV), wp.float64(dt),
            self.f_grain, self.tq_grain, self.wr, self.c_xi_new, self.c_th_new])
        wp.launch(_reduce_wheel, dim=1, device=self.device,
                  inputs=[self.wr, wp.int32(self.n), wp.float64(self.W),
                          self.f_wheel])
        wp.launch(_integrate, dim=self.n, device=self.device, inputs=[
            self.f_grain, self.tq_grain, self.f_wheel,
            wp.float64(self.inv_m), wp.float64(self.inv_I),
            wp.float64(self.inv_mw), wp.float64(1.0 - self.damp_frac),
            wp.float64(1.0 - self._damp_frac_w(dt)), wp.float64(dt),
            self.x, self.v, self.w, self.y_w, self.v_w,
            self.x_new, self.v_new, self.w_new])
        self.x, self.x_new = self.x_new, self.x
        self.v, self.v_new = self.v_new, self.v
        self.w, self.w_new = self.w_new, self.w
        self.c_xi, self.c_xi_new = self.c_xi_new, self.c_xi
        self.c_th, self.c_th_new = self.c_th_new, self.c_th

    def run_to_rest(self, dt, max_steps=8000, tol=1e-7, check_every=200,
                    rebuild_every=10**9):
        """Relax to quasi-static x*. The smooth-cylinder sinkage forward starts
        AT the production equilibrium (well-supported, ~7 wheel contacts), so the
        default holds the set fixed (rebuild off) and the springs develop —
        reaching a TRUE force equilibrium (f_wheel -> 0) at the production
        sinkage. `rebuild_every` < max_steps re-forms the set with springs reset
        (needed only if a contact-poor start would otherwise tunnel; resetting
        springs softens the bed, so it is off by default). Rest = grain+wheel
        speeds small AND the wheel force-balanced (|f_wheel| << W)."""
        resid = 1.0
        fw = self.W
        for s in range(max_steps):
            if s > 0 and s % rebuild_every == 0:
                self._build_set(self.x.numpy(), float(self.y_w.numpy()[0]))
            self.step(dt)
            if (s + 1) % check_every == 0:
                vmax = float(np.max(np.linalg.norm(self.v.numpy(), axis=1)))
                vw = abs(float(self.v_w.numpy()[0]))
                fw = abs(float(self.f_wheel.numpy()[0]))
                resid = max(vmax, vw) * dt
                if resid < tol * self.r_p and fw < 0.05 * self.W:
                    self._build_set(self.x.numpy(), float(self.y_w.numpy()[0]))
                    return {"steps": s + 1, "resid": resid, "f_wheel": fw,
                            "converged": True}
        self._build_set(self.x.numpy(), float(self.y_w.numpy()[0]))
        return {"steps": max_steps, "resid": resid, "f_wheel": fw,
                "converged": False}

    # -- the taped functional (spec §3) ------------------------------------
    def assemble_contact_forces(self, x_grain, y_w, params):
        """Re-launchable static force assembly on an ARBITRARY (x_grain, y_w)
        with FRESH requires_grad outputs, reading the `params` leaf. v=w=0,
        dt=0 -> frozen springs; the given-contact-set net force E tapes for the
        K-VJP (d/dx) and theta-VJP (d/dparams). Returns (f_grain, f_wheel)."""
        dev = self.device
        rg = bool(params.requires_grad)
        f_grain = wp.zeros(self.n, dtype=wp.vec3d, device=dev, requires_grad=rg)
        wr = wp.zeros(self.n, dtype=wp.float64, device=dev, requires_grad=rg)
        f_wheel = wp.zeros(1, dtype=wp.float64, device=dev, requires_grad=rg)
        wp.launch(_assemble_forces, dim=self.n, device=dev, inputs=[
            x_grain, y_w, params, self.c_ptr, self.c_kind, self.c_j,
            self.c_nrm, self.c_ref, self.c_xi, wp.float64(self.r_p),
            wp.float64(self.kt_ratio), wp.float64(self.cn), wp.float64(self.ct),
            wp.float64(self.m_g), wp.float64(R.GRAV), f_grain, wr])
        wp.launch(_reduce_wheel, dim=1, device=dev,
                  inputs=[wr, wp.int32(self.n), wp.float64(self.W), f_wheel])
        return f_grain, f_wheel

    # -- observables --------------------------------------------------------
    def observable_sinkage(self):
        """Device-side sinkage in a wp.array (the tape's differentiated loss)."""
        out = wp.zeros(1, dtype=wp.float64, device=self.device,
                       requires_grad=bool(self.params.requires_grad))
        wp.launch(_sinkage_kernel, dim=1, device=self.device,
                  inputs=[self.y_w, wp.float64(self.bed_top),
                          wp.float64(self.r_lug), out])
        return out

    def sinkage_mm(self):
        """Host-side sinkage [mm] (FD golden / diagnostics; NOT the tape path)."""
        return 1e3 * float(self.observable_sinkage().numpy()[0])


@wp.kernel
def _wheel_query(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), r: wp.float32,
                 cp_out: wp.array(dtype=wp.vec3), hit: wp.array(dtype=wp.int32)):
    """Closest point on the wheel mesh for each grain (freeze-time only; mirrors
    the production sim.py mesh-contact query). Not on the tape."""
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, x[i], r)
    if q.result:
        cp = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        if wp.length(x[i] - cp) < r:
            cp_out[i] = cp
            hit[i] = 1


def build_sinkage_forward(params, bed, r_p, bed_top, cfg=None, smooth=True,
                          requires_grad=False, device="cpu"):
    """Run the production static-sinkage rig to its settled state, then build
    the fp64 diff twin from it (grains x*, wheel y_w*, settled wheel mesh). The
    diff forward starts AT the production equilibrium so run_to_rest re-settles
    to a faithful fp64 x* (acceptance §8.3).

    smooth=True replaces the grouser lugs with a near-smooth cylinder (lug
    height -> 0, more facets). This is deliberate and physically faithful: a
    grouser wheel has NO stable STATIC-sinkage equilibrium in a tractable bed
    (the lugs tunnel between grains under a static load — they are a TRACTION
    feature, deferred per spec §1), whereas Bekker pressure-sinkage is classically
    a smooth-penetrator (bevameter plate) measurement. The smooth cylinder gives
    a well-supported static equilibrium (~8 wheel contacts vs ~2) the adjoint can
    differentiate. Traction/grousers are the S2-traction axis, not this one.

    params: GroundParams. Returns a relaxed MbdSinkageDiffForward."""
    from .observe import CAL
    cfg = cfg or CAL
    p = params if isinstance(params, GroundParams) else GroundParams()
    wheel = dict(cfg["wheel"])
    if smooth:
        wheel["grouser_h"] = 1.0e-5            # lugs -> 0 (smooth cylinder)
        wheel["n_grousers"] = 24               # more facets for a round section
    rig = R.build_rig(bed, r_p, box_lo=cfg["box_lo"], box_hi=cfg["box_hi"],
                      bed_top=bed_top, wheel_x0=cfg["wheel_x0"],
                      sand=p.as_sand(), v_x=0.0, omega=0.0,
                      slider_mass=cfg["slider_static"], device=device, **wheel)
    for _ in range(cfg["n_static"]):
        rig["sim"].step(cfg["dt"])
    grain_x, _ = rig["sim"].get_state()
    st = rig["mbd"].get_state()
    y_w0 = float(st["x"][rig["wheel"]][1])
    wheel_verts = rig["sim"].meshes[0].points.numpy().astype(np.float64)
    _, wheel_faces = R.grouser_wheel_mesh(
        wheel["wheel_radius"], wheel["wheel_width"],
        wheel["n_grousers"], wheel["grouser_h"])
    W = (cfg["slider_static"] + wheel["wheel_mass"]) * R.GRAV
    fwd = MbdSinkageDiffForward(
        grain_x, r_p, wheel_verts=wheel_verts, wheel_faces=wheel_faces,
        wheel_cx=cfg["wheel_x0"], wheel_cz=0.0, y_w0=y_w0, bed_top=bed_top,
        r_lug=rig["r_lug"], W=W, box_lo=cfg["box_lo"], box_hi=cfg["box_hi"],
        params=p.to_vector(), requires_grad=requires_grad, device=device)
    return fwd
