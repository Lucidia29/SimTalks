"""DEM core on NVIDIA Warp (CPU/GPU, same code).

Independent implementation from public literature:
  - Linear spring-dashpot contact: Cundall & Strack, Geotechnique 29 (1979)
  - Hertz normal contact: Hertz (1882); Johnson, Contact Mechanics (1985)
  - Mindlin tangential stiffness / history spring with Coulomb-cone
    projection: Mindlin & Deresiewicz (1953); Cundall & Strack (1979);
    Luding, Granular Matter 10 (2008)
  - Rolling resistance, elastic-plastic spring-dashpot (EPSD) type:
    Ai, Chen, Rotter & Ooi, Powder Technology 206 (2011)
  - Semi-implicit (symplectic) Euler integration

State: spheres with translational + rotational DOF, polydisperse radii.

Contact history (DECISIONS.md D3): per-particle fixed slot table; each side
of a pair keeps its own spring. Updates are antisymmetric, so the two copies
stay consistent without atomics; a thread only ever writes its own row.
If the table overflows (>k_slots concurrent contacts) the extra contacts
degrade gracefully to history-free response.

Boundaries: axis-aligned box walls, stored in the slot table as partner ids
WALL_ID_BASE - face (face 0..5); EMPTY_SLOT = -1.

Scope: no bonds/thermal/mesh boundaries yet; single material.
"""

import math

import numpy as np
import warp as wp

wp.init()

MODEL_LINEAR = 0
MODEL_HERTZ = 1
MODEL_HERTZ_MD = 2    # Hertz normal + Mindlin-Deresiewicz partial-slip

# rolling-resistance models (orthogonal to the contact normal/tangential model)
ROLL_EPSD = 0    # elastic-plastic spring-dashpot (default; spring + saturation)
ROLL_CDT = 1     # constant directional torque, RELATIVE rolling, lever r_eff (Ai et al. Model A)
ROLL_ROCKY_A = 2  # Sakaguchi-type DCT: opposes the particle's OWN (absolute) spin,
#                   lever = particle radius ri. IDENTICAL formula in Rocky "Type A"
#                   (Tech Manual Eq 2.32) and EDEM "Standard" (tau=-mu_r*Fn*R*omega_hat,
#                   Sakaguchi 1993) -> the default rolling model of BOTH commercial codes.
                      # tangential (Thornton-Randall 1988 incremental form)

# Reverse-mode AD guard (E-13, diff_feasibility): theta = th3^(1/3) has an
# unbounded adjoint d(theta)/d(th3) = (1/3) th3^(-2/3) -> inf as th3 -> 0
# (gross sliding). th3 is a bare scalar, so unlike vector norms it gets no
# Warp length() guard and the singularity really fires under MD calibration.
# Floor th3 at 1e-6: that is above fp32 ulp(1.0) ~ 1.2e-7, so the floor only
# bites in the absolute gross-sliding band already lost to rounding (and the
# residual stiffness is swallowed by the Coulomb cap) -> forward force shifts
# by < 1 ulp; the adjoint stays bounded (<= 1/3 * (1e-6)^(-2/3) ~ 3.3e3).
MD_TH3_FLOOR = 1.0e-6

FIX_TRANSLATION = 1
FIX_ROTATION = 2
INACTIVE = 4          # parked outside the domain; no contacts, no integration
REMOVED = 8           # deleted through an open face; always paired with
                      # INACTIVE. Distinguishes "exited the domain" from
                      # "parked awaiting injection" (factory recycling,
                      # diagnostics). Cleared when a factory recycles the slot.

EMPTY_SLOT = -1
WALL_ID_BASE = -2     # box walls are partners -2..-7 (face index 0..5)
MESH_PARTNER = -100   # mesh boundary i uses history partner id (-100 - i)

OPEN_ALL = (True,) * 6    # domain = computational bounds, exit deletes
WALLS_ALL = (False,) * 6  # all six faces are solid walls (V&V boxes etc.)


@wp.func
def wall_overlap(face: int, p: wp.vec3, r: float,
                 box_lo: wp.vec3, box_hi: wp.vec3) -> wp.vec4:
    """Inward normal (xyz) and overlap (w) for axis-aligned wall face 0..5."""
    out = wp.vec4(0.0, 0.0, 0.0, -1.0)
    if face == 0:
        out = wp.vec4(1.0, 0.0, 0.0, r - (p[0] - box_lo[0]))
    elif face == 1:
        out = wp.vec4(-1.0, 0.0, 0.0, r - (box_hi[0] - p[0]))
    elif face == 2:
        out = wp.vec4(0.0, 1.0, 0.0, r - (p[1] - box_lo[1]))
    elif face == 3:
        out = wp.vec4(0.0, -1.0, 0.0, r - (box_hi[1] - p[1]))
    elif face == 4:
        out = wp.vec4(0.0, 0.0, 1.0, r - (p[2] - box_lo[2]))
    else:
        out = wp.vec4(0.0, 0.0, -1.0, r - (box_hi[2] - p[2]))
    return out


@wp.func
def find_or_claim_slot(ids: wp.array2d(dtype=wp.int32), i: int, partner: int,
                       k_slots: int) -> int:
    """Slot index holding `partner`, claiming an empty slot if new; -1 if full."""
    free = int(-1)
    for k in range(k_slots):
        pid = ids[i, k]
        if pid == partner:
            return k
        if pid == EMPTY_SLOT and free == -1:
            free = k
    if free != -1:
        ids[i, free] = partner
    return free


@wp.func
def find_slot(ids: wp.array2d(dtype=wp.int32), i: int, partner: int,
              k_slots: int) -> int:
    """Read-only slot lookup (no claiming); -1 if `partner` is absent."""
    for k in range(k_slots):
        if ids[i, k] == partner:
            return k
    return -1


@wp.kernel
def prune_slots(
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    ids: wp.array2d(dtype=wp.int32),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    md_aux: wp.array2d(dtype=wp.vec3),
    md_dir: wp.array2d(dtype=wp.vec3),
    is_md: int,
    k_slots: int,
    n_mesh: int,
    mesh_ids: wp.array(dtype=wp.uint64),
    box_lo: wp.vec3,
    box_hi: wp.vec3,
    couple_on: int,
    mw_force: wp.array2d(dtype=wp.vec3),
):
    """Free history slots whose contact no longer overlaps."""
    i = wp.tid()
    pi = x[i]
    ri = radius[i]
    for k in range(k_slots):
        partner = ids[i, k]
        if partner != EMPTY_SLOT:
            # clear last step's reaction staging for every live slot, so a
            # slot compute_forces does not re-stage this step (separated, or
            # the rare dm<=1e-9 degenerate hit) gathers as zero, never stale.
            # Empty slots are zero by the allocation invariant.
            if couple_on != 0:
                mw_force[i, k] = wp.vec3(0.0, 0.0, 0.0)
            alive = False
            if partner >= 0:
                alive = wp.length(pi - x[partner]) < ri + radius[partner]
            elif partner <= MESH_PARTNER:
                mi = MESH_PARTNER - partner
                if mi < n_mesh:
                    mid = mesh_ids[mi]
                    q = wp.mesh_query_point_no_sign(mid, pi, ri)
                    if q.result:
                        cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
                        alive = wp.length(pi - cp) < ri
            else:
                face = -partner + WALL_ID_BASE  # partner = WALL_ID_BASE - face
                ov = wall_overlap(face, pi, ri, box_lo, box_hi)
                alive = ov[3] > 0.0
            if not alive:
                ids[i, k] = EMPTY_SLOT
                xi_t[i, k] = wp.vec3(0.0, 0.0, 0.0)
                th_r[i, k] = wp.vec3(0.0, 0.0, 0.0)
                if is_md != 0:
                    md_aux[i, k] = wp.vec3(0.0, 0.0, 0.0)
                    md_dir[i, k] = wp.vec3(0.0, 0.0, 0.0)


@wp.func
def contact_response(
    delta: float, n: wp.vec3,
    vi: wp.vec3, wi: wp.vec3, ri: float,
    vj: wp.vec3, wj: wp.vec3, rj: float,
    m_eff: float, r_eff: float,
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    md_aux: wp.array2d(dtype=wp.vec3),
    md_dir: wp.array2d(dtype=wp.vec3),
    i: int, k: int,
    model: int, rolling_model: int,
    kn: float, cn: float, kt_lin: float, ct: float,
    e_star: float, g_star: float, beta: float,
    mu_s: float, mu_r: float, dt: float,
) -> wp.spatial_vector:
    """Contact response on the side of particle i; n points from j toward i.

    Reads/writes history springs at row i, slot k (k < 0 => history-free).
    Returns spatial vector (torque, force) on particle i. Evaluated from j's
    side with -n, every term is antisymmetric, so pair copies stay consistent.

    xi_t slot semantics by model: tangential spring DISPLACEMENT for
    linear/hertz (no-slip); tangential FORCE vector for hertz_md. md_aux
    (T_peak, T_rev, N_old) and md_dir (locked loading direction e0) are only
    touched in hertz_md mode (1x1 dummies otherwise).
    """
    # surface relative velocity at contact point
    vrel = vi - vj - wp.cross(wi * ri + wj * rj, n)
    vn = wp.dot(vrel, n)          # < 0 while approaching
    vt = vrel - vn * n

    # normal force + tangential stiffness
    fn = float(0.0)
    kt = float(0.0)
    n_el = float(0.0)
    if model == MODEL_LINEAR:
        fn = kn * delta - cn * vn
        kt = kt_lin
    else:
        k_hz = 4.0 / 3.0 * e_star * wp.sqrt(r_eff * delta)
        fn = k_hz * delta
        n_el = fn                 # elastic Hertz normal (no damping), for MD
        if beta > 0.0:
            # Tsuji/EDEM Hertz-Mindlin normal damping. Uses the NORMAL CONTACT
            # STIFFNESS S_n = 2 E* sqrt(R*delta) (the tangent dFn/ddelta) with the
            # full 2*sqrt(5/6) prefactor. The previous form beta*sqrt(m_eff*k_hz)
            # used the SECANT stiffness k_hz=4/3 E* sqrt(R*delta) and dropped the
            # prefactor -> 0.4472x too weak -> realised restitution ~0.60 for an
            # input e=0.30. This form yields e_eff == input e (see test_restitution).
            s_n = 2.0 * e_star * wp.sqrt(r_eff * delta)
            fn = fn - 2.0 * wp.sqrt(5.0 / 6.0) * beta * wp.sqrt(m_eff * s_n) * vn
        kt = 8.0 * g_star * wp.sqrt(r_eff * delta)   # Mindlin no-slip

    f = fn * n
    t = wp.vec3(0.0, 0.0, 0.0)
    fn_pos = wp.max(fn, 0.0)

    xi = wp.vec3(0.0, 0.0, 0.0)
    th = wp.vec3(0.0, 0.0, 0.0)
    if k >= 0:
        xi = xi_t[i, k]
        th = th_r[i, k]

    if model == MODEL_HERTZ_MD and mu_s > 0.0 and kt > 0.0:
        # Mindlin-Deresiewicz partial-slip tangential force, incremental
        # Thornton-Randall (1988) form. provenance: see register #20.
        # Signed 1D skeleton tau = T.e0 along a locked loading direction e0
        # (lateral component uses the same scaled stiffness). theta^3 is
        # clamped multiplicatively (G-6); the full-stick guard
        # kt|ds| <= mu dN matches the branch value EXACTLY at the boundary
        # (dtau = kt ds on both sides), so the force is C0 there (G-4).
        T = xi - wp.dot(xi, n) * n            # corotate force into plane
        aux = wp.vec3(0.0, 0.0, 0.0)
        e0 = wp.vec3(0.0, 0.0, 0.0)
        if k >= 0:
            aux = md_aux[i, k]
            e0 = md_dir[i, k]
        t_peak = aux[0]
        t_rev = aux[1]
        dN = n_el - aux[2]                    # normal-force increment
        limit = mu_s * n_el                   # friction limit (elastic N)

        dd = vt * dt                          # tangential displacement incr.
        e0 = e0 - wp.dot(e0, n) * n           # corotate locked direction
        e0l = wp.length(e0)
        if e0l > 1.0e-12:
            e0 = e0 / e0l
        else:
            ddl = wp.length(dd)
            if ddl > 1.0e-12:
                e0 = -dd / ddl                # virgin: load along -slip
        tau = wp.dot(T, e0)
        ds = -wp.dot(dd, e0)                  # > 0 drives tau up (loading)
        dperp = dd + ds * e0                  # lateral displacement incr.

        theta = float(0.0)
        if limit > 1.0e-12:
            if dN > 0.0 and kt * wp.abs(ds) <= mu_s * dN:
                theta = 1.0                   # full stick (MD case: growing
                                              # N outruns tangential demand)
            else:
                # stick-fraction theta = c/a at the CURRENT friction limit
                # (Cattaneo-Mindlin loading + Masing-doubled unload/reload;
                # the O(dt) mu*dN correction inside theta^3 cancels as dt->0
                # and its sign context could not be pinned across sources,
                # so it is omitted — the dN force term below is kept)
                th3 = float(0.0)
                if ds >= 0.0:
                    if tau >= t_peak - 1.0e-6 * limit:    # virgin loading
                        th3 = 1.0 - tau / limit
                    else:                                  # reloading
                        th3 = 1.0 - (tau - t_rev) / (2.0 * limit)
                else:                                      # unloading
                    th3 = 1.0 - (t_peak - tau) / (2.0 * limit)
                # floor at MD_TH3_FLOOR (not 0) so the cube-root adjoint stays
                # finite at gross sliding; upper clamp guards reload overshoot
                theta = wp.pow(wp.clamp(th3, MD_TH3_FLOOR, 1.0), 1.0 / 3.0)

        sgn = float(1.0)
        if ds < 0.0:
            sgn = -1.0
        tau = tau + kt * theta * ds + sgn * mu_s * (1.0 - theta) * dN
        t_perp = (T - wp.dot(T, e0) * e0) - kt * theta * dperp

        T = tau * e0 + t_perp
        tmag = wp.length(T)
        if tmag > limit:                      # Coulomb cone (gross sliding)
            if tmag > 1.0e-12:
                T = T * (limit / tmag)
            tau = wp.dot(T, e0)
        if ds >= 0.0:                         # track peak / valley
            t_peak = wp.max(t_peak, tau)
        else:
            t_rev = wp.min(t_rev, tau)
        t_peak = wp.min(t_peak, limit)        # turning points shrink with
        t_rev = wp.max(t_rev, -limit)         # the friction limit

        f = f + T
        t = t + wp.cross(-(ri - 0.5 * delta) * n, T)
        xi = T                                # md mode: xi_t stores force
        if k >= 0:
            md_aux[i, k] = wp.vec3(t_peak, t_rev, n_el)
            md_dir[i, k] = e0
    elif mu_s > 0.0 and kt > 0.0:
        # tangential history spring with Coulomb-cone projection
        xi = xi - wp.dot(xi, n) * n          # keep spring in tangent plane
        xi = xi + vt * dt
        ft_vec = -kt * xi - ct * vt
        ft_mag = wp.length(ft_vec)
        f_cap = mu_s * fn_pos
        if ft_mag > f_cap:
            if ft_mag > 1.0e-12:
                ft_vec = ft_vec * (f_cap / ft_mag)
            # spring follows the capped force (sliding)
            xi = -(ft_vec + ct * vt) / kt
        f = f + ft_vec
        t = t + wp.cross(-(ri - 0.5 * delta) * n, ft_vec)

    # rolling resistance: ROCKY_A (Rocky Type A) / CDT (Ai et al.) / EPSD (spring)
    if rolling_model == ROLL_ROCKY_A and mu_r > 0.0:
        # Rocky "Type A" constant moment (Tech Manual Eq 2.32):
        #   M = -mu_r |r| Fn (w/|w|),  |r| = ri (centroid->contact = particle radius),
        #   w = THIS particle's OWN angular velocity (absolute spin), NOT relative rolling.
        # The per-particle loop applies to i; j gets its own term when processed. Damps
        # all spin (incl. co-rotating contacts) -> stronger / less-saturating in piles than
        # CDT; lever ri (vs CDT's reduced r_eff=r/2 on PP) -> matches Rocky's repose angle.
        w_mag = wp.length(wi)
        if w_mag > 1.0e-12:
            t = t - (mu_r * ri * fn_pos) * (wi / w_mag)
    elif rolling_model == ROLL_CDT and mu_r > 0.0:
        # Ai et al. Model A / EDEM "standard rolling friction": constant torque
        # mu_r * r_eff * |Fn| opposing the RELATIVE rolling direction. No spring ->
        # th untouched (0 rolling PE).
        w_rel = wi - wj
        w_roll = w_rel - wp.dot(w_rel, n) * n
        wr_mag = wp.length(w_roll)
        if wr_mag > 1.0e-12:
            t = t - (mu_r * r_eff * fn_pos) * (w_roll / wr_mag)
    elif mu_r > 0.0 and kt > 0.0:
        # EPSD rolling resistance spring with saturation
        w_rel = wi - wj
        w_roll = w_rel - wp.dot(w_rel, n) * n
        th = th - wp.dot(th, n) * n
        th = th + w_roll * dt
        k_r = kt * r_eff * r_eff
        m_vec = -k_r * th
        m_cap = mu_r * r_eff * fn_pos
        m_mag = wp.length(m_vec)
        if m_mag > m_cap:
            if m_mag > 1.0e-12:
                m_vec = m_vec * (m_cap / m_mag)
            th = -m_vec / k_r
        t = t + m_vec

    if k >= 0:
        xi_t[i, k] = xi
        th_r[i, k] = th

    return wp.spatial_vector(t, f)


@wp.func
def capillary_willett(dist: float, ri: float, rj: float,
                      gamma: float, vol: float, theta: float) -> float:
    """Simplified-Willett capillary force magnitude (attractive, >= 0) for a
    pendular liquid bridge of fixed volume `vol` between two spheres.

    provenance: see register #19 (PUBLIC). Force fit: Willett, Adams, Johnson
    & Seville, Langmuir 16 (2000) 9396. Rupture distance: Lian, Thornton &
    Adams, J. Colloid Interface Sci. 161 (1993) 138. Returns 0 beyond rupture.

        R   = 2 ri rj / (ri + rj)           Willett effective radius
        V*  = V / R^3
        S   = dist - (ri + rj)              surface separation (clamp >= 0)
        S+  = S / sqrt(4 V / R)             scaled separation
        F*  = cos(theta) / (1 + 2.1 S+ + 10 S+^2)
        F   = 2 pi R gamma F*               (attractive)
        S_c = (1 + theta/2)(V*^(1/3) + V*^(2/3)/10) R   rupture distance

    In overlap (S < 0) the bridge force saturates at its contact plateau
    2 pi R gamma cos(theta) (S+ clamped to 0); the repulsive contact force is
    handled separately, so the two add to the correct net normal force.
    """
    rw = 2.0 * ri * rj / (ri + rj)
    cbrt = wp.pow(vol / (rw * rw * rw), 1.0 / 3.0)   # V*^(1/3)
    s_c = (1.0 + 0.5 * theta) * (cbrt + cbrt * cbrt / 10.0) * rw
    s = dist - (ri + rj)
    if s >= s_c:
        return 0.0
    s_plus = wp.max(s, 0.0) / wp.sqrt(4.0 * vol / rw)
    f_star = wp.cos(theta) / (1.0 + 2.1 * s_plus + 10.0 * s_plus * s_plus)
    return 2.0 * 3.141592653589793 * rw * gamma * f_star


@wp.func
def capillary_pe(dist: float, ri: float, rj: float,
                 gamma: float, vol: float, theta: float) -> float:
    """Potential energy of a pendular liquid bridge (provenance #19),
    referenced to U = 0 at rupture: U(S) = -integral_S^{S_c} F dS, which is
    NEGATIVE (a bound pair). The simplified-Willett force is conservative and
    single-valued in the surface separation S, so U is EXACT. The inner
    integral is analytic:
        integral dS+ / (1 + 2.1 S+ + 10 S+^2)
            = (2/sqrt(D)) atan((20 S+ + 2.1)/sqrt(D)),   D = 4*10 - 2.1^2 = 35.59
    In overlap (S < 0) the plateau force 2 pi R gamma cos(theta) adds linearly.
    """
    rw = 2.0 * ri * rj / (ri + rj)
    cbrt = wp.pow(vol / (rw * rw * rw), 1.0 / 3.0)
    s_c = (1.0 + 0.5 * theta) * (cbrt + cbrt * cbrt / 10.0) * rw
    s = dist - (ri + rj)
    if s >= s_c:
        return 0.0
    pref = 2.0 * 3.141592653589793 * rw * gamma * wp.cos(theta)
    lscale = wp.sqrt(4.0 * vol / rw)
    sqrt_d = wp.sqrt(35.59)
    sc_plus = s_c / lscale
    s_plus = wp.max(s, 0.0) / lscale
    # work to separate from max(S,0) out to rupture (>= 0)
    work = pref * lscale * (2.0 / sqrt_d) * (
        wp.atan((20.0 * sc_plus + 2.1) / sqrt_d)
        - wp.atan((20.0 * s_plus + 2.1) / sqrt_d))
    if s < 0.0:
        work = work + pref * (-s)        # plateau over the overlap part
    return -work                          # U = -work (0 at rupture, bound < 0)


@wp.kernel
def compute_forces(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    mat: wp.array(dtype=wp.int32),
    flags: wp.array(dtype=wp.int32),
    clump_id: wp.array(dtype=wp.int32),
    f: wp.array(dtype=wp.vec3),
    tq: wp.array(dtype=wp.vec3),
    ids: wp.array2d(dtype=wp.int32),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    md_aux: wp.array2d(dtype=wp.vec3),
    md_dir: wp.array2d(dtype=wp.vec3),
    k_slots: int,
    max_radius: float,
    model: int,
    rolling_model: int,
    kn_t: wp.array2d(dtype=float), cn_t: wp.array2d(dtype=float),
    kt_t: wp.array2d(dtype=float), ct_t: wp.array2d(dtype=float),
    es_t: wp.array2d(dtype=float), gs_t: wp.array2d(dtype=float),
    be_t: wp.array2d(dtype=float),
    mus_t: wp.array2d(dtype=float), mur_t: wp.array2d(dtype=float),
    wall_mat: int,
    n_mesh: int,
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_mats: wp.array(dtype=wp.int32),
    mesh_vels: wp.array(dtype=wp.vec3),
    mesh_omegas: wp.array(dtype=wp.vec3),
    mesh_pivots: wp.array(dtype=wp.vec3),
    mesh_vert_vel: wp.array(dtype=wp.vec3),     # F3: per-vertex surface velocity (concat)
    mesh_vert_off: wp.array(dtype=wp.int32),    # F3: per-mesh start offset into mesh_vert_vel
    mesh_deformable: wp.array(dtype=wp.int32),  # F3: 1 -> interp per-vertex vel, 0 -> rigid
    periodic: wp.vec3i,
    open_mask: int,
    dt: float,
    box_lo: wp.vec3, box_hi: wp.vec3,
    lb_gamma: float, lb_vol: float, lb_theta: float, lb_scmax: float,
    overflow: wp.array(dtype=wp.int32),
    couple_on: int,
    mw_force: wp.array2d(dtype=wp.vec3),
    mw_point: wp.array2d(dtype=wp.vec3),
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    if (flags[i] & INACTIVE) != 0:
        f[i] = wp.vec3(0.0, 0.0, 0.0)
        tq[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    pi = x[i]
    vi = v[i]
    wi = w[i]
    ri = radius[i]
    mi = mass[i]
    mati = mat[i]
    fi = wp.vec3(0.0, 0.0, 0.0)
    ti = wp.vec3(0.0, 0.0, 0.0)
    zero = wp.vec3(0.0, 0.0, 0.0)

    # particle-particle (same-clump members never contact each other)
    ci = clump_id[i]
    q_rad = ri + max_radius
    if lb_gamma > 0.0:
        q_rad = q_rad + lb_scmax        # widen to catch pendular-bridge pairs
    query = wp.hash_grid_query(grid, pi, q_rad)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if (j != i and (flags[j] & INACTIVE) == 0
                and (ci < 0 or clump_id[j] != ci)):
            d = pi - x[j]
            dist = wp.length(d)
            rj = radius[j]
            if dist > 1.0e-9:
                n = d / dist
                if dist < ri + rj:
                    delta = ri + rj - dist
                    mj = mass[j]
                    m_eff = mi * mj / (mi + mj)
                    r_eff = ri * rj / (ri + rj)
                    mb = mat[j]
                    k = find_or_claim_slot(ids, i, j, k_slots)
                    # overflow: this side's slot table is full, so the contact
                    # runs history-free. Count it (no silent truncation) so the
                    # degradation surfaces in the run report. A truly two-sided
                    # symmetric degradation needs a separate race-free claim
                    # pass (BACKLOG); single-sided overflow is rare because the
                    # runner auto-expands k_slots to <=64.
                    if k < 0:
                        wp.atomic_add(overflow, 0, 1)
                    ft = contact_response(
                        delta, n, vi, wi, ri, v[j], w[j], rj, m_eff, r_eff,
                        xi_t, th_r, md_aux, md_dir, i, k,
                        model, rolling_model, kn_t[mati, mb], cn_t[mati, mb],
                        kt_t[mati, mb], ct_t[mati, mb],
                        es_t[mati, mb], gs_t[mati, mb], be_t[mati, mb],
                        mus_t[mati, mb], mur_t[mati, mb], dt)
                    ti += wp.spatial_top(ft)
                    fi += wp.spatial_bottom(ft)
                if lb_gamma > 0.0:
                    # pendular liquid bridge: attractive, pulls i toward j
                    # (along -n); active in overlap and out to rupture.
                    fcap = capillary_willett(dist, ri, rj,
                                             lb_gamma, lb_vol, lb_theta)
                    fi = fi - fcap * n

    # box walls (m_eff = mi, r_eff = ri for sphere-plane); none on periodic
    # axes; open (outflow) faces have no walls either
    for face in range(6):
        if periodic[face >> 1] != 0 or ((open_mask >> face) & 1) != 0:
            continue
        ov = wall_overlap(face, pi, ri, box_lo, box_hi)
        if ov[3] > 0.0:
            n = wp.vec3(ov[0], ov[1], ov[2])
            partner = WALL_ID_BASE - face
            k = find_or_claim_slot(ids, i, partner, k_slots)
            ft = contact_response(
                ov[3], n, vi, wi, ri, zero, zero, ri, mi, ri,
                xi_t, th_r, md_aux, md_dir, i, k,
                model, rolling_model, kn_t[mati, wall_mat], cn_t[mati, wall_mat],
                kt_t[mati, wall_mat], ct_t[mati, wall_mat],
                es_t[mati, wall_mat], gs_t[mati, wall_mat],
                be_t[mati, wall_mat],
                mus_t[mati, wall_mat], mur_t[mati, wall_mat], dt)
            ti += wp.spatial_top(ft)
            fi += wp.spatial_bottom(ft)

    # triangle-mesh boundaries (closest-point; face/edge/vertex uniformly)
    for mesh_i in range(n_mesh):
        mid = mesh_ids[mesh_i]
        q = wp.mesh_query_point_no_sign(mid, pi, ri)
        if q.result:
            cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
            dm = wp.length(pi - cp)
            if dm < ri and dm > 1.0e-9:
                nm = (pi - cp) / dm             # surface -> particle center
                mmat = mesh_mats[mesh_i]
                # rigid-body surface velocity of the (possibly moving) mesh
                vmesh = (mesh_vels[mesh_i]
                         + wp.cross(mesh_omegas[mesh_i],
                                    cp - mesh_pivots[mesh_i]))
                # F3: deformable mesh -> surface velocity from per-vertex field,
                # barycentric-interpolated at the contact point (same (u,v)
                # convention as mesh_eval_position: w0=1-u-v on the face's v0).
                # Default branch (deformable=0) is byte-identical to before.
                if mesh_deformable[mesh_i] != 0:
                    off = mesh_vert_off[mesh_i]
                    i0 = wp.mesh_get_index(mid, q.face * 3 + 0)
                    i1 = wp.mesh_get_index(mid, q.face * 3 + 1)
                    i2 = wp.mesh_get_index(mid, q.face * 3 + 2)
                    w0 = 1.0 - q.u - q.v
                    vmesh = (w0 * mesh_vert_vel[off + i0]
                             + q.u * mesh_vert_vel[off + i1]
                             + q.v * mesh_vert_vel[off + i2])
                k = find_or_claim_slot(ids, i, MESH_PARTNER - mesh_i, k_slots)
                ft = contact_response(
                    ri - dm, nm, vi, wi, ri, vmesh, zero, ri, mi, ri,
                    xi_t, th_r, md_aux, md_dir, i, k,
                    model, rolling_model, kn_t[mati, mmat], cn_t[mati, mmat],
                    kt_t[mati, mmat], ct_t[mati, mmat],
                    es_t[mati, mmat], gs_t[mati, mmat],
                    be_t[mati, mmat],
                    mus_t[mati, mmat], mur_t[mati, mmat], dt)
                ti += wp.spatial_top(ft)
                fi += wp.spatial_bottom(ft)
                if couple_on != 0:
                    if k >= 0:
                        # stage the reaction wrench for coupler gathers:
                        # force ON the mesh (Newton 3rd) + world contact
                        # point. Own (i,k) cell — no atomics (T0-16/E-1).
                        mw_force[i, k] = -wp.spatial_bottom(ft)
                        mw_point[i, k] = cp
                    else:
                        # slot table full: this contact's reaction cannot be
                        # staged and is lost to the coupler. Count it (no
                        # silent truncation); only counted with coupling on
                        # so the pp-overflow metric is unchanged otherwise.
                        wp.atomic_add(overflow, 0, 1)

    f[i] = fi
    tq[i] = ti


@wp.func
def contact_elastic_pe(
    delta: float, r_eff: float, share: float,
    ids: wp.array2d(dtype=wp.int32),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    i: int, partner: int, k_slots: int,
    model: int, kn: float, kt_lin: float,
    e_star: float, g_star: float, mu_s: float, mu_r: float,
) -> float:
    """Elastic energy stored in one contact, scaled by `share`.

    share = 0.5 for particle pairs (each side holds a duplicate spring),
    1.0 for walls. Normal PE: 0.5 kn d^2 (linear) or (8/15) E* sqrt(R) d^2.5
    (Hertz). Tangential/rolling springs add 0.5 k |s|^2 each.

    hertz_md: xi_t stores the tangential FORCE T; 0.5|T|^2/kt is the
    no-slip-limit-EXACT elastic energy and a partial-slip APPROXIMATION at
    large slip (initial-stiffness estimate; true secant stiffness is softer,
    so it under-counts). Rolling PE is exact in every model.
    """
    pe = float(0.0)
    kt = float(0.0)
    if model == MODEL_LINEAR:
        pe = 0.5 * kn * delta * delta
        kt = kt_lin
    else:
        pe = 8.0 / 15.0 * e_star * wp.sqrt(r_eff) * delta * delta * wp.sqrt(delta)
        kt = 8.0 * g_star * wp.sqrt(r_eff * delta)
    if mu_s > 0.0 and kt > 0.0:
        k = find_slot(ids, i, partner, k_slots)
        if k >= 0:
            xi = xi_t[i, k]
            if model == MODEL_HERTZ_MD:
                pe = pe + 0.5 * wp.dot(xi, xi) / kt     # xi = force T (approx)
            else:
                pe = pe + 0.5 * kt * wp.dot(xi, xi)     # xi = displacement
            if mu_r > 0.0:
                th = th_r[i, k]
                k_r = kt * r_eff * r_eff
                pe = pe + 0.5 * k_r * wp.dot(th, th)
    return pe * share


@wp.kernel
def compute_energy(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    mat: wp.array(dtype=wp.int32),
    flags: wp.array(dtype=wp.int32),
    clump_id: wp.array(dtype=wp.int32),
    inv_inertia: wp.array(dtype=float),
    ids: wp.array2d(dtype=wp.int32),
    xi_t: wp.array2d(dtype=wp.vec3),
    th_r: wp.array2d(dtype=wp.vec3),
    k_slots: int,
    max_radius: float,
    model: int,
    kn_t: wp.array2d(dtype=float), kt_t: wp.array2d(dtype=float),
    es_t: wp.array2d(dtype=float), gs_t: wp.array2d(dtype=float),
    mus_t: wp.array2d(dtype=float), mur_t: wp.array2d(dtype=float),
    wall_mat: int,
    n_mesh: int,
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_mats: wp.array(dtype=wp.int32),
    periodic: wp.vec3i,
    open_mask: int,
    gravity: wp.vec3,
    box_lo: wp.vec3, box_hi: wp.vec3,
    lb_gamma: float, lb_vol: float, lb_theta: float, lb_scmax: float,
    e_kin: wp.array(dtype=float),
    e_pot: wp.array(dtype=float),
    e_grav: wp.array(dtype=float),
    e_cap: wp.array(dtype=float),
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    if (flags[i] & INACTIVE) != 0:
        e_kin[i] = 0.0
        e_pot[i] = 0.0
        e_grav[i] = 0.0
        return
    pi = x[i]
    ri = radius[i]
    mi = mass[i]
    mati = mat[i]

    e_kin[i] = (0.5 * mi * wp.dot(v[i], v[i])
                + 0.5 * (1.0 / inv_inertia[i]) * wp.dot(w[i], w[i]))
    e_grav[i] = -mi * wp.dot(gravity, pi)

    pe = float(0.0)
    cap = float(0.0)
    ci = clump_id[i]
    q_rad = ri + max_radius
    if lb_gamma > 0.0:
        q_rad = q_rad + lb_scmax
    query = wp.hash_grid_query(grid, pi, q_rad)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if (j != i and (flags[j] & INACTIVE) == 0
                and (ci < 0 or clump_id[j] != ci)):
            d = pi - x[j]
            dist = wp.length(d)
            rj = radius[j]
            if dist > 1.0e-9:
                if dist < ri + rj:
                    delta = ri + rj - dist
                    r_eff = ri * rj / (ri + rj)
                    mb = mat[j]
                    pe += contact_elastic_pe(
                        delta, r_eff, 0.5, ids, xi_t, th_r, i, j, k_slots,
                        model, kn_t[mati, mb], kt_t[mati, mb],
                        es_t[mati, mb], gs_t[mati, mb],
                        mus_t[mati, mb], mur_t[mati, mb])
                if lb_gamma > 0.0:    # bridge PE, shared 0.5 (both sides count)
                    cap += 0.5 * capillary_pe(dist, ri, rj,
                                              lb_gamma, lb_vol, lb_theta)
    for face in range(6):
        if periodic[face >> 1] != 0 or ((open_mask >> face) & 1) != 0:
            continue
        ov = wall_overlap(face, pi, ri, box_lo, box_hi)
        if ov[3] > 0.0:
            pe += contact_elastic_pe(
                ov[3], ri, 1.0, ids, xi_t, th_r, i, WALL_ID_BASE - face,
                k_slots, model, kn_t[mati, wall_mat], kt_t[mati, wall_mat],
                es_t[mati, wall_mat], gs_t[mati, wall_mat],
                mus_t[mati, wall_mat], mur_t[mati, wall_mat])
    for mesh_i in range(n_mesh):
        mid = mesh_ids[mesh_i]
        q = wp.mesh_query_point_no_sign(mid, pi, ri)
        if q.result:
            cp = wp.mesh_eval_position(mid, q.face, q.u, q.v)
            dm = wp.length(pi - cp)
            if dm < ri and dm > 1.0e-9:
                mmat = mesh_mats[mesh_i]
                pe += contact_elastic_pe(
                    ri - dm, ri, 1.0, ids, xi_t, th_r, i,
                    MESH_PARTNER - mesh_i,
                    k_slots, model, kn_t[mati, mmat], kt_t[mati, mmat],
                    es_t[mati, mmat], gs_t[mati, mmat],
                    mus_t[mati, mmat], mur_t[mati, mmat])
    e_pot[i] = pe
    e_cap[i] = cap


BOND_EMPTY = -1
BOND_BROKEN = -2


@wp.kernel
def compute_bond_energy(
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    b_ids: wp.array2d(dtype=wp.int32),
    b_fn: wp.array2d(dtype=float),
    b_fs: wp.array2d(dtype=wp.vec3),
    b_mt: wp.array2d(dtype=float),
    b_mb: wp.array2d(dtype=wp.vec3),
    kb_slots: int,
    knb: float, ksb: float, lam: float,
    e_bond: wp.array(dtype=float),
):
    """Parallel-bond elastic energy: 0.5 F^2/k for axial/shear/twist/bend.
    Pre-failure the bond is linear-elastic, so each term is EXACT (the stored
    force maps one-to-one to the elastic deformation; corotation is an
    isometry and does not dissipate). Geometry (area, i_mom, j_mom) and
    stiffnesses mirror bond_forces exactly. share = 0.5 because both sides
    hold a duplicate of the bond state.
    """
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        e_bond[i] = 0.0
        return
    pe = float(0.0)
    for k in range(kb_slots):
        j = b_ids[i, k]
        if j >= 0:
            if (flags[j] & INACTIVE) != 0:
                continue
            rb = lam * wp.min(radius[i], radius[j])
            area = math.pi * rb * rb
            i_mom = 0.25 * math.pi * rb * rb * rb * rb
            j_mom = 2.0 * i_mom
            fn = b_fn[i, k]
            fs = b_fs[i, k]
            mt = b_mt[i, k]
            mb = b_mb[i, k]
            pe = pe + 0.5 * fn * fn / (knb * area)
            pe = pe + 0.5 * wp.dot(fs, fs) / (ksb * area)
            pe = pe + 0.5 * mt * mt / (ksb * j_mom)
            pe = pe + 0.5 * wp.dot(mb, mb) / (knb * i_mom)
    e_bond[i] = 0.5 * pe


@wp.kernel
def bond_forces(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    f: wp.array(dtype=wp.vec3),
    tq: wp.array(dtype=wp.vec3),
    b_ids: wp.array2d(dtype=wp.int32),
    b_fn: wp.array2d(dtype=float),
    b_fs: wp.array2d(dtype=wp.vec3),
    b_mt: wp.array2d(dtype=float),
    b_mb: wp.array2d(dtype=wp.vec3),
    kb_slots: int,
    knb: float, ksb: float,          # bond stiffnesses [Pa/m]
    sig_c: float, tau_c: float,      # strengths [Pa]
    lam: float,                      # bond radius factor
    periodic: wp.vec3i,
    box_lo: wp.vec3, box_hi: wp.vec3,
    dt: float,
):
    """Parallel-bond (BPM) forces/moments, Potyondy & Cundall (2004).

    Incremental updates of axial force, shear force, twisting and bending
    moments from relative motion at the bond midpoint; tensile/shear failure
    by maximum-stress criteria. Each side of a pair holds its own copy of the
    bond state; all updates are antisymmetric (force/shear) or symmetric
    (moments split into twist/bend about n), so the copies agree and both
    sides reach the failure verdict on the same step without communication.
    Adds into f/tq (launch after compute_forces, which overwrites them).
    """
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        return
    fi = wp.vec3(0.0, 0.0, 0.0)
    ti = wp.vec3(0.0, 0.0, 0.0)
    for k in range(kb_slots):
        j = b_ids[i, k]
        if j >= 0:
            # bonds to parked (INACTIVE) particles stay frozen
            if (flags[j] & INACTIVE) != 0:
                continue
            d = x[i] - x[j]
            # minimum image on periodic axes: a wrap teleport must not flip
            # the bond vector (review_d6 finding, HIGH)
            for ax in range(3):
                if periodic[ax] != 0:
                    span = box_hi[ax] - box_lo[ax]
                    d[ax] = d[ax] - span * wp.round(d[ax] / span)
            dist = wp.length(d)
            if dist > 1.0e-9:
                n = d / dist
                half = 0.5 * dist               # shared bond midpoint lever
                rb = lam * wp.min(radius[i], radius[j])
                area = math.pi * rb * rb
                i_mom = 0.25 * math.pi * rb * rb * rb * rb
                j_mom = 2.0 * i_mom

                # relative velocity at the bond midpoint + relative rotation
                vrel = (v[i] - v[j]
                        - wp.cross((w[i] + w[j]) * half, n))
                vn = wp.dot(vrel, n)            # >0 stretching
                vt = vrel - vn * n
                w_rel = w[i] - w[j]
                wn = wp.dot(w_rel, n)           # twist rate
                wb = w_rel - wn * n             # bending rate

                # corotate the stored shear force and bending moment with the
                # bond's incremental rotation BEFORE updating, so they track the
                # bond axis under large rotation instead of merely projecting
                # onto the current plane (the old projection let them lag -> slow
                # drift). theta = bond-axis tilt (centres' perpendicular relative
                # velocity) + mean twist about n. theta is invariant under the
                # i<->j swap (n->-n, v_cen->-v_cen), so the antisymmetric pair
                # copies stay consistent. axial fn and twist mt are scalars
                # rebuilt along the current n each step, so they need no rotation.
                v_cen = v[i] - v[j]
                w_mean = 0.5 * (w[i] + w[j])
                theta = (wp.cross(n, v_cen) / dist
                         + n * wp.dot(w_mean, n)) * dt

                # incremental updates: accumulate with minus sign so each
                # spring RESISTS the motion (restoring)
                fn = b_fn[i, k] + knb * area * vn * dt
                fs = b_fs[i, k]
                fs = fs + wp.cross(theta, fs)        # corotate
                fs = fs - wp.dot(fs, n) * n          # numerical re-projection
                fs = fs - ksb * area * vt * dt
                mt = b_mt[i, k] - ksb * j_mom * wn * dt
                mb = b_mb[i, k]
                mb = mb + wp.cross(theta, mb)        # corotate
                mb = mb - wp.dot(mb, n) * n
                mb = mb - knb * i_mom * wb * dt

                # maximum-stress failure (PC2004 eqs.)
                sig_max = fn / area + wp.length(mb) * rb / i_mom
                tau_max = wp.length(fs) / area + wp.abs(mt) * rb / j_mom
                if sig_max >= sig_c or tau_max >= tau_c:
                    b_ids[i, k] = BOND_BROKEN
                    b_fn[i, k] = 0.0
                    b_fs[i, k] = wp.vec3(0.0, 0.0, 0.0)
                    b_mt[i, k] = 0.0
                    b_mb[i, k] = wp.vec3(0.0, 0.0, 0.0)
                else:
                    b_fn[i, k] = fn
                    b_fs[i, k] = fs
                    b_mt[i, k] = mt
                    b_mb[i, k] = mb
                    # tension resists stretching: force on i along -n
                    fi += -fn * n + fs
                    ti += (mt * n + mb
                           + wp.cross(-half * n, fs))
    f[i] = f[i] + fi
    tq[i] = tq[i] + ti


@wp.kernel
def clump_reduce(
    x: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    tq: wp.array(dtype=wp.vec3),
    c_members: wp.array(dtype=wp.int32),
    c_start: wp.array(dtype=wp.int32),
    c_x: wp.array(dtype=wp.vec3),
    c_f: wp.array(dtype=wp.vec3),
    c_t: wp.array(dtype=wp.vec3),
):
    """Sum member forces/torques to the clump COM (one thread per clump)."""
    c = wp.tid()
    fs = wp.vec3(0.0, 0.0, 0.0)
    ts = wp.vec3(0.0, 0.0, 0.0)
    com = c_x[c]
    for k in range(c_start[c], c_start[c + 1]):
        i = c_members[k]
        fs += f[i]
        ts += tq[i] + wp.cross(x[i] - com, f[i])
    c_f[c] = fs
    c_t[c] = ts


@wp.kernel
def clump_integrate(
    c_x: wp.array(dtype=wp.vec3),
    c_q: wp.array(dtype=wp.quat),
    c_v: wp.array(dtype=wp.vec3),
    c_w: wp.array(dtype=wp.vec3),
    c_f: wp.array(dtype=wp.vec3),
    c_t: wp.array(dtype=wp.vec3),
    c_inv_mass: wp.array(dtype=float),
    c_inv_inertia_b: wp.array(dtype=wp.mat33),   # body frame
    gravity: wp.vec3,
    global_damping: float,
    dt: float,
):
    """Rigid-body update: semi-implicit Euler with body-frame Euler equations
    (I_world = R I_b R^T; gyroscopic term included)."""
    c = wp.tid()
    damp = wp.max(0.0, 1.0 - global_damping * dt)
    rot = wp.quat_to_matrix(c_q[c])
    inv_iw = rot * c_inv_inertia_b[c] * wp.transpose(rot)
    # angular: dw = I^-1 (T - w x (I w))
    iw = wp.inverse(inv_iw)
    w0 = c_w[c] * damp
    dw = inv_iw * (c_t[c] - wp.cross(w0, iw * w0))
    w_new = w0 + dw * dt
    c_w[c] = w_new
    v_new = c_v[c] * damp + (c_f[c] * c_inv_mass[c] + gravity) * dt
    c_v[c] = v_new
    c_x[c] = c_x[c] + v_new * dt
    dq = wp.quat(w_new[0], w_new[1], w_new[2], 0.0) * c_q[c]
    q = wp.normalize(wp.quat(
        c_q[c][0] + 0.5 * dt * dq[0], c_q[c][1] + 0.5 * dt * dq[1],
        c_q[c][2] + 0.5 * dt * dq[2], c_q[c][3] + 0.5 * dt * dq[3]))
    c_q[c] = q


@wp.kernel
def clump_scatter(
    c_members: wp.array(dtype=wp.int32),
    c_start: wp.array(dtype=wp.int32),
    c_offsets: wp.array(dtype=wp.vec3),          # body frame, member order
    c_x: wp.array(dtype=wp.vec3),
    c_q: wp.array(dtype=wp.quat),
    c_v: wp.array(dtype=wp.vec3),
    c_w: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
):
    """Write rigid member positions/velocities back to the particle arrays."""
    c = wp.tid()
    com = c_x[c]
    q = c_q[c]
    vv = c_v[c]
    ww = c_w[c]
    for k in range(c_start[c], c_start[c + 1]):
        i = c_members[k]
        r = wp.quat_rotate(q, c_offsets[k])
        x[i] = com + r
        v[i] = vv + wp.cross(ww, r)
        w[i] = ww


@wp.kernel
def advance_mesh_points(
    base: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.vec3),
    axis: wp.vec3,
    pivot0: wp.vec3,
    theta: float,
    disp: wp.vec3,
):
    """Closed-form rigid motion from BASE vertices (no incremental drift):
    p(t) = pivot0 + v*t + R(theta, axis) (p0 - pivot0), with disp = v*t.
    Runs on device — no host round-trip per advance."""
    i = wp.tid()
    rel = base[i] - pivot0
    c = wp.cos(theta)
    s = wp.sin(theta)
    rot = (rel * c + wp.cross(axis, rel) * s
           + axis * wp.dot(axis, rel) * (1.0 - c))
    out[i] = pivot0 + disp + rot


@wp.kernel
def integrate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    tq: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    inv_inertia: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    clump_id: wp.array(dtype=wp.int32),
    gravity: wp.vec3,
    periodic: wp.vec3i,
    open_mask: int,
    max_radius: float,
    removed: wp.array(dtype=wp.int32),
    box_lo: wp.vec3,
    box_hi: wp.vec3,
    global_damping: float,
    dt: float,
):
    i = wp.tid()
    if clump_id[i] >= 0:
        return   # rigid members are driven by clump_scatter
    fl = flags[i]
    if (fl & INACTIVE) != 0:
        v[i] = wp.vec3(0.0, 0.0, 0.0)
        w[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    damp = wp.max(0.0, 1.0 - global_damping * dt)
    if (fl & FIX_TRANSLATION) == 0:
        if global_damping > 0.0:
            v[i] = v[i] * damp
        v[i] = v[i] + (f[i] * inv_mass[i] + gravity) * dt
        p = x[i] + v[i] * dt
        # periodic wrap (per axis); see register: v1 wraps positions only,
        # cross-boundary contact pairs need ghosting (backlog)
        for ax in range(3):
            if periodic[ax] != 0:
                L = box_hi[ax] - box_lo[ax]
                if p[ax] < box_lo[ax]:
                    p[ax] = p[ax] + L
                elif p[ax] >= box_hi[ax]:
                    p[ax] = p[ax] - L
        # open (outflow) faces: fully outside -> remove from the solve
        # (EDEM-style domain exit). Counted, never silent.
        gone = False
        for ax in range(3):
            if periodic[ax] == 0:
                lo_open = (open_mask >> (2 * ax)) & 1
                hi_open = (open_mask >> (2 * ax + 1)) & 1
                if lo_open != 0 and p[ax] < box_lo[ax] - 2.0 * max_radius:
                    gone = True
                if hi_open != 0 and p[ax] > box_hi[ax] + 2.0 * max_radius:
                    gone = True
        if gone:
            flags[i] = fl | INACTIVE | REMOVED
            # park on a sparse line outside the +x/+y/+z corner
            s = 3.0 * max_radius
            x[i] = wp.vec3(box_hi[0] + 10.0 * max_radius + float(i) * s,
                           box_hi[1] + 10.0 * max_radius,
                           box_hi[2] + 10.0 * max_radius)
            v[i] = wp.vec3(0.0, 0.0, 0.0)
            w[i] = wp.vec3(0.0, 0.0, 0.0)
            wp.atomic_add(removed, 0, 1)
            return
        x[i] = p
    else:
        v[i] = wp.vec3(0.0, 0.0, 0.0)
    if (fl & FIX_ROTATION) == 0:
        if global_damping > 0.0:
            w[i] = w[i] * damp
        w[i] = w[i] + tq[i] * inv_inertia[i] * dt
    else:
        w[i] = wp.vec3(0.0, 0.0, 0.0)


def _as_array(val, n):
    a = np.asarray(val, dtype=np.float32)
    if a.ndim == 0:
        a = np.full(n, float(a), dtype=np.float32)
    return a


_TAB_KEYS = ("kn", "cn", "kt", "ct", "es", "gs", "be", "mus", "mur")


def _pair_tables(model, materials, pair_overrides=None):
    """Build symmetric M x M pair-property tables from material definitions.

    Hertz combination rules (Johnson 1985; standard DEM practice):
      1/E*_ab = (1-nu_a^2)/E_a + (1-nu_b^2)/E_b
      1/G*_ab = (2-nu_a)/G_a + (2-nu_b)/G_b,  G = E/(2(1+nu))
      beta (restitution damping): average.
    Friction (mu_s, mu_r): min of the two materials (the softer surface
    governs). Tangential dashpot ct: geometric mean. Linear-model normal/
    tangential stiffness and damping: geometric mean (no universal
    convention — use pair_overrides for any cross pair that matters).

    Returns dict of MxM float32 arrays keyed by _TAB_KEYS.
    """
    m = len(materials)
    tabs = {k: np.zeros((m, m), dtype=np.float32) for k in _TAB_KEYS}
    for a in range(m):
        for b in range(m):
            ma, mb = materials[a], materials[b]
            tabs["mus"][a, b] = min(ma.get("mu", 0.0), mb.get("mu", 0.0))
            tabs["mur"][a, b] = min(ma.get("mu_r", 0.0), mb.get("mu_r", 0.0))
            tabs["ct"][a, b] = math.sqrt(ma.get("ct", 0.0) * mb.get("ct", 0.0))
            if model in (MODEL_HERTZ, MODEL_HERTZ_MD):
                ea, eb = ma["E"], mb["E"]
                na, nb = ma.get("nu", 0.3), mb.get("nu", 0.3)
                ga = ea / (2.0 * (1.0 + na))
                gb = eb / (2.0 * (1.0 + nb))
                tabs["es"][a, b] = 1.0 / ((1 - na * na) / ea + (1 - nb * nb) / eb)
                tabs["gs"][a, b] = 1.0 / ((2 - na) / ga + (2 - nb) / gb)
                tabs["be"][a, b] = 0.5 * (ma.get("beta", 0.0) + mb.get("beta", 0.0))
            else:
                kna, knb = ma["kn"], mb["kn"]
                kta = ma.get("kt", 2.0 / 7.0 * kna)
                ktb = mb.get("kt", 2.0 / 7.0 * knb)
                tabs["kn"][a, b] = math.sqrt(kna * knb)
                tabs["cn"][a, b] = math.sqrt(ma.get("cn", 0.0) * mb.get("cn", 0.0))
                tabs["kt"][a, b] = math.sqrt(kta * ktb)
    if pair_overrides:
        for (a, b), kv in pair_overrides.items():
            for key, val in kv.items():
                tabs[key][a, b] = val
                tabs[key][b, a] = val
    return tabs


class DEMSolver:
    """Sphere DEM with contact history.

    Single-material (default): pass scalar kn/cn/.../mu/mu_r as before.
    Multi-material: pass materials=[{...}, ...] (dicts with E/nu/beta or
    kn/cn/kt depending on model, plus mu/mu_r/ct), mat=<per-particle index>,
    wall_material=<index>, pair_overrides={(a,b): {key: val}}.
    radius/mass accept scalar or array.
    """

    def __init__(self, n, radius, mass, box_lo, box_hi, model="linear",
                 rolling_model="epsd",
                 kn=0.0, cn=0.0, kt=None, ct=0.0,
                 e_star=0.0, g_star=None, nu=0.3, beta=0.0,
                 mu=0.0, mu_r=0.0,
                 materials=None, mat=None, wall_material=0, pair_overrides=None,
                 mesh_vertices=None, mesh_faces=None, mesh_material=None,
                 meshes=None,
                 periodic=(False, False, False),
                 open_faces=None,
                 bond_kn=0.0, bond_ks=None, bond_sigma_c=1e30,
                 bond_tau_c=1e30, bond_lambda=1.0, kb_slots=8,
                 global_damping=0.0,
                 liquid_bridge=None,
                 gravity=(0.0, -9.81, 0.0), device=None, k_slots=16):
        self.device = wp.get_device(device)
        self.n = n
        self.model = {"linear": MODEL_LINEAR, "hertz": MODEL_HERTZ,
                      "hertz_md": MODEL_HERTZ_MD}[model]
        self.rolling_model = {"epsd": ROLL_EPSD, "cdt": ROLL_CDT,
                              "rocky_a": ROLL_ROCKY_A,
                              "standard": ROLL_ROCKY_A}[rolling_model]  # EDEM/Rocky default
        self.k_slots = int(k_slots)
        self.kb_slots = int(kb_slots)
        self.bond_kn = float(bond_kn)
        self.bond_ks = float(bond_ks) if bond_ks is not None \
            else 0.4 * float(bond_kn)
        self.bond_sigma_c = float(bond_sigma_c)
        self.bond_tau_c = float(bond_tau_c)
        self.bond_lambda = float(bond_lambda)
        self.global_damping = float(global_damping)
        self.has_bonds = False

        r_np = _as_array(radius, n)
        m_np = _as_array(mass, n)
        self.max_radius = float(r_np.max())
        self._set_liquid_bridge(liquid_bridge, float(r_np.min()))
        inertia = 0.4 * m_np * r_np * r_np   # solid sphere

        if materials is None:
            # single material from scalar args (preserves prior behaviour)
            kt_lin = float(kt) if kt is not None else 2.0 / 7.0 * float(kn)
            gs = float(g_star) if g_star else 0.0
            if (self.model in (MODEL_HERTZ, MODEL_HERTZ_MD)
                    and not g_star and e_star):
                # identical materials: E = E* 2(1-nu^2); G = E/(2(1+nu));
                # G* = G/(2(2-nu))
                e_mat = float(e_star) * 2.0 * (1.0 - nu * nu)
                g_mat = e_mat / (2.0 * (1.0 + nu))
                gs = g_mat / (2.0 * (2.0 - nu))
            scal = {"kn": float(kn), "cn": float(cn), "kt": kt_lin,
                    "ct": float(ct), "es": float(e_star), "gs": gs,
                    "be": float(beta), "mus": float(mu), "mur": float(mu_r)}
            tabs = {k: np.array([[v]], dtype=np.float32) for k, v in scal.items()}
            mat_np = np.zeros(n, dtype=np.int32)
            self.wall_mat = 0
        else:
            tabs = _pair_tables(self.model, materials, pair_overrides)
            mat_np = (np.zeros(n, dtype=np.int32) if mat is None
                      else np.asarray(mat, dtype=np.int32))
            self.wall_mat = int(wall_material)

        dev0 = self.device
        self._tab = {k: wp.array(tabs[k], dtype=float, device=dev0)
                     for k in _TAB_KEYS}
        self.mat = wp.array(mat_np, dtype=wp.int32, device=dev0)

        # triangle-mesh boundaries (any count; each with material + rigid motion)
        # meshes: list of dicts {vertices, faces, material, velocity, omega,
        # pivot}; the legacy single-mesh kwargs wrap into one entry.
        spec = list(meshes) if meshes else []
        if mesh_vertices is not None:
            spec.insert(0, {"vertices": mesh_vertices, "faces": mesh_faces,
                            "material": mesh_material})
        self.meshes = []
        self._mesh_faces_np = []
        self._mesh_mats_np = []
        self._mesh_motion = []   # per mesh: [vel(3), omega(3), pivot(3)] float64
        for ms in spec:
            verts = wp.array(np.asarray(ms["vertices"], dtype=np.float32),
                             dtype=wp.vec3, device=dev0)
            faces = np.asarray(ms["faces"], dtype=np.int32).reshape(-1)
            self._mesh_faces_np.append(faces.copy())
            self.meshes.append(wp.Mesh(points=verts,
                                       indices=wp.array(faces, dtype=wp.int32,
                                                        device=dev0)))
            m_mat = ms.get("material")
            self._mesh_mats_np.append(int(m_mat) if m_mat is not None
                                      else self.wall_mat)
            self._mesh_motion.append([
                np.array(ms.get("velocity", (0.0, 0.0, 0.0)), dtype=np.float64),
                np.array(ms.get("omega", (0.0, 0.0, 0.0)), dtype=np.float64),
                np.array(ms.get("pivot", (0.0, 0.0, 0.0)), dtype=np.float64)])
        self.n_mesh = len(self.meshes)
        self.mesh_advance_every = 1   # refit cadence for moving meshes
        self._mesh_pending = 0.0
        self._mesh_base = [None] * self.n_mesh   # base points (lazy snapshot)
        self._mesh_t = [0.0] * self.n_mesh       # motion clock, float64
        self._sync_mesh_arrays()

        self.box_lo = wp.vec3(*box_lo)
        self.box_hi = wp.vec3(*box_hi)
        self.gravity = wp.vec3(*gravity)
        self.periodic = wp.vec3i(int(periodic[0]), int(periodic[1]),
                                 int(periodic[2]))

        dev = self.device
        self.x = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.v = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.w = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.f = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.tq = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.radius = wp.array(r_np, dtype=float, device=dev)
        self.mass = wp.array(m_np, dtype=float, device=dev)
        self.inv_mass = wp.array(1.0 / m_np, dtype=float, device=dev)
        self.inv_inertia = wp.array(1.0 / inertia, dtype=float, device=dev)
        self.flags = wp.zeros(n, dtype=wp.int32, device=dev)

        self.ids = wp.full((n, self.k_slots), EMPTY_SLOT, dtype=wp.int32,
                           device=dev)
        self.xi_t = wp.zeros((n, self.k_slots), dtype=wp.vec3, device=dev)
        self.th_r = wp.zeros((n, self.k_slots), dtype=wp.vec3, device=dev)
        # particle-particle contacts that ran history-free because a slot
        # table overflowed, in the most recent compute_forces (honest health
        # metric; counts both degraded sides). Reset each step.
        self._slot_overflow = wp.zeros(1, dtype=wp.int32, device=dev)

        # Mindlin-Deresiewicz per-slot state, allocated ONLY in hertz_md mode
        # (1x1 dummies otherwise) so the default paths are byte-identical in
        # memory too. md_aux = (T_peak, T_rev, N_old); md_dir = locked
        # loading direction e0. In md mode xi_t stores the tangential FORCE.
        md_shape = (n, self.k_slots) if self.model == MODEL_HERTZ_MD else (1, 1)
        self.md_aux = wp.zeros(md_shape, dtype=wp.vec3, device=dev)
        self.md_dir = wp.zeros(md_shape, dtype=wp.vec3, device=dev)

        self.b_ids = wp.full((n, self.kb_slots), BOND_EMPTY, dtype=wp.int32,
                             device=dev)
        self.b_fn = wp.zeros((n, self.kb_slots), dtype=float, device=dev)
        self.b_fs = wp.zeros((n, self.kb_slots), dtype=wp.vec3, device=dev)
        self.b_mt = wp.zeros((n, self.kb_slots), dtype=float, device=dev)
        self.b_mb = wp.zeros((n, self.kb_slots), dtype=wp.vec3, device=dev)

        dim = min(128, max(8, int(math.ceil(n ** (1.0 / 3.0)))))
        self.grid = wp.HashGrid(dim, dim, dim, device=dev)

        self._e_kin = wp.zeros(n, dtype=float, device=dev)
        self._e_pot = wp.zeros(n, dtype=float, device=dev)
        self._e_grav = wp.zeros(n, dtype=float, device=dev)
        self._e_cap = wp.zeros(n, dtype=float, device=dev)    # capillary PE
        self._e_bond = wp.zeros(n, dtype=float, device=dev)   # bond elastic PE

        # multi-sphere clumps (rigid sphere clusters); empty by default
        self.clump_id = wp.full(n, -1, dtype=wp.int32, device=dev)
        self.n_clumps = 0

        self.time = 0.0      # accumulated physical time
        self.nsteps = 0      # steps taken
        self._plugins = []   # FieldPlugin instances (core/plugins.py)
        self._field_names = []

        # mesh<->external-solver couplers (core/couplers.py). The reaction
        # staging arrays mw_force/mw_point (n, k_slots) are lazily allocated
        # by register_coupler; until then kernels receive a 1x1 dummy guarded
        # by couple_on=0 (zero memory / zero writes when coupling is off).
        self._couplers = []
        self.mw_force = None
        self.mw_point = None
        self._mw_dummy = wp.zeros((1, 1), dtype=wp.vec3, device=dev)
        self._mesh_driven = [False] * self.n_mesh   # True: a coupler moves it

        # outflow faces, order x-lo, x-hi, y-lo, y-hi, z-lo, z-hi.
        # DEFAULT = all open (industry semantics: the domain is computational
        # bounds, leaving it deletes the particle; EDEM-style). Containment
        # must be explicit: walls via open_faces=WALLS_ALL or mesh geometry.
        if open_faces is None:
            open_faces = OPEN_ALL
        self.open_mask = 0
        for fi, op in enumerate(open_faces):
            if op:
                self.open_mask |= (1 << fi)
        self._removed = wp.zeros(1, dtype=wp.int32, device=dev)

    # -- plugins -----------------------------------------------------------
    def attach_plugin(self, plugin):
        """Attach a FieldPlugin. Calls plugin.register_fields(self)."""
        from ..core.plugins import FieldPlugin, add_field
        if not isinstance(plugin, FieldPlugin):
            raise TypeError(f"expected FieldPlugin, got {type(plugin).__name__}")
        plugin._add_field = lambda name, **kw: add_field(self, name, **kw)
        plugin.register_fields(self)
        self._plugins.append(plugin)
        return self

    def add_field(self, name, dtype=float, dim=1, default=0.0):
        """Allocate a per-particle field array (convenience wrapper)."""
        from ..core.plugins import add_field
        return add_field(self, name, dtype=dtype, dim=dim, default=default)

    # -- couplers ------------------------------------------------------------
    def register_coupler(self, coupler):
        """Attach a Coupler (mesh<->external-solver bridge, core/couplers.py).

        First registration allocates the reaction staging arrays
        sim.mw_force / sim.mw_point (n, k_slots); compute_forces then stages
        the per-contact reaction wrench on mesh boundaries each step.
        Meshes in coupler.owned_meshes are marked driven: _advance_meshes
        skips them (the coupler moves their points itself), and they must
        not carry prescribed motion (loud double-write guard).

        Runtime attachment like attach_plugin: not persisted by save();
        re-register after load().
        """
        from ..core.couplers import Coupler
        if not isinstance(coupler, Coupler):
            raise TypeError(f"expected Coupler, got {type(coupler).__name__}")
        for mi in coupler.owned_meshes:
            mi = int(mi)
            if not (0 <= mi < self.n_mesh):
                raise ValueError(f"coupler '{coupler.name}' owns mesh {mi}; "
                                 f"sim has {self.n_mesh} mesh boundaries")
            if self._mesh_driven[mi]:
                raise ValueError(f"mesh {mi} is already driven by another "
                                 f"coupler")
            vel, om, _ = self._mesh_motion[mi]
            if vel.any() or om.any():
                raise ValueError(
                    f"mesh {mi} has prescribed motion and cannot also be "
                    f"coupler-driven (double-write); give the mesh zero "
                    f"velocity/omega and let the coupler move it")
        if self.mw_force is None:
            self.mw_force = wp.zeros((self.n, self.k_slots), dtype=wp.vec3,
                                     device=self.device)
            self.mw_point = wp.zeros((self.n, self.k_slots), dtype=wp.vec3,
                                     device=self.device)
        coupler.register(self)
        self._couplers.append(coupler)
        for mi in coupler.owned_meshes:
            self._mesh_driven[int(mi)] = True
        return self

    # -- state I/O ---------------------------------------------------------
    def set_state(self, x, v, w=None, flags=None):
        dev = self.device
        self.x = wp.array(np.asarray(x, dtype=np.float32), dtype=wp.vec3,
                          device=dev)
        self.v = wp.array(np.asarray(v, dtype=np.float32), dtype=wp.vec3,
                          device=dev)
        if w is not None:
            self.w = wp.array(np.asarray(w, dtype=np.float32), dtype=wp.vec3,
                              device=dev)
        if flags is not None:
            self.flags = wp.array(np.asarray(flags, dtype=np.int32),
                                  dtype=wp.int32, device=dev)

    def get_state(self):
        return self.x.numpy(), self.v.numpy()

    def get_rotation(self):
        return self.w.numpy()

    def removed_count(self):
        """Particles deleted through open (outflow) faces so far."""
        return int(self._removed.numpy()[0])

    # -- bonds ---------------------------------------------------------------
    def bond_particles(self, gap_factor=0.05, pairs=None):
        """Create parallel bonds between spheres whose surface gap is within
        gap_factor*(ri+rj), or between explicit (i, j) pairs. Fills both
        sides' bond slot tables; returns the number of bonds created.

        Periodic domains use a minimum-image O(n^2) scan (fine for the
        bonded-assembly sizes of this sprint; cell-list wrap is backlog).

        Parked (INACTIVE) particles are never auto-bonded: injector pools
        park multiple sources outside the domain where positions may
        coincide. Explicit `pairs` are honored as given."""
        x = self.x.numpy().astype(np.float64)
        r = self.radius.numpy().astype(np.float64)
        ids = self.b_ids.numpy()
        act = (self.flags.numpy() & INACTIVE) == 0
        per = [bool(self.periodic[0]), bool(self.periodic[1]),
               bool(self.periodic[2])]
        if pairs is None:
            pairs = []
            if any(per):
                lo = np.array([self.box_lo[0], self.box_lo[1], self.box_lo[2]])
                hi = np.array([self.box_hi[0], self.box_hi[1], self.box_hi[2]])
                span = hi - lo
                n_p = len(x)
                for i in range(n_p):
                    if not act[i]:
                        continue
                    d = x[i + 1:] - x[i]
                    for ax in range(3):
                        if per[ax]:
                            d[:, ax] -= span[ax] * np.round(d[:, ax] / span[ax])
                    dist = np.linalg.norm(d, axis=1)
                    cut = (r[i] + r[i + 1:]) * (1.0 + gap_factor)
                    for j in np.where(dist < cut)[0]:
                        if act[i + 1 + int(j)]:
                            pairs.append((i, i + 1 + int(j)))
            else:
                cell = 2.0 * (1.0 + gap_factor) * float(r.max())
                idx = np.floor(x / cell).astype(np.int64)
                buckets = {}
                for i, c in enumerate(map(tuple, idx)):
                    if act[i]:
                        buckets.setdefault(c, []).append(i)
                for c, members in buckets.items():
                    neigh = []
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                neigh += buckets.get(
                                    (c[0]+dx, c[1]+dy, c[2]+dz), [])
                    for i in members:
                        for j in neigh:
                            if j > i:
                                d = float(np.linalg.norm(x[i] - x[j]))
                                if d < (r[i] + r[j]) * (1.0 + gap_factor):
                                    pairs.append((i, j))
        created = 0
        for i, j in pairs:
            si = np.where(ids[i] == BOND_EMPTY)[0]
            sj = np.where(ids[j] == BOND_EMPTY)[0]
            if len(si) and len(sj):
                ids[i, si[0]] = j
                ids[j, sj[0]] = i
                created += 1
        self.b_ids = wp.array(ids, dtype=wp.int32, device=self.device)
        if created:
            self.has_bonds = True
        return created

    def bond_count(self):
        """Number of intact bonds (each bond counted once)."""
        return int((self.b_ids.numpy() >= 0).sum()) // 2

    # -- multi-sphere clumps -------------------------------------------------
    def bind_clumps(self, clump_ids):
        """Rigidify groups of existing particles into clumps.

        clump_ids: per-particle int array; -1 = free sphere, otherwise a
        clump index 0..C-1 (each index used by >= 2 particles). The clump's
        mass, COM, and inertia tensor (member spheres' own inertia included)
        are derived from the CURRENT particle state; body frame = world frame
        at bind time. Member contact history with same-clump partners should
        be empty (bind before stepping, or after a settle with no intra
        overlap); intra-clump contacts are excluded from then on.
        """
        cid = np.asarray(clump_ids, dtype=np.int32)
        if len(cid) != self.n:
            raise ValueError("clump_ids must have length n")
        n_c = int(cid.max()) + 1 if (cid >= 0).any() else 0
        if n_c == 0:
            return 0
        x = self.x.numpy().astype(np.float64)
        v = self.v.numpy().astype(np.float64)
        m = self.mass.numpy().astype(np.float64)
        r = self.radius.numpy().astype(np.float64)

        members, starts = [], [0]
        c_x = np.zeros((n_c, 3))
        c_v = np.zeros((n_c, 3))
        c_m = np.zeros(n_c)
        inv_ib = np.zeros((n_c, 3, 3))
        offsets = []
        for c in range(n_c):
            idx = np.where(cid == c)[0]
            if len(idx) < 1:
                raise ValueError(f"clump {c} has no members")
            mc = m[idx].sum()
            com = (m[idx, None] * x[idx]).sum(0) / mc
            vel = (m[idx, None] * v[idx]).sum(0) / mc
            inertia = np.zeros((3, 3))
            for i in idx:
                rel = x[i] - com
                inertia += m[i] * (np.dot(rel, rel) * np.eye(3)
                                   - np.outer(rel, rel))
                inertia += 0.4 * m[i] * r[i] ** 2 * np.eye(3)
            members.extend(int(i) for i in idx)
            starts.append(len(members))
            offsets.extend((x[i] - com) for i in idx)
            c_x[c], c_v[c], c_m[c] = com, vel, mc
            inv_ib[c] = np.linalg.inv(inertia)

        dev = self.device
        self.clump_id = wp.array(cid, dtype=wp.int32, device=dev)
        self.c_members = wp.array(np.array(members, dtype=np.int32),
                                  dtype=wp.int32, device=dev)
        self.c_start = wp.array(np.array(starts, dtype=np.int32),
                                dtype=wp.int32, device=dev)
        self.c_offsets = wp.array(np.array(offsets, dtype=np.float32),
                                  dtype=wp.vec3, device=dev)
        self.c_x = wp.array(c_x.astype(np.float32), dtype=wp.vec3, device=dev)
        self.c_q = wp.array(np.tile([0.0, 0.0, 0.0, 1.0], (n_c, 1))
                            .astype(np.float32), dtype=wp.quat, device=dev)
        self.c_v = wp.array(c_v.astype(np.float32), dtype=wp.vec3, device=dev)
        self.c_w = wp.zeros(n_c, dtype=wp.vec3, device=dev)
        self.c_f = wp.zeros(n_c, dtype=wp.vec3, device=dev)
        self.c_t = wp.zeros(n_c, dtype=wp.vec3, device=dev)
        self.c_inv_mass = wp.array((1.0 / c_m).astype(np.float32),
                                   dtype=float, device=dev)
        self.c_inv_inertia_b = wp.array(inv_ib.astype(np.float32),
                                        dtype=wp.mat33, device=dev)
        self.n_clumps = n_c
        # initial member angular state: at rest in the clump frame
        wp.launch(clump_scatter, dim=n_c,
                  inputs=[self.c_members, self.c_start, self.c_offsets,
                          self.c_x, self.c_q, self.c_v, self.c_w,
                          self.x, self.v, self.w],
                  device=dev)
        return n_c

    def set_clump_velocity(self, c, velocity=None, omega=None):
        """Set rigid velocity of clump c (host convenience)."""
        if velocity is not None:
            a = self.c_v.numpy(); a[c] = velocity
            self.c_v = wp.array(a, dtype=wp.vec3, device=self.device)
        if omega is not None:
            a = self.c_w.numpy(); a[c] = omega
            self.c_w = wp.array(a, dtype=wp.vec3, device=self.device)
        wp.launch(clump_scatter, dim=self.n_clumps,
                  inputs=[self.c_members, self.c_start, self.c_offsets,
                          self.c_x, self.c_q, self.c_v, self.c_w,
                          self.x, self.v, self.w],
                  device=self.device)

    # -- mesh boundary motion ----------------------------------------------
    def _sync_mesh_arrays(self):
        """(Re)build the device-side mesh tables from host state."""
        dev = self.device
        n_m = max(1, self.n_mesh)   # warp arrays can't be empty
        ids = np.zeros(n_m, dtype=np.uint64)
        mats = np.zeros(n_m, dtype=np.int32)
        vels = np.zeros((n_m, 3), dtype=np.float32)
        oms = np.zeros((n_m, 3), dtype=np.float32)
        pivs = np.zeros((n_m, 3), dtype=np.float32)
        for i, msh in enumerate(self.meshes):
            ids[i] = msh.id
            mats[i] = self._mesh_mats_np[i]
            vels[i], oms[i], pivs[i] = self._mesh_motion[i]
        # coupler-driven meshes: the coupler maintains their velocity-table
        # rows on device (e.g. body pose -> surface motion); carry the live
        # values through the rebuild instead of resetting to the zero host
        # entries. (hasattr: __init__ syncs before _mesh_driven exists.)
        if hasattr(self, "_mesh_driven") and any(self._mesh_driven) \
                and getattr(self, "_mesh_vels", None) is not None:
            old_v = self._mesh_vels.numpy()
            old_o = self._mesh_omegas.numpy()
            old_p = self._mesh_pivots.numpy()
            for i in range(self.n_mesh):
                if self._mesh_driven[i]:
                    vels[i], oms[i], pivs[i] = old_v[i], old_o[i], old_p[i]
        self._mesh_ids = wp.array(ids, dtype=wp.uint64, device=dev)
        self._mesh_mats = wp.array(mats, dtype=wp.int32, device=dev)
        self._mesh_vels = wp.array(vels, dtype=wp.vec3, device=dev)
        self._mesh_omegas = wp.array(oms, dtype=wp.vec3, device=dev)
        self._mesh_pivots = wp.array(pivs, dtype=wp.vec3, device=dev)
        # F3: per-vertex surface-velocity buffer (concat over meshes) + per-mesh
        # offsets + deformable flags. Defaults (zeros / flags 0) make
        # compute_forces take the rigid branch — byte-identical to pre-F3. A
        # coupler owning a deformable mesh writes mesh_vert_vel[off:off+nv] each
        # step and sets its flag via mark_mesh_deformable(); carry both live
        # through table rebuilds (same as the driven velocity rows above).
        offs = np.zeros(n_m, dtype=np.int32)
        acc = 0
        for i, msh in enumerate(self.meshes):
            offs[i] = acc
            acc += len(msh.points)
        total = max(1, acc)
        carry_vel = (getattr(self, "_mesh_vert_vel", None) is not None
                     and self._mesh_vert_vel.shape[0] == total)
        carry_flag = (getattr(self, "_mesh_deformable", None) is not None
                      and self._mesh_deformable.shape[0] == n_m)
        old_vv = self._mesh_vert_vel.numpy() if carry_vel else None
        old_df = self._mesh_deformable.numpy() if carry_flag else None
        self._mesh_vert_off = wp.array(offs, dtype=wp.int32, device=dev)
        self._mesh_vert_vel = (wp.array(old_vv, dtype=wp.vec3, device=dev)
                               if carry_vel
                               else wp.zeros(total, dtype=wp.vec3, device=dev))
        self._mesh_deformable = (wp.array(old_df, dtype=wp.int32, device=dev)
                                 if carry_flag
                                 else wp.zeros(n_m, dtype=wp.int32, device=dev))

    # legacy single-mesh accessors (first mesh)
    @property
    def mesh(self):
        return self.meshes[0] if self.meshes else None

    @property
    def mesh_id(self):
        return wp.uint64(self.meshes[0].id if self.meshes else 0)

    @property
    def mesh_mat(self):
        return self._mesh_mats_np[0] if self.meshes else self.wall_mat

    @property
    def mesh_vel(self):
        return wp.vec3(*(self._mesh_motion[0][0] if self.meshes
                         else (0.0, 0.0, 0.0)))

    @property
    def mesh_omega(self):
        return wp.vec3(*(self._mesh_motion[0][1] if self.meshes
                         else (0.0, 0.0, 0.0)))

    @property
    def mesh_pivot(self):
        return wp.vec3(*(self._mesh_motion[0][2] if self.meshes
                         else (0.0, 0.0, 0.0)))

    def set_mesh_motion(self, velocity=(0.0, 0.0, 0.0),
                        omega=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0),
                        index=0):
        """Prescribe rigid-body motion of mesh boundary `index` (translation
        velocity + rotation omega about pivot). Applied during step().
        Restarts that mesh's motion clock from its CURRENT vertex positions."""
        if self._mesh_driven[index]:
            # other half of the register_coupler double-write guard: also
            # blocks _sync_mesh_arrays from clobbering the device velocity
            # tables a coupler maintains for its meshes.
            raise ValueError(f"mesh {index} is coupler-driven; it cannot "
                             f"take prescribed motion")
        self._mesh_motion[index] = [
            np.array(velocity, dtype=np.float64),
            np.array(omega, dtype=np.float64),
            np.array(pivot, dtype=np.float64)]
        self._mesh_base[index] = None   # re-snapshot base on next advance
        self._mesh_t[index] = 0.0
        self._sync_mesh_arrays()

    # -- F3: deformable-mesh per-vertex surface velocity --------------------
    def mark_mesh_deformable(self, index, on=True):
        """Mark mesh `index` deformable: compute_forces then reads its contact
        surface velocity per-vertex from the velocity buffer (interpolated at
        the contact point) instead of the rigid v+omega*r table. Off by default
        (rigid). The owning coupler writes the buffer each step; see
        vertex_velocity_buffer()."""
        df = self._mesh_deformable.numpy()
        df[index] = 1 if on else 0
        self._mesh_deformable = wp.array(df, dtype=wp.int32, device=self.device)

    def vertex_velocity_buffer(self):
        """F3 coupler hook: (concat per-vertex velocity array, per-mesh offset
        array). A coupler owning mesh `index` writes the slice
        [off : off+len(meshes[index].points)] of the velocity array with each
        bound-mesh vertex's absolute-frame surface velocity (device-only, G-1),
        and calls mark_mesh_deformable(index). Re-fetch the array each step (a
        table rebuild may replace the object while preserving contents)."""
        return self._mesh_vert_vel, self._mesh_vert_off

    def _advance_meshes(self, dt):
        """Move mesh points by their rigid motions and refit BVHs.

        Device-side closed form from BASE vertices with a float64 host clock:
        zero per-step host transfer and zero incremental drift. Honors
        mesh_advance_every (accumulates dt between refits)."""
        self._mesh_pending += dt
        self.nsteps_mesh = getattr(self, "nsteps_mesh", 0) + 1
        if self.nsteps_mesh % self.mesh_advance_every != 0:
            return
        h = self._mesh_pending
        self._mesh_pending = 0.0
        moved_pivot = False
        for i, msh in enumerate(self.meshes):
            if self._mesh_driven[i]:
                continue        # a coupler moves this mesh (driven-mask)
            vel, om, piv0 = self._mesh_motion[i]
            if not (vel.any() or om.any()):
                continue
            if self._mesh_base[i] is None:
                # snapshot base vertices + start the motion clock
                self._mesh_base[i] = wp.clone(msh.points)
                self._mesh_t[i] = 0.0
            self._mesh_t[i] += h
            t_tot = self._mesh_t[i]
            om_n = np.linalg.norm(om)
            axis = (om / om_n) if om_n > 0 else np.array([0.0, 0.0, 1.0])
            wp.launch(advance_mesh_points, dim=len(msh.points),
                      inputs=[self._mesh_base[i], msh.points,
                              wp.vec3(*axis), wp.vec3(*piv0),
                              float(om_n * t_tot), wp.vec3(*(vel * t_tot))],
                      device=self.device)
            msh.refit()
            if vel.any():
                moved_pivot = True
        if moved_pivot:
            # the instantaneous pivot for surface-velocity evaluation moves
            # with translation; motion list keeps pivot0 (closed form needs it)
            pivs = self._mesh_pivots.numpy()
            for i in range(self.n_mesh):
                if self._mesh_driven[i]:
                    continue
                vel = self._mesh_motion[i][0]
                if vel.any() and self._mesh_base[i] is not None:
                    pivs[i] = (self._mesh_motion[i][2]
                               + vel * self._mesh_t[i]).astype(np.float32)
            self._mesh_pivots = wp.array(pivs, dtype=wp.vec3,
                                         device=self.device)

    # -- stepping ----------------------------------------------------------
    def _set_liquid_bridge(self, spec, r_min):
        """Configure the pendular liquid-bridge model (simplified Willett).

        `spec`: None/{} disables; else a dict with `surface_tension` (N/m),
        `volume` (m^3 per bridge) and `contact_angle` (rad) — a single global
        liquid wetting every particle-particle pair (v1). Both surface tension
        and volume must be > 0 or the model stays off.

        `lb_scmax` is the widest rupture distance, used to grow the neighbour
        search radius. The leading rupture term V^(1/3) is radius-independent
        and the residual grows as 1/R, so evaluating at the smallest particle
        radius bounds the rupture distance over all pairs from above.
        """
        s = spec or {}
        self.lb_gamma = float(s.get("surface_tension", 0.0))
        self.lb_vol = float(s.get("volume", 0.0))
        self.lb_theta = float(s.get("contact_angle", 0.0))
        if self.lb_gamma > 0.0 and self.lb_vol > 0.0:
            vstar = self.lb_vol / (r_min ** 3)        # Willett R = r_min here
            self.lb_scmax = ((1.0 + 0.5 * self.lb_theta)
                             * (vstar ** (1.0 / 3.0)
                                + vstar ** (2.0 / 3.0) / 10.0) * r_min)
        else:
            self.lb_gamma = 0.0          # off unless both gamma and volume > 0
            self.lb_scmax = 0.0
        self._grid_radius = 2.0 * self.max_radius + self.lb_scmax

    def slot_overflow_count(self):
        """particle-particle contact-sides that ran history-free due to slot
        overflow in the last step (0 = every contact kept its history)."""
        return int(self._slot_overflow.numpy()[0])

    def step(self, dt):
        self.grid.build(points=self.x, radius=self._grid_radius)
        self._slot_overflow.zero_()
        couple_on = 1 if self._couplers else 0
        mwf = self.mw_force if couple_on else self._mw_dummy
        mwp = self.mw_point if couple_on else self._mw_dummy
        wp.launch(prune_slots, dim=self.n,
                  inputs=[self.x, self.radius, self.ids, self.xi_t, self.th_r,
                          self.md_aux, self.md_dir,
                          int(self.model == MODEL_HERTZ_MD),
                          self.k_slots, self.n_mesh, self._mesh_ids,
                          self.box_lo, self.box_hi,
                          couple_on, mwf],
                  device=self.device)
        t = self._tab
        wp.launch(compute_forces, dim=self.n,
                  inputs=[self.grid.id, self.x, self.v, self.w, self.radius,
                          self.mass, self.mat, self.flags, self.clump_id,
                          self.f, self.tq,
                          self.ids, self.xi_t, self.th_r,
                          self.md_aux, self.md_dir, self.k_slots,
                          self.max_radius, self.model, self.rolling_model,
                          t["kn"], t["cn"], t["kt"], t["ct"],
                          t["es"], t["gs"], t["be"], t["mus"], t["mur"],
                          self.wall_mat,
                          self.n_mesh, self._mesh_ids, self._mesh_mats,
                          self._mesh_vels, self._mesh_omegas,
                          self._mesh_pivots,
                          self._mesh_vert_vel, self._mesh_vert_off,
                          self._mesh_deformable,
                          self.periodic, self.open_mask,
                          float(dt), self.box_lo, self.box_hi,
                          self.lb_gamma, self.lb_vol, self.lb_theta,
                          self.lb_scmax, self._slot_overflow,
                          couple_on, mwf, mwp],
                  device=self.device)
        if self.has_bonds:
            wp.launch(bond_forces, dim=self.n,
                      inputs=[self.x, self.v, self.w, self.radius,
                              self.flags, self.f, self.tq,
                              self.b_ids, self.b_fn, self.b_fs,
                              self.b_mt, self.b_mb, self.kb_slots,
                              self.bond_kn, self.bond_ks,
                              self.bond_sigma_c, self.bond_tau_c,
                              self.bond_lambda, self.periodic,
                              self.box_lo, self.box_hi, float(dt)],
                      device=self.device)
        for p in self._plugins:
            p.post_force(self, dt)
        wp.launch(integrate, dim=self.n,
                  inputs=[self.x, self.v, self.w, self.f, self.tq,
                          self.inv_mass, self.inv_inertia, self.flags,
                          self.clump_id,
                          self.gravity, self.periodic,
                          self.open_mask, self.max_radius, self._removed,
                          self.box_lo, self.box_hi,
                          self.global_damping, float(dt)],
                  device=self.device)
        if self.n_clumps:
            wp.launch(clump_reduce, dim=self.n_clumps,
                      inputs=[self.x, self.f, self.tq, self.c_members,
                              self.c_start, self.c_x, self.c_f, self.c_t],
                      device=self.device)
            wp.launch(clump_integrate, dim=self.n_clumps,
                      inputs=[self.c_x, self.c_q, self.c_v, self.c_w,
                              self.c_f, self.c_t, self.c_inv_mass,
                              self.c_inv_inertia_b, self.gravity,
                              self.global_damping, float(dt)],
                      device=self.device)
            wp.launch(clump_scatter, dim=self.n_clumps,
                      inputs=[self.c_members, self.c_start, self.c_offsets,
                              self.c_x, self.c_q, self.c_v, self.c_w,
                              self.x, self.v, self.w],
                      device=self.device)
        for p in self._plugins:
            p.post_integrate(self, dt)
        # couplers: gather staged reaction wrenches -> advance the external
        # solver -> move owned meshes. Before _advance_meshes so prescribed
        # and coupler-driven meshes update in the same step cycle.
        for c in self._couplers:
            c.update(self, dt)
        if self.n_mesh:
            self._advance_meshes(dt)
        self.time += float(dt)
        self.nsteps += 1

    def synchronize(self):
        wp.synchronize_device(self.device)

    # -- diagnostics --------------------------------------------------------
    def energy(self):
        """Energy audit. Sums in float64 on host. Returns dict:

          ke            translational + rotational kinetic.
          pe_contact    contact springs (normal + tangential + rolling).
                        EXACT for linear/hertz no-slip springs; for hertz_md
                        the tangential term 0.5|T|^2/kt is a partial-slip
                        APPROXIMATION (exact only in the no-slip limit).
          pe_capillary  liquid-bridge potential, U = -int_S^{Sc} F dS. The
                        Willett force is conservative + single-valued, so this
                        is EXACT; 0 at rupture, negative (bound). pp only (v1).
          pe_bond       parallel-bond elastic energy 0.5 F^2/k (axial+shear+
                        twist+bend). Linear-elastic pre-failure -> EXACT.
          pe_gravity    -m g.x (arbitrary reference).
          total         ke + pe_contact + pe_capillary + pe_bond + pe_gravity.

        Honest labelling (no silent truncation): every term is exact except
        the hertz_md tangential contribution to pe_contact, flagged above.
        """
        self.grid.build(points=self.x, radius=self._grid_radius)
        t = self._tab
        wp.launch(compute_energy, dim=self.n,
                  inputs=[self.grid.id, self.x, self.v, self.w, self.radius,
                          self.mass, self.mat, self.flags, self.clump_id,
                          self.inv_inertia,
                          self.ids, self.xi_t, self.th_r, self.k_slots,
                          self.max_radius, self.model,
                          t["kn"], t["kt"], t["es"], t["gs"],
                          t["mus"], t["mur"], self.wall_mat,
                          self.n_mesh, self._mesh_ids, self._mesh_mats,
                          self.periodic, self.open_mask,
                          self.gravity, self.box_lo, self.box_hi,
                          self.lb_gamma, self.lb_vol, self.lb_theta,
                          self.lb_scmax,
                          self._e_kin, self._e_pot, self._e_grav,
                          self._e_cap],
                  device=self.device)
        pe_b = 0.0
        if self.has_bonds:
            wp.launch(compute_bond_energy, dim=self.n,
                      inputs=[self.radius, self.flags, self.b_ids,
                              self.b_fn, self.b_fs, self.b_mt, self.b_mb,
                              self.kb_slots, self.bond_kn, self.bond_ks,
                              self.bond_lambda, self._e_bond],
                      device=self.device)
            pe_b = float(self._e_bond.numpy().astype(np.float64).sum())
        ke = float(self._e_kin.numpy().astype(np.float64).sum())
        pe_c = float(self._e_pot.numpy().astype(np.float64).sum())
        pe_cap = float(self._e_cap.numpy().astype(np.float64).sum())
        pe_g = float(self._e_grav.numpy().astype(np.float64).sum())
        return {"ke": ke, "pe_contact": pe_c, "pe_capillary": pe_cap,
                "pe_bond": pe_b, "pe_gravity": pe_g,
                "total": ke + pe_c + pe_cap + pe_b + pe_g}

    def momentum(self):
        """Linear momentum, angular momentum about the COM (float64, host)."""
        x = self.x.numpy().astype(np.float64)
        v = self.v.numpy().astype(np.float64)
        w = self.w.numpy().astype(np.float64)
        m = self.mass.numpy().astype(np.float64)
        inertia = 1.0 / self.inv_inertia.numpy().astype(np.float64)
        p = (m[:, None] * v).sum(axis=0)
        com = (m[:, None] * x).sum(axis=0) / m.sum()
        v_com = p / m.sum()
        l_orb = np.cross(x - com, m[:, None] * (v - v_com)).sum(axis=0)
        l_spin = (inertia[:, None] * w).sum(axis=0)
        return p, l_orb + l_spin

    # -- Solver ABI (R5b-1: Solver + SteppableSolver; dispatch on capabilities) --
    @classmethod
    def from_spec(cls, spec, *, device=None):
        """Thin factory: build a bare DEMSolver from a spec dict (= __init__ kwargs).

        Scene->params orchestration (sources/injectors/output/dt) stays in
        ``simtalks.forward.build`` (R5b-2); this only constructs the solver.
        The explicit ``device`` arg is the orchestrator's placement decision and
        **overrides** any ``device`` in the spec (authoritative dispatch).
        """
        spec = dict(spec)
        if device is not None:
            spec["device"] = device
        return cls(**spec)

    @classmethod
    def spec_schema(cls):
        """Machine-readable spec surface, introspected from ``__init__`` so it never
        drifts: ``required`` = params with no default; ``optional`` = name->default
        for the rest (the *full* kwarg surface — kn/cn/e_star/materials/bonds/...).
        ``hints`` annotates the enum-like params a bare default can't convey."""
        import inspect
        required, optional = [], {}
        for name, p in inspect.signature(cls.__init__).parameters.items():
            if name == "self":
                continue
            if p.default is inspect.Parameter.empty:
                required.append(name)
            else:
                d = p.default
                optional[name] = d if isinstance(
                    d, (int, float, str, bool, type(None))) else repr(d)
        hints = {"model": "linear|hertz|hertz_md", "rolling_model": "epsd|cdt|rocky_a"}
        return {"required": required, "optional": optional, "hints": hints}

    def preferred_dt(self):
        """No fixed preference: the orchestrator (forward._auto_dt) sets dt from
        material/radius (Rayleigh). None = 'defer to orchestrator'."""
        return None

    def advance(self, dt):
        """SteppableSolver: advance one step. Thin alias of ``step(dt)`` (for DEM the
        two are exactly equivalent — there is no internal fixed dt)."""
        self.step(dt)

    def capabilities(self):
        """Machine-readable, versioned self-description (see simtalks.core.solver).

        Honest by construction — only claims what the ABI can deliver *now*:
        ``state_access='restart'`` with ``restart_fidelity='lossy'`` — save/load
        round-trips dynamic + contact state, but does NOT yet persist rolling_model
        or the moving-mesh integrator clock, so a ``cdt`` or translate+rotate-mesh
        restart diverges (R5b-4 closes those gaps, then promote to 'exact'). Live
        get_state/set_state is only partial. ``differentiable='none'`` until R5b-5
        makes the native DEM adjoint reachable through a GradientProvider.
        """
        from ..core.solver import Capabilities, FieldSpec, ObservableSpec
        is_cpu = "cpu" in str(self.device).lower()
        return Capabilities(
            domain="particle", method="dem",
            steppable=True, supports_reiteration=False, can_rollback=False,
            state_access="restart",                # checkpoint via save/load; live
                                                   # get/set_state is partial (x,v,w,flags)
            restart_fidelity="lossy",              # NOT exact yet: rolling_model + moving-mesh
                                                   # integrator clock unsaved (Codex; R5b-4 fix)
            differentiable="none",                 # native adjoint exists (particle/diff.py)
                                                   # but is ABI-reachable only after R5b-5
            device=str(self.device), precision="fp32",
            deterministic=is_cpu,                  # GPU atomic_add ordering is non-deterministic
            coupling_fields=[
                # DEM writes the per-mesh reaction WRENCH (resultant force+torque on
                # the boundary, world frame) and reads back the partner-driven mesh
                # kinematics (moved/deformed node positions + their velocities).
                FieldSpec(name="mesh_reaction_force", location="face",
                          quantity="force", unit="N", shape=(3,), direction="write",
                          extensivity="extensive", transfer_policy="conservative",
                          measure="area"),        # integrated surface reaction, NOT traction
                FieldSpec(name="mesh_reaction_torque", location="face",
                          quantity="torque", unit="N*m", shape=(3,), direction="write",
                          extensivity="extensive", transfer_policy="conservative"),
                FieldSpec(name="mesh_node_position", location="node",
                          quantity="position", unit="m", shape=(3,), direction="read",
                          extensivity="intensive", transfer_policy="sample"),
                FieldSpec(name="mesh_node_velocity", location="node",
                          quantity="velocity", unit="m/s", shape=(3,), direction="read",
                          extensivity="intensive", transfer_policy="sample"),
            ],
            observables=[
                # energy/momentum split into honest scalars/vectors — a single
                # composite dict can't carry one unit+shape (linear vs angular momentum
                # even differ in unit). Each forces a device->host reduction.
                ObservableSpec(name="kinetic_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="potential_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="total_energy", unit="J", host_readback=True,
                               needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="linear_momentum", unit="kg*m/s", shape=(3,),
                               host_readback=True, needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="angular_momentum", unit="kg*m^2/s", shape=(3,),
                               host_readback=True, needs_sync=True, diagnostic_only=True),
                ObservableSpec(name="time", unit="s"),
                ObservableSpec(name="nsteps", unit="1"),
                ObservableSpec(name="slot_overflow", unit="1",
                               host_readback=True, needs_sync=True),
                ObservableSpec(name="removed", unit="1",
                               host_readback=True, needs_sync=True),
            ],
            supported_loads=["gravity", "mesh_motion", "global_damping"],
            failure_modes=["contact_slot_overflow"],
        )

    def observe(self, name):
        """Read a named observable (names declared in ``capabilities().observables``)."""
        if name == "kinetic_energy":   return self.energy()["ke"]
        if name == "potential_energy":
            e = self.energy(); return e["total"] - e["ke"]
        if name == "total_energy":     return self.energy()["total"]
        if name == "linear_momentum":  return self.momentum()[0]
        if name == "angular_momentum": return self.momentum()[1]
        if name == "time":             return self.time
        if name == "nsteps":           return self.nsteps
        if name == "slot_overflow":    return self.slot_overflow_count()
        if name == "removed":          return self.removed_count()
        raise KeyError(f"unknown observable '{name}'; see capabilities().observables")

    # -- checkpoint / restart ----------------------------------------------
    def save(self, path):
        """Write a full restart checkpoint (npz).

        Stores everything needed to resume bit-identically: dynamic state,
        contact history (ids + tangential/rolling springs), material tables,
        per-particle radius/mass/material/flags, domain, and the time/step
        counters. The production result format is HDF5 (D7); this restart
        blob is intentionally dependency-light.
        """
        mesh_blobs = {"clump_id": self.clump_id.numpy(),
                      "n_clumps": np.int32(self.n_clumps)}
        if self.n_clumps:
            mesh_blobs.update(
                c_members=self.c_members.numpy(),
                c_start=self.c_start.numpy(),
                c_offsets=self.c_offsets.numpy(),
                c_x=self.c_x.numpy(), c_q=self.c_q.numpy(),
                c_v=self.c_v.numpy(), c_w=self.c_w.numpy(),
                c_inv_mass=self.c_inv_mass.numpy(),
                c_inv_inertia_b=self.c_inv_inertia_b.numpy())
        for i, msh in enumerate(self.meshes):
            mesh_blobs[f"meshp_{i}"] = msh.points.numpy()
            mesh_blobs[f"meshf_{i}"] = self._mesh_faces_np[i]
            mesh_blobs[f"meshm_{i}"] = np.concatenate(
                [self._mesh_motion[i][0], self._mesh_motion[i][1],
                 self._mesh_motion[i][2],
                 [float(self._mesh_mats_np[i])]])
        md_blobs = {}
        if self.model == MODEL_HERTZ_MD:
            # MD turning-point memory is part of the contact history: persist
            # it or a restart silently loses the partial-slip loading state
            md_blobs = {"md_aux": self.md_aux.numpy(),
                        "md_dir": self.md_dir.numpy()}
        np.savez(
            path,
            _fmt=np.int32(6), n=np.int32(self.n), model=np.int32(self.model),
            **md_blobs,
            lb_params=np.array([self.lb_gamma, self.lb_vol, self.lb_theta],
                               dtype=np.float64),
            mesh_count=np.int32(self.n_mesh), **mesh_blobs,
            k_slots=np.int32(self.k_slots), wall_mat=np.int32(self.wall_mat),
            time=np.float64(self.time), nsteps=np.int64(self.nsteps),
            box_lo=np.array([self.box_lo[0], self.box_lo[1], self.box_lo[2]]),
            box_hi=np.array([self.box_hi[0], self.box_hi[1], self.box_hi[2]]),
            gravity=np.array([self.gravity[0], self.gravity[1], self.gravity[2]]),
            x=self.x.numpy(), v=self.v.numpy(), w=self.w.numpy(),
            radius=self.radius.numpy(), mass=self.mass.numpy(),
            mat=self.mat.numpy(), flags=self.flags.numpy(),
            ids=self.ids.numpy(), xi_t=self.xi_t.numpy(), th_r=self.th_r.numpy(),
            kb_slots=np.int32(self.kb_slots),
            bond_params=np.array([self.bond_kn, self.bond_ks,
                                  self.bond_sigma_c, self.bond_tau_c,
                                  self.bond_lambda, self.global_damping],
                                 dtype=np.float64),
            b_ids=self.b_ids.numpy(), b_fn=self.b_fn.numpy(),
            b_fs=self.b_fs.numpy(), b_mt=self.b_mt.numpy(),
            b_mb=self.b_mb.numpy(),
            periodic=np.array([self.periodic[0], self.periodic[1],
                               self.periodic[2]], dtype=np.int32),
            open_mask=np.int32(self.open_mask),
            removed=np.int32(self.removed_count()),
            **{f"tab_{k}": self._tab[k].numpy() for k in _TAB_KEYS},
        )

    @classmethod
    def load(cls, path, device=None):
        """Reconstruct a DEMSolver from a checkpoint written by save()."""
        d = np.load(path if str(path).endswith(".npz") else str(path) + ".npz")
        model_name = {MODEL_LINEAR: "linear", MODEL_HERTZ: "hertz",
                      MODEL_HERTZ_MD: "hertz_md"}[int(d["model"])]
        fmt = int(d["_fmt"])
        kb = int(d["kb_slots"]) if fmt >= 2 else 8
        per = (tuple(bool(p) for p in d["periodic"]) if fmt >= 3
               else (False, False, False))
        mesh_specs = []
        if fmt >= 4:
            for i in range(int(d["mesh_count"])):
                mm = d[f"meshm_{i}"]
                mesh_specs.append({
                    "vertices": d[f"meshp_{i}"],
                    "faces": d[f"meshf_{i}"].reshape(-1, 3),
                    "velocity": tuple(mm[0:3]), "omega": tuple(mm[3:6]),
                    "pivot": tuple(mm[6:9]), "material": int(mm[9])})
        elif fmt >= 3 and int(d["mesh_present"]):
            mm = d["mesh_motion"]
            mesh_specs.append({
                "vertices": d["mesh_points"],
                "faces": d["mesh_indices"].reshape(-1, 3),
                "velocity": tuple(mm[0:3]), "omega": tuple(mm[3:6]),
                "pivot": tuple(mm[6:9]), "material": int(d["mesh_mat"])})
        if "open_mask" in d:
            om = int(d["open_mask"])
            open_faces = tuple(bool((om >> i) & 1) for i in range(6))
        else:
            open_faces = (False,) * 6   # pre-outflow checkpoints had walls
        sim = cls(n=int(d["n"]), radius=d["radius"], mass=d["mass"],
                  box_lo=tuple(d["box_lo"]), box_hi=tuple(d["box_hi"]),
                  model=model_name, gravity=tuple(d["gravity"]),
                  periodic=per, meshes=mesh_specs, open_faces=open_faces,
                  device=device, k_slots=int(d["k_slots"]), kb_slots=kb)
        if fmt >= 5 and "lb_params" in d:
            g, vv, th = (float(p) for p in d["lb_params"])
            sim._set_liquid_bridge(
                {"surface_tension": g, "volume": vv, "contact_angle": th},
                float(np.asarray(d["radius"]).min()))
        if "removed" in d:
            sim._removed = wp.array(np.array([int(d["removed"])],
                                             dtype=np.int32),
                                    dtype=wp.int32, device=sim.device)
        dev = sim.device
        sim.wall_mat = int(d["wall_mat"])
        sim.time = float(d["time"])
        sim.nsteps = int(d["nsteps"])
        sim.x = wp.array(d["x"], dtype=wp.vec3, device=dev)
        sim.v = wp.array(d["v"], dtype=wp.vec3, device=dev)
        sim.w = wp.array(d["w"], dtype=wp.vec3, device=dev)
        sim.mat = wp.array(d["mat"], dtype=wp.int32, device=dev)
        sim.flags = wp.array(d["flags"], dtype=wp.int32, device=dev)
        sim.ids = wp.array(d["ids"], dtype=wp.int32, device=dev)
        sim.xi_t = wp.array(d["xi_t"], dtype=wp.vec3, device=dev)
        sim.th_r = wp.array(d["th_r"], dtype=wp.vec3, device=dev)
        if fmt >= 6 and "md_aux" in d:
            sim.md_aux = wp.array(d["md_aux"], dtype=wp.vec3, device=dev)
            sim.md_dir = wp.array(d["md_dir"], dtype=wp.vec3, device=dev)
        # pre-fmt6 hertz_md checkpoints: md state stays zero (rebuilt), the
        # constructor already allocated the right shape from model_name
        sim._tab = {k: wp.array(d[f"tab_{k}"], dtype=float, device=dev)
                    for k in _TAB_KEYS}
        if fmt >= 2:
            bp = d["bond_params"]
            (sim.bond_kn, sim.bond_ks, sim.bond_sigma_c,
             sim.bond_tau_c, sim.bond_lambda, sim.global_damping) = map(float, bp)
            sim.b_ids = wp.array(d["b_ids"], dtype=wp.int32, device=dev)
            sim.b_fn = wp.array(d["b_fn"], dtype=float, device=dev)
            sim.b_fs = wp.array(d["b_fs"], dtype=wp.vec3, device=dev)
            sim.b_mt = wp.array(d["b_mt"], dtype=float, device=dev)
            sim.b_mb = wp.array(d["b_mb"], dtype=wp.vec3, device=dev)
            sim.has_bonds = bool((d["b_ids"] >= 0).any())
        if fmt >= 4 and "n_clumps" in d:
            sim.clump_id = wp.array(d["clump_id"], dtype=wp.int32, device=dev)
            sim.n_clumps = int(d["n_clumps"])
            if sim.n_clumps:
                sim.c_members = wp.array(d["c_members"], dtype=wp.int32,
                                         device=dev)
                sim.c_start = wp.array(d["c_start"], dtype=wp.int32,
                                       device=dev)
                sim.c_offsets = wp.array(d["c_offsets"], dtype=wp.vec3,
                                         device=dev)
                sim.c_x = wp.array(d["c_x"], dtype=wp.vec3, device=dev)
                sim.c_q = wp.array(d["c_q"], dtype=wp.quat, device=dev)
                sim.c_v = wp.array(d["c_v"], dtype=wp.vec3, device=dev)
                sim.c_w = wp.array(d["c_w"], dtype=wp.vec3, device=dev)
                sim.c_f = wp.zeros(sim.n_clumps, dtype=wp.vec3, device=dev)
                sim.c_t = wp.zeros(sim.n_clumps, dtype=wp.vec3, device=dev)
                sim.c_inv_mass = wp.array(d["c_inv_mass"], dtype=float,
                                          device=dev)
                sim.c_inv_inertia_b = wp.array(d["c_inv_inertia_b"],
                                               dtype=wp.mat33, device=dev)
        return sim


def stable_timestep(model, radius, mass=None, density=None,
                    kn=None, shear_modulus=None, nu=0.3, safety=0.2):
    """Recommended stable time step for explicit DEM integration.

    linear model: fraction of the binary contact half-period
      t_c = pi * sqrt(m_eff / kn),  m_eff = mass/2 (two equal spheres).
    hertz model: fraction of the Rayleigh surface-wave transit time
      T_R = pi * R * sqrt(rho / G) / (0.1631 nu + 0.8766)
      (standard DEM criterion; e.g. Li, Xu & Thornton 2005).
    safety is the fraction applied (typical 0.1-0.3; default 0.2).

    Pass the smallest radius / mass / largest stiffness in a polydisperse
    system to stay conservative.
    """
    r = float(np.min(radius))
    if model == "linear":
        if kn is None or mass is None:
            raise ValueError("linear model needs kn and mass")
        m_eff = float(np.min(mass)) / 2.0
        t_c = math.pi * math.sqrt(m_eff / float(np.max(kn)))
        return safety * t_c
    if model in ("hertz", "hertz_md"):
        # same Rayleigh criterion for both: the MD tangential stiffness is
        # bounded above by the no-slip 8 G* a used in the estimate
        if density is None or shear_modulus is None:
            raise ValueError("hertz model needs density and shear_modulus")
        t_r = (math.pi * r * math.sqrt(density / shear_modulus)
               / (0.1631 * nu + 0.8766))
        return safety * t_r
    raise ValueError(f"unknown model {model}")
