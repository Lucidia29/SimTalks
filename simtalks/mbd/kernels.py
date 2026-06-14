"""Warp kernels for the MBD domain (rigid bodies + joint constraints + drivers).

Formulation: maximal coordinates, acceleration-level Lagrange multipliers with
Baumgarte stabilization (Nikravesh 1988; Haug 1989; Baumgarte 1972) — see
docs/mbd_m0_design.md and docs/provenance_register.md.

All math is float64 (small body counts; constraint drift and long-run period
accuracy dominate cost considerations). Reductions are gather-loops, never
atomics: bitwise determinism is a repo-level property.

Constraint rows are stored as four vec3d Jacobian blocks per row so that
phi_dot = Jva.va + Jwa.wa + Jvb.vb + Jwb.wb  (b side zero when body_b = -1,
i.e. ground). rhs already folds gamma and the Baumgarte terms.
"""
import warp as wp

# joint type codes (host + kernel)
J_SPHERICAL = wp.constant(0)
J_REVOLUTE = wp.constant(1)
J_PRISMATIC = wp.constant(2)
J_DRIVER_ANGLE = wp.constant(3)

_TWO_PI = wp.constant(wp.float64(6.283185307179586))


@wp.func
def _unit(k: int):
    e = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    e[k] = wp.float64(1.0)
    return e


@wp.kernel
def mbd_bias(
    q: wp.array(dtype=wp.quatd),
    w: wp.array(dtype=wp.vec3d),
    inv_m: wp.array(dtype=wp.float64),
    inertia_b: wp.array(dtype=wp.mat33d),
    inv_inertia_b: wp.array(dtype=wp.mat33d),
    f_ext: wp.array(dtype=wp.vec3d),
    t_ext: wp.array(dtype=wp.vec3d),
    gravity: wp.vec3d,
    inv_iw_out: wp.array(dtype=wp.mat33d),
    fv_out: wp.array(dtype=wp.vec3d),
    fw_out: wp.array(dtype=wp.vec3d),
):
    """World inverse inertia + generalized force bias per body.

    fv = m g + f_ext ; fw = t_ext - w x (Iw w)  (gyroscopic folded in).
    Fixed bodies (inv_m = 0) get zero bias — their accelerations are killed
    by inv mass/inertia anyway."""
    i = wp.tid()
    rot = wp.quat_to_matrix(q[i])
    inv_iw = rot * inv_inertia_b[i] * wp.transpose(rot)
    inv_iw_out[i] = inv_iw
    im = inv_m[i]
    fg = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    gyro = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if im > wp.float64(0.0):
        fg = gravity / im
        iw = rot * inertia_b[i] * wp.transpose(rot)
        gyro = wp.cross(w[i], iw * w[i])
    fv_out[i] = f_ext[i] + fg
    fw_out[i] = t_ext[i] - gyro


@wp.kernel
def mbd_assemble(
    # body state
    x: wp.array(dtype=wp.vec3d),
    q: wp.array(dtype=wp.quatd),
    v: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.vec3d),
    # joint definition
    j_type: wp.array(dtype=wp.int32),
    j_a: wp.array(dtype=wp.int32),
    j_b: wp.array(dtype=wp.int32),
    j_pa: wp.array(dtype=wp.vec3d),     # attachment, frame of a (world if ground)
    j_pb: wp.array(dtype=wp.vec3d),
    j_fa: wp.array(dtype=wp.mat33d),    # joint triad, frame of a (cols: x, y, axis)
    j_fb: wp.array(dtype=wp.mat33d),
    j_rc: wp.array2d(dtype=wp.float64),  # per-row constants (initial phi values)
    j_drv: wp.array(dtype=wp.vec3d),    # driver: (theta_offset, omega, accel)
    j_theta_last: wp.array(dtype=wp.float64),  # driver unwrap state
    j_alarm: wp.array(dtype=wp.int32),  # driver unwrap aliasing watchdog
    j_row0: wp.array(dtype=wp.int32),
    # params
    t_now: wp.float64,
    alpha: wp.float64,
    beta: wp.float64,
    # row outputs
    row_a: wp.array(dtype=wp.int32),
    row_b: wp.array(dtype=wp.int32),
    jva: wp.array(dtype=wp.vec3d),
    jwa: wp.array(dtype=wp.vec3d),
    jvb: wp.array(dtype=wp.vec3d),
    jwb: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.float64),
    phi_out: wp.array(dtype=wp.float64),
):
    """Assemble constraint rows for one joint (one thread per joint).

    rhs = gamma - 2*alpha*phi_dot - beta^2*phi   (Baumgarte folded in).
    gamma derivations follow the dot-1 / dot-2 / spherical primitives of
    Nikravesh (1988), ch. 6-7, re-derived in docs/mbd_m0_design.md §3."""
    j = wp.tid()
    typ = j_type[j]
    ia = j_a[j]
    ib = j_b[j]
    r0 = j_row0[j]

    zero64 = wp.float64(0.0)
    zerov = wp.vec3d(zero64, zero64, zero64)

    xa = x[ia]
    qa = q[ia]
    va = v[ia]
    wa = w[ia]
    da = wp.quat_rotate(qa, j_pa[j])
    ra = wp.quat_to_matrix(qa)
    ta = ra * j_fa[j]                  # world triad, side a

    xb = zerov
    vb = zerov
    wb = zerov
    db = j_pb[j]                       # ground: stored world, rotation = identity
    tb = j_fb[j]
    if ib >= 0:
        xb = x[ib]
        vb = v[ib]
        wb = w[ib]
        db = wp.quat_rotate(q[ib], j_pb[j])
        tb = wp.quat_to_matrix(q[ib]) * j_fb[j]

    pa = xa + da
    pb = xb + db

    if typ == J_SPHERICAL or typ == J_REVOLUTE or typ == J_PRISMATIC:
        if typ == J_SPHERICAL or typ == J_REVOLUTE:
            # 3 spherical rows: phi = pa - pb
            gam_v = -(wp.cross(wa, wp.cross(wa, da))
                      - wp.cross(wb, wp.cross(wb, db)))
            phid_v = va + wp.cross(wa, da) - vb - wp.cross(wb, db)
            phi_v = pa - pb
            for k in range(3):
                e = _unit(k)
                r = r0 + k
                row_a[r] = ia
                row_b[r] = ib
                jva[r] = e
                jwa[r] = wp.cross(da, e)
                jvb[r] = -e
                jwb[r] = wp.cross(e, db)
                phi_k = phi_v[k] - j_rc[j, k]
                phi_out[r] = phi_k
                rhs[r] = (gam_v[k] - wp.float64(2.0) * alpha * phid_v[k]
                          - beta * beta * phi_k)
        if typ == J_REVOLUTE:
            # 2 dot-1 rows: axis_a . x_b = c3, axis_a . y_b = c4
            za = ta * _unit(2)
            for k in range(2):
                bv = tb * _unit(k)
                r = r0 + 3 + k
                row_a[r] = ia
                row_b[r] = ib
                jva[r] = zerov
                jvb[r] = zerov
                cab = wp.cross(za, bv)
                jwa[r] = cab
                jwb[r] = -cab
                phi = wp.dot(za, bv) - j_rc[j, 3 + k]
                phid = wp.dot(wa, cab) - wp.dot(wb, cab)
                gam = -(wp.dot(bv, wp.cross(wa, wp.cross(wa, za)))
                        + wp.float64(2.0) * wp.dot(wp.cross(wa, za),
                                                   wp.cross(wb, bv))
                        + wp.dot(za, wp.cross(wb, wp.cross(wb, bv))))
                phi_out[r] = phi
                rhs[r] = (gam - wp.float64(2.0) * alpha * phid
                          - beta * beta * phi)
        if typ == J_PRISMATIC:
            # rows 0-2 lock relative rotation: za.xb, za.yb, xa.yb
            za = ta * _unit(2)
            xav = ta * _unit(0)
            for k in range(3):
                av = za
                bk = k
                if k == 2:
                    av = xav
                    bk = 1
                bv = tb * _unit(bk)
                r = r0 + k
                row_a[r] = ia
                row_b[r] = ib
                jva[r] = zerov
                jvb[r] = zerov
                cab = wp.cross(av, bv)
                jwa[r] = cab
                jwb[r] = -cab
                phi = wp.dot(av, bv) - j_rc[j, k]
                phid = wp.dot(wa, cab) - wp.dot(wb, cab)
                gam = -(wp.dot(bv, wp.cross(wa, wp.cross(wa, av)))
                        + wp.float64(2.0) * wp.dot(wp.cross(wa, av),
                                                   wp.cross(wb, bv))
                        + wp.dot(av, wp.cross(wb, wp.cross(wb, bv))))
                phi_out[r] = phi
                rhs[r] = (gam - wp.float64(2.0) * alpha * phid
                          - beta * beta * phi)
            # rows 3-4 lock transverse translation: dot-2 with xa, ya
            h = pb - pa
            hd = vb + wp.cross(wb, db) - va - wp.cross(wa, da)
            for k in range(2):
                av = ta * _unit(k)
                r = r0 + 3 + k
                row_a[r] = ia
                row_b[r] = ib
                jva[r] = -av
                jwa[r] = wp.cross(av, h) - wp.cross(da, av)
                jvb[r] = av
                jwb[r] = wp.cross(db, av)
                phi = wp.dot(av, h) - j_rc[j, 3 + k]
                phid = (wp.dot(wa, wp.cross(av, h))
                        - wp.dot(wa, wp.cross(da, av))
                        - wp.dot(av, va) + wp.dot(av, vb)
                        + wp.dot(wb, wp.cross(db, av)))
                gam = -(wp.dot(h, wp.cross(wa, wp.cross(wa, av)))
                        + wp.float64(2.0) * wp.dot(wp.cross(wa, av), hd)
                        + wp.dot(av, wp.cross(wb, wp.cross(wb, db))
                                 - wp.cross(wa, wp.cross(wa, da))))
                phi_out[r] = phi
                rhs[r] = (gam - wp.float64(2.0) * alpha * phid
                          - beta * beta * phi)

    if typ == J_DRIVER_ANGLE:
        # relative angle about hinge axis (triads shared with the revolute):
        # theta = atan2(xa . yb, xa . xb), unwrapped across steps.
        xav = ta * _unit(0)
        xbv = tb * _unit(0)
        ybv = tb * _unit(1)
        zbv = tb * _unit(2)
        th_raw = wp.atan2(wp.dot(xav, ybv), wp.dot(xav, xbv))
        th_prev = j_theta_last[j]
        dth = th_raw - th_prev
        dth = dth - _TWO_PI * wp.round(dth / _TWO_PI)
        # unwrap aliasing watchdog: per-step relative rotation approaching pi
        # means the nearest-branch unwrap may have picked the wrong winding
        # (codex_D02 finding #2). Flag loudly, never truncate silently.
        if wp.abs(dth) > wp.float64(1.5):
            j_alarm[j] = 1
        th = th_prev + dth
        j_theta_last[j] = th
        # commanded angle f(t) = theta0 + omega t + 1/2 accel t^2 (j_drv = the
        # three coefficients). The inertial branch (accel != 0) is what makes
        # the driver multiplier carry a non-trivial motor torque I_axis * accel
        # at constant gravity — the gravity-balance branch alone (accel = 0)
        # never exercises f''. gamma picks up +f'' = +accel (A review HIGH #2).
        tt = t_now
        f_t = j_drv[j][0] + j_drv[j][1] * tt + wp.float64(0.5) * j_drv[j][2] * tt * tt
        fd_t = j_drv[j][1] + j_drv[j][2] * tt
        fdd_t = j_drv[j][2]
        r = r0
        row_a[r] = ia
        row_b[r] = ib
        jva[r] = zerov
        jvb[r] = zerov
        jwa[r] = zbv
        jwb[r] = -zbv
        phi = th - f_t
        phid = wp.dot(wa - wb, zbv) - fd_t
        gam = -wp.dot(wa - wb, wp.cross(wb, zbv)) + fdd_t
        phi_out[r] = phi
        rhs[r] = gam - wp.float64(2.0) * alpha * phid - beta * beta * phi


@wp.kernel
def mbd_schur(
    row_a: wp.array(dtype=wp.int32),
    row_b: wp.array(dtype=wp.int32),
    jva: wp.array(dtype=wp.vec3d),
    jwa: wp.array(dtype=wp.vec3d),
    jvb: wp.array(dtype=wp.vec3d),
    jwb: wp.array(dtype=wp.vec3d),
    inv_m: wp.array(dtype=wp.float64),
    inv_iw: wp.array(dtype=wp.mat33d),
    m: int,
    s_out: wp.array2d(dtype=wp.float64),
):
    """S = J M^-1 J^T, one thread per entry. Rows touch at most two bodies, so
    each entry sums over the matching (side_i, side_j) body pairs."""
    tid = wp.tid()
    i = tid // m
    jj = tid % m
    s = wp.float64(0.0)
    ai = row_a[i]
    bi = row_b[i]
    aj = row_a[jj]
    bj = row_b[jj]
    if ai >= 0:
        if ai == aj:
            s += inv_m[ai] * wp.dot(jva[i], jva[jj])
            s += wp.dot(jwa[i], inv_iw[ai] * jwa[jj])
        if ai == bj:
            s += inv_m[ai] * wp.dot(jva[i], jvb[jj])
            s += wp.dot(jwa[i], inv_iw[ai] * jwb[jj])
    if bi >= 0:
        if bi == aj:
            s += inv_m[bi] * wp.dot(jvb[i], jva[jj])
            s += wp.dot(jwb[i], inv_iw[bi] * jwa[jj])
        if bi == bj:
            s += inv_m[bi] * wp.dot(jvb[i], jvb[jj])
            s += wp.dot(jwb[i], inv_iw[bi] * jwb[jj])
    s_out[i, jj] = s


@wp.kernel
def mbd_schur_rhs(
    row_a: wp.array(dtype=wp.int32),
    row_b: wp.array(dtype=wp.int32),
    jva: wp.array(dtype=wp.vec3d),
    jwa: wp.array(dtype=wp.vec3d),
    jvb: wp.array(dtype=wp.vec3d),
    jwb: wp.array(dtype=wp.vec3d),
    inv_m: wp.array(dtype=wp.float64),
    inv_iw: wp.array(dtype=wp.mat33d),
    fv: wp.array(dtype=wp.vec3d),
    fw: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.float64),
    rhs_c: wp.array(dtype=wp.float64),
):
    """rhs_c = rhs - J M^-1 F (one thread per row)."""
    i = wp.tid()
    s = wp.float64(0.0)
    ai = row_a[i]
    bi = row_b[i]
    if ai >= 0:
        s += inv_m[ai] * wp.dot(jva[i], fv[ai])
        s += wp.dot(jwa[i], inv_iw[ai] * fw[ai])
    if bi >= 0:
        s += inv_m[bi] * wp.dot(jvb[i], fv[bi])
        s += wp.dot(jwb[i], inv_iw[bi] * fw[bi])
    rhs_c[i] = rhs[i] - s


@wp.kernel
def mbd_solve(
    s: wp.array2d(dtype=wp.float64),
    rhs_c: wp.array(dtype=wp.float64),
    m: int,
    eps_rel: wp.float64,
    lam: wp.array(dtype=wp.float64),
):
    """Dense LU with partial pivoting on the Schur complement (single thread;
    m <= O(64) in M0 — solve cost is negligible against the DEM kernels).

    Diagonal regularization eps_rel * max(diag) keeps consistent redundant
    constraint sets (planar mechanisms built from spatial joints) solvable
    with a min-norm-ish multiplier choice, and smooths the solve for future
    differentiability."""
    # regularize
    dmax = wp.float64(0.0)
    for k in range(m):
        dk = wp.abs(s[k, k])
        if dk > dmax:
            dmax = dk
    reg = eps_rel * wp.max(dmax, wp.float64(1.0e-30))
    for k in range(m):
        s[k, k] = s[k, k] + reg
        lam[k] = rhs_c[k]
    # forward elimination with partial pivoting
    for k in range(m):
        p = k
        pmax = wp.abs(s[k, k])
        for i in range(k + 1, m):
            aik = wp.abs(s[i, k])
            if aik > pmax:
                pmax = aik
                p = i
        if p != k:
            for jj in range(k, m):
                tmp = s[p, jj]
                s[p, jj] = s[k, jj]
                s[k, jj] = tmp
            tmp2 = lam[p]
            lam[p] = lam[k]
            lam[k] = tmp2
        piv = s[k, k]
        for i in range(k + 1, m):
            fac = s[i, k] / piv
            if fac != wp.float64(0.0):
                for jj in range(k + 1, m):
                    s[i, jj] = s[i, jj] - fac * s[k, jj]
                lam[i] = lam[i] - fac * lam[k]
            s[i, k] = wp.float64(0.0)
    # back substitution
    for k2 in range(m):
        k = m - 1 - k2
        acc = lam[k]
        for jj in range(k + 1, m):
            acc -= s[k, jj] * lam[jj]
        lam[k] = acc / s[k, k]


@wp.kernel
def mbd_integrate(
    row_a: wp.array(dtype=wp.int32),
    row_b: wp.array(dtype=wp.int32),
    jva: wp.array(dtype=wp.vec3d),
    jwa: wp.array(dtype=wp.vec3d),
    jvb: wp.array(dtype=wp.vec3d),
    jwb: wp.array(dtype=wp.vec3d),
    lam: wp.array(dtype=wp.float64),
    m: int,
    inv_m: wp.array(dtype=wp.float64),
    inv_iw: wp.array(dtype=wp.mat33d),
    fv: wp.array(dtype=wp.vec3d),
    fw: wp.array(dtype=wp.vec3d),
    dt: wp.float64,
    x: wp.array(dtype=wp.vec3d),
    q: wp.array(dtype=wp.quatd),
    v: wp.array(dtype=wp.vec3d),
    w: wp.array(dtype=wp.vec3d),
):
    """udot = M^-1 (F + J^T lam), then semi-implicit Euler (matches the DEM
    integrator family). Constraint impulses gathered by row scan — m is small
    and gather keeps the update bitwise deterministic (no atomics)."""
    i = wp.tid()
    acc_f = fv[i]
    acc_t = fw[i]
    for r in range(m):
        if row_a[r] == i:
            acc_f += jva[r] * lam[r]
            acc_t += jwa[r] * lam[r]
        if row_b[r] == i:
            acc_f += jvb[r] * lam[r]
            acc_t += jwb[r] * lam[r]
    v_new = v[i] + inv_m[i] * acc_f * dt
    w_new = w[i] + (inv_iw[i] * acc_t) * dt
    v[i] = v_new
    w[i] = w_new
    x[i] = x[i] + v_new * dt
    qi = q[i]
    dq = wp.quatd(w_new[0], w_new[1], w_new[2], wp.float64(0.0)) * qi
    half_dt = wp.float64(0.5) * dt
    q[i] = wp.normalize(wp.quatd(
        qi[0] + half_dt * dq[0], qi[1] + half_dt * dq[1],
        qi[2] + half_dt * dq[2], qi[3] + half_dt * dq[3]))
