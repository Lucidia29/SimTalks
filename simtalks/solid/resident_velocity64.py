"""Static S5 V velocity kernels; element forces and CSR gather stay FP32."""
import warp as wp

@wp.kernel
def _guarded_trial(
    status: wp.array(dtype=wp.int32),
    f_ext: wp.array(dtype=wp.vec3d),
    f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=wp.float64),
    free_mask: wp.array(dtype=float),
    damping: wp.float64,
    dt: wp.float64,
    v: wp.array(dtype=wp.vec3d),
    u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3),
    position_offset: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3d),
    u_new: wp.array(dtype=wp.vec3d),
    x_new: wp.array(dtype=wp.vec3),
):
    """Mass-consistent mixed-precision central-difference update.

    The optional ``mass_precision='float64'`` path keeps external force,
    inverse mass, damping, and the actual force-to-acceleration product in
    fp64.  Velocity and force/stress state otherwise retain the established
    fp32 ABI, so the final velocity is rounded only after the fp64 update.
    """
    if status[0] >= 0:
        return
    i = wp.tid()
    fm = wp.float64(free_mask[i])
    vx = wp.float64(v[i][0])
    vy = wp.float64(v[i][1])
    vz = wp.float64(v[i][2])
    fx = (
        f_ext[i][0]
        - wp.float64(f_int[i][0])
        - damping * vx
    )
    fy = (
        f_ext[i][1]
        - wp.float64(f_int[i][1])
        - damping * vy
    )
    fz = (
        f_ext[i][2]
        - wp.float64(f_int[i][2])
        - damping * vz
    )
    inv_mass = m_inv[i]
    vn = wp.vec3d(
        vx + dt * inv_mass * fx * fm,
        vy + dt * inv_mass * fy * fm,
        vz + dt * inv_mass * fz * fm,
    )
    delta_u = wp.vec3d(
        dt * wp.float64(vn[0]),
        dt * wp.float64(vn[1]),
        dt * wp.float64(vn[2]),
    )
    un = u[i] + delta_u
    v_new[i] = vn
    u_new[i] = un
    un32 = wp.vec3(
        wp.float32(un[0]),
        wp.float32(un[1]),
        wp.float32(un[2]),
    )
    x_new[i] = X[i] + position_offset[0] + un32

@wp.kernel
def _nodes_finite(status: wp.array(dtype=wp.int32), stage: int,
                  x: wp.array(dtype=wp.vec3), u: wp.array(dtype=wp.vec3d),
                  v: wp.array(dtype=wp.vec3d), f_ext: wp.array(dtype=wp.vec3d),
                  f_int: wp.array(dtype=wp.vec3),
                  failed: wp.array(dtype=wp.int32)):
    if status[0] >= 0:
        return
    i = wp.tid()
    valid = True
    for c in range(3):
        valid = valid and wp.isfinite(x[i][c]) and wp.isfinite(u[i][c]) and wp.isfinite(v[i][c])
        if stage == 0:
            valid = valid and wp.isfinite(f_ext[i][c]) and wp.isfinite(f_int[i][c])
    if not valid:
        wp.atomic_min(failed, stage, i)

@wp.kernel
def _commit(status: wp.array(dtype=wp.int32), xn: wp.array(dtype=wp.vec3),
            un: wp.array(dtype=wp.vec3d), vn: wp.array(dtype=wp.vec3d),
            x: wp.array(dtype=wp.vec3), u: wp.array(dtype=wp.vec3d),
            v: wp.array(dtype=wp.vec3d)):
    if status[0] >= 0:
        return
    i = wp.tid()
    x[i] = xn[i]
    u[i] = un[i]
    v[i] = vn[i]

@wp.kernel
def _nodes(status: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3d),
           v: wp.array(dtype=wp.vec3d), mass: wp.array(dtype=wp.float64),
           fc: wp.array(dtype=wp.vec3d), fe: wp.array(dtype=wp.vec3d),
           g: wp.vec3d, initial_com: wp.vec3d,
           h: wp.array2d(dtype=wp.float64), row: int):
    if status[0] >= 0:
        return
    i = wp.tid()
    vi = wp.vec3d(wp.float64(v[i][0]), wp.float64(v[i][1]), wp.float64(v[i][2]))
    p = mass[i] * vi
    l = wp.cross(x[i], p)
    tc = wp.cross(x[i], fc[i])
    te = wp.cross(x[i], fe[i])
    for c in range(3):
        wp.atomic_add(h, row, c, mass[i] * x[i][c])
        wp.atomic_add(h, row, 3+c, p[c])
        wp.atomic_add(h, row, 6+c, l[c])
        wp.atomic_add(h, row, 9+c, fc[i][c])
        wp.atomic_add(h, row, 12+c, tc[c])
        wp.atomic_add(h, row, 15+c, te[c])
    wp.atomic_add(h, row, 18, wp.float64(.5) * wp.dot(p, vi))
    wp.atomic_add(h, row, 21, mass[i] * wp.dot(g, x[i] - initial_com))

@wp.kernel
def _promote_velocity(source: wp.array(dtype=wp.vec3),
                      target: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    target[i] = wp.vec3d(wp.float64(source[i][0]),
                         wp.float64(source[i][1]), wp.float64(source[i][2]))
