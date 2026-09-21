"""Staggered central differences for undamped resident dynamics.

At t_n store u_n and v_(n-1/2); at startup store physical v_0.
kick_dt = h/2 initially, (previous_h+h)/2 subsequently. Drift uses h.
Written independently from the equations; no commercial source is embedded.
"""
import warp as wp

@wp.kernel
def _trial_64(
    status: wp.array(dtype=wp.int32),
    f_ext: wp.array(dtype=wp.vec3d), f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=wp.float64), free_mask: wp.array(dtype=float),
    kick_dt: wp.float64, dt: wp.float64,
    v: wp.array(dtype=wp.vec3d), u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3), offset: wp.array(dtype=wp.vec3),
    vn: wp.array(dtype=wp.vec3d), un: wp.array(dtype=wp.vec3d),
    xn: wp.array(dtype=wp.vec3),
):
    if status[0] >= 0:
        return
    i = wp.tid()
    a = m_inv[i] * wp.float64(free_mask[i]) * (
        f_ext[i] - wp.vec3d(wp.float64(f_int[i][0]),
                           wp.float64(f_int[i][1]), wp.float64(f_int[i][2])))
    value = wp.vec3d(wp.float64(v[i][0]), wp.float64(v[i][1]),
                     wp.float64(v[i][2])) + kick_dt * a
    next_v = value
    next_u = u[i] + dt * wp.vec3d(wp.float64(next_v[0]),
                                  wp.float64(next_v[1]), wp.float64(next_v[2]))
    vn[i] = next_v
    un[i] = next_u
    xn[i] = X[i] + offset[0] + wp.vec3(wp.float32(next_u[0]),
                                      wp.float32(next_u[1]), wp.float32(next_u[2]))

@wp.kernel
def _trial_32(
    status: wp.array(dtype=wp.int32),
    f_ext: wp.array(dtype=wp.vec3d), f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=wp.float64), free_mask: wp.array(dtype=float),
    kick_dt: wp.float64, dt: wp.float64,
    v: wp.array(dtype=wp.vec3), u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3), offset: wp.array(dtype=wp.vec3),
    vn: wp.array(dtype=wp.vec3), un: wp.array(dtype=wp.vec3d),
    xn: wp.array(dtype=wp.vec3),
):
    if status[0] >= 0:
        return
    i = wp.tid()
    a = m_inv[i] * wp.float64(free_mask[i]) * (
        f_ext[i] - wp.vec3d(wp.float64(f_int[i][0]),
                           wp.float64(f_int[i][1]), wp.float64(f_int[i][2])))
    value = wp.vec3d(wp.float64(v[i][0]), wp.float64(v[i][1]),
                     wp.float64(v[i][2])) + kick_dt * a
    next_v = wp.vec3(wp.float32(value[0]), wp.float32(value[1]), wp.float32(value[2]))
    next_u = u[i] + dt * wp.vec3d(wp.float64(next_v[0]),
                                  wp.float64(next_v[1]), wp.float64(next_v[2]))
    vn[i] = next_v
    un[i] = next_u
    xn[i] = X[i] + offset[0] + wp.vec3(wp.float32(next_u[0]),
                                      wp.float32(next_u[1]), wp.float32(next_u[2]))
