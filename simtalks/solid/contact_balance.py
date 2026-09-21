"""Same-time contact balances for the fixed-grid, free-body penalty runners.

These diagnostics do not change forces or integration. Dissipation and projection
impulse are zero by this runner's model contract, not inferred from a residual.
"""
import numpy as np
import warp as wp

N_BALANCE = 13  # P_sync(3), L_sync(3), KE_sync, internal force(3), torque(3)


@wp.func
def _add(x: wp.vec3d, v: wp.vec3d, m: wp.float64, inv: wp.float64,
         fe: wp.vec3d, fi32: wp.vec3, half: wp.float64,
         b: wp.array2d(dtype=wp.float64), row: int):
    fi = wp.vec3d(wp.float64(fi32[0]), wp.float64(fi32[1]), wp.float64(fi32[2]))
    vs = v + half * inv * (fe - fi)
    p = m * vs
    l = wp.cross(x, p)
    ti = -wp.cross(x, fi)
    for c in range(3):
        wp.atomic_add(b, row, c, p[c])
        wp.atomic_add(b, row, 3+c, l[c])
        wp.atomic_add(b, row, 7+c, -fi[c])
        wp.atomic_add(b, row, 10+c, ti[c])
    wp.atomic_add(b, row, 6, wp.float64(.5)*m*wp.dot(vs, vs))


@wp.kernel
def _nodes64(status: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3d),
             v: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.float64),
             inv: wp.array(dtype=wp.float64), fe: wp.array(dtype=wp.vec3d),
             fi: wp.array(dtype=wp.vec3), half: wp.float64,
             b: wp.array2d(dtype=wp.float64), row: int):
    if status[0] < 0:
        i = wp.tid()
        _add(x[i], v[i], m[i], inv[i], fe[i], fi[i], half, b, row)


@wp.kernel
def _nodes32(status: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3d),
             v: wp.array(dtype=wp.vec3), m: wp.array(dtype=wp.float64),
             inv: wp.array(dtype=wp.float64), fe: wp.array(dtype=wp.vec3d),
             fi: wp.array(dtype=wp.vec3), half: wp.float64,
             b: wp.array2d(dtype=wp.float64), row: int):
    if status[0] < 0:
        i = wp.tid()
        vi = wp.vec3d(wp.float64(v[i][0]), wp.float64(v[i][1]), wp.float64(v[i][2]))
        _add(x[i], vi, m[i], inv[i], fe[i], fi[i], half, b, row)


@wp.kernel
def _clear(b: wp.array2d(dtype=wp.float64), row: int):
    b[row, wp.tid()] = wp.float64(0.)


def observe(run, row, physical_row=None):
    n = row if physical_row is None else physical_row
    half = .5*run.dt if n and run.time_scheme == "central_difference" else 0.
    s = run.solid
    wp.launch(_clear, N_BALANCE, inputs=[run.balance, row], device=run.device)
    wp.launch(_nodes64 if run.velocity_precision == "float64" else _nodes32,
              s.n_node, inputs=[run.stepper.status, run.absolute, s.v, s.m_node,
              s.m_inv, run.f_ext, s.f_int, wp.float64(half), run.balance, row],
              device=run.device)


def impulse(force, dt, scheme):
    """Impulse at each saved position time; all integration steps required."""
    f = np.asarray(force, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0 or not np.isfinite(f).all():
        raise ValueError("finite (rows,3) forces required")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("positive finite dt required")
    if scheme == "central_difference":
        increments = .5*dt*(f[:-1]+f[1:])
    elif scheme == "legacy_kick_drift":
        increments = dt*f[:-1]
    else:
        raise ValueError("unknown time scheme")
    return np.vstack([np.zeros((1,3)), np.cumsum(increments, axis=0)])


def contact_events(time_s, active):
    """Sample-bracketed geometric events; does not resolve sub-step chatter."""
    t, a = np.asarray(time_s, dtype=float), np.asarray(active)
    if (t.ndim != 1 or not len(t) or a.shape != t.shape or
            not np.isfinite(t).all() or not np.isfinite(a).all() or
            np.any(np.diff(t) <= 0) or np.any(a < 0)):
        raise ValueError("ordered finite time and nonnegative active counts required")
    on = a > 0
    intervals = []
    begin = None
    for i in range(len(t)):
        if on[i] and (i == 0 or not on[i-1]):
            begin = dict(start_bracket_s=[float(t[max(0,i-1)]),float(t[i])],
                         initial_contact=bool(i == 0))
        if not on[i] and i and on[i-1]:
            intervals.append(dict(begin, end_bracket_s=[float(t[i-1]),float(t[i])],
                                  terminal_active=False))
            begin = None
    if begin is not None:
        intervals.append(dict(begin, end_bracket_s=None, terminal_active=True))
    return dict(intervals=intervals, interval_count=len(intervals),
                terminal_active=bool(on[-1]),
                separation_observed=bool(np.any(on[:-1] & ~on[1:])),
                event_time_kind="adjacent integration-sample brackets")


def extract(run, h, b):
    if b.shape != (len(h), N_BALANCE) or not np.isfinite(b).all():
        raise FloatingPointError("invalid balance observations")
    scheme, dt = run.time_scheme, run.dt
    jc = impulse(h[:,9:12], dt, scheme)
    ji = impulse(b[:,7:10], dt, scheme)
    time = np.arange(len(h))*dt
    jg = time[:,None]*run.mass*run.gravity
    tc = impulse(h[:,12:15], dt, scheme)
    tg = impulse(h[:,15:18]-h[:,12:15], dt, scheme)
    ti = impulse(b[:,10:13], dt, scheme)
    dp, dl = b[:,:3]-b[0,:3], b[:,3:6]-b[0,3:6]
    energy = b[:,6]+h[:,19]+h[:,20]-h[:,21]
    return dict(time_s=time, momentum_kg_m_s=b[:,:3],
                angular_momentum_kg_m2_s=b[:,3:6], kinetic_energy_j=b[:,6],
                internal_resultant_n=b[:,7:10], internal_torque_nm=b[:,10:13],
                contact_impulse_ns=jc, gravity_impulse_ns=jg, internal_impulse_ns=ji,
                external_momentum_residual_ns=dp-jc-jg,
                arithmetic_momentum_residual_ns=dp-jc-jg-ji,
                contact_angular_impulse_nms=tc, gravity_angular_impulse_nms=tg,
                internal_angular_impulse_nms=ti,
                external_angular_residual_nms=dl-tc-tg,
                arithmetic_angular_residual_nms=dl-tc-tg-ti,
                mechanical_energy_j=energy, energy_error_j=energy-energy[0],
                velocity_kind=("synchronized_central_difference" if scheme == "central_difference"
                               else "legacy_algorithmic"),
                energy_time_kind=("position_time_s" if scheme == "central_difference"
                                  else "legacy_algorithmic_not_centered"),
                physical_dissipation_j=0., projection_impulse_ns=[0.,0.,0.],
                events=contact_events(time,h[:,25]))
