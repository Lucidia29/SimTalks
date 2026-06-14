"""L2b — steady-state fixed-point adjoint of TwoPhaseFluid3D, reverse-solving
the Gidaspow Ergun coefficients (params[0]=150, params[1]=1.75).

Steady state x*=(u,v,w,p) satisfies R(x,theta)=step(x,theta)-x=0.  For an
observable L(x*) (here the inlet excess pressure drop):
    (I - J^T) lambda = -dL/dx ,  J = d step/d x        (BiCGStab, matrix-free)
    dL/dtheta = -lambda^T d step/d theta
Both the CG matvec (J^T v) and the final theta-gradient come from ONE taped
full step at x* (state_vjp): seed on the output state, read input state.grad
(=J^T seed) and params.grad (=d step^T/d theta . seed).

Spike confirmed rho(J_full)=0.984<1 → (I-J^T) well-posed.  Full step needs the
correct/accumulate tail with FRESH output buffers (the L2a in-place lessons):
correct writes fresh u_out/v_out/w_out (it never reads its own output), and a
fresh out-of-place k_accumulate gives p_out=p+phi — so the input x* stays
read-only and the state-VJP is correct.
"""
import os
import sys

import numpy as np
import warp as wp
import warp._src.context as _wpctx

from simtalks.fluid.two_phase import (
    TwoPhaseFluid3D, _beta_gidaspow, _faces_avg_x, _faces_avg_y, _faces_avg_z,
    _tp_predict_u, _tp_predict_v, _tp_predict_w,
    _tp_poisson_coeff, _tp_div_eps,
    _tp_correct_u, _tp_correct_v, _tp_correct_w)
from simtalks.adjoint.adjoint_step import (
    Geom, VALIDATED_GEOM, build_eps, field_c_vjp, k_drag, k_drag_v,
    N, L, RHO_F, MU_F, D, U_S, G, H, H3, _ARRAYS)

wp.init()
DEV = os.environ.get("L2_DEVICE", "cpu")    # set L2_DEVICE=cuda for the GPU parity run (L2c)
NXNZ = N * N                       # cells averaged in p.mean(axis=(0,2)) — validated bed


def _state_offsets(n):
    """Flatten layout [u, v, w, p] for an n^3 MAC grid (n=4: u 80, v 80, w 80,
    p 64 -> 304).  Sizes follow the staggered shapes, so the (I - J^T) Krylov
    state vector tracks ANY geometry."""
    su = (n + 1) * n * n
    sv = n * (n + 1) * n
    sw = n * n * (n + 1)
    sp = n * n * n
    return [0, su, su + sv, su + sv + sw, su + sv + sw + sp]


# back-compat module-level layout (validated bed, n=N)
_SU = (N + 1) * N * N
_SV = N * (N + 1) * N
_SW = N * N * (N + 1)
_SP = N * N * N
_O = _state_offsets(N)


def _pack(u, v, w, p):
    return np.concatenate([u.ravel(), v.ravel(), w.ravel(), p.ravel()])


def _unpack(x, n=N, offsets=None):
    o = offsets if offsets is not None else _state_offsets(n)
    return (x[o[0]:o[1]].reshape(n + 1, n, n),
            x[o[1]:o[2]].reshape(n, n + 1, n),
            x[o[2]:o[3]].reshape(n, n, n + 1),
            x[o[3]:o[4]].reshape(n, n, n))


@wp.kernel
def k_accumulate(p_in: wp.array3d(dtype=wp.float64), phi: wp.array3d(dtype=wp.float64),
                 p_out: wp.array3d(dtype=wp.float64)):
    i, j, k = wp.tid()
    p_out[i, j, k] = p_in[i, j, k] + phi[i, j, k]          # out-of-place (not _tp_accumulate)


def _wx(a):
    return wp.array(a, dtype=wp.float64, device=DEV)


def bicgstab(matvec, g, tol=1e-9, maxit=400):
    """Matrix-free BiCGStab for (I - J^T) lambda = g with restart-on-breakdown.

    Plain BiCGStab loses the shadow-residual orthogonality (rhat @ r -> 0) when
    the operator is poorly conditioned — at the validated n=4 bed it converges
    cleanly, but a finer bed (n=8) has (I - J^T) with a ~10^2-10^3 dynamic range
    and the un-restarted iteration stalls at res ~ 0.1 (rho collapses to ~1e-17,
    a hard ZeroDivision a few iters later).  The fix is the textbook remedy:
    detect the breakdown (|rho| tiny relative to ||rhat|| ||r||, or a vanishing
    matvec denominator) and RESTART (rhat = r, rho_o=alpha=omega=1, p=v=0).

    The restart branch only fires when a denominator is actually degenerate, so
    the n=4 trajectory is unchanged (its denominators stay O(1e-2); the A
    bitwise regression confirms byte-identical gradients).  fp64 throughout."""
    x = np.zeros_like(g)
    r = g - matvec(x)
    rhat = r.copy()
    rho_o = alpha = omega = 1.0
    p = np.zeros_like(g)
    v = np.zeros_like(g)
    bn = np.linalg.norm(g) + 1e-300
    hist = []
    eps = np.finfo(float).eps

    def _restart(rcur):
        # reset the shadow residual to the current residual and clear the
        # search direction (a fresh BiCGStab start from the current iterate)
        return rcur.copy(), 1.0, 1.0, 1.0, np.zeros_like(g), np.zeros_like(g)

    for _ in range(maxit):
        rho = float(rhat @ r)
        # breakdown: shadow orthogonality lost (rho ~ 0 vs the residual norms)
        if abs(rho) <= eps * (np.linalg.norm(rhat) * np.linalg.norm(r) + 1e-300):
            rhat, rho_o, alpha, omega, p, v = _restart(r)
            rho = float(rhat @ r)
            if rho == 0.0:                  # r already zero -> done
                break
        beta = (rho / rho_o) * (alpha / omega)
        rho_o = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        rhatv = float(rhat @ v)
        if rhatv == 0.0:                    # matvec denom degenerate -> restart
            rhat, rho_o, alpha, omega, p, v = _restart(r)
            continue
        alpha = rho / rhatv
        s = r - alpha * v
        if np.linalg.norm(s) / bn < tol:
            x += alpha * p
            hist.append(np.linalg.norm(s) / bn)
            break
        t = matvec(s)
        tt = float(t @ t)
        if tt == 0.0:                       # s in the null space of the matvec
            x += alpha * p
            r = s
            res = np.linalg.norm(r) / bn
            hist.append(res)
            if res < tol:
                break
            rhat, rho_o, alpha, omega, p, v = _restart(r)
            continue
        omega = float(t @ s) / tt
        x += alpha * p + omega * s
        r = s - omega * t
        res = np.linalg.norm(r) / bn
        hist.append(res)
        if res < tol:
            break
        if omega == 0.0:                    # stagnation -> restart
            rhat, rho_o, alpha, omega, p, v = _restart(r)
    return x, hist


def _make_solver(t0, t1, u_s=U_S, geom: Geom = VALIDATED_GEOM):
    """Build fluid, march to steady x*, install requires_grad + record_func GMG
    bridge, and return a step_vjp closure + x* + observables.

    All array sizes, kernel launch dims and physical scalars (L, h, D, rho_f,
    mu_f, …) are taken from ``geom`` — the validation bed is just one Geom, so
    the same code path differentiates ANY (n_cells, rows, layers) bed."""
    n = geom.n
    f = TwoPhaseFluid3D(n, geom.L, geom.rho_f, geom.mu_f, geom.D,
                        u_superficial=u_s, g=geom.g, device=DEV)
    f.set_porosity(build_eps(geom))
    f.params = wp.array([t0, t1, 0.15, 0.687, 2.65, 0.44, geom.mu_f, geom.rho_f],
                        dtype=float, device=DEV, requires_grad=True)
    info = f.run_to_steady(steady_tol=1e-9, max_steps=12000, check_every=50)
    u_s_, v_s_, w_s_, p_s_ = (f.u.numpy().copy(), f.v.numpy().copy(),
                              f.w.numpy().copy(), f.p.numpy().copy())
    excess = _excess_dp(f, geom)

    for nm in _ARRAYS:
        getattr(f, nm).requires_grad = True
    f.params.requires_grad = True
    f.poisson.levels[0]['p'].requires_grad = True
    poisson = f.poisson
    rt = _wpctx.runtime
    orig_set, orig_solve = poisson.set_coefficients, poisson.solve

    def traced_set(c):
        sv = rt.tape; rt.tape = None
        orig_set(c)
        rt.tape = sv

    def traced_solve(b, p0=None, tol=1e-8, max_cycles=20):
        sv = rt.tape; rt.tape = None
        pw, inf = orig_solve(b, p0=p0, tol=1e-12, max_cycles=60)
        rt.tape = sv
        if sv is not None:
            cproj = f.c_proj

            def bwd():
                dphi = pw.grad.numpy()
                phi_val = pw.numpy().copy()                 # save phi before re-solve overwrites L0['p']
                s2 = rt.tape; rt.tape = None
                muw, _ = orig_solve(_wx(dphi), tol=1e-12, max_cycles=60)
                rt.tape = s2
                mu = muw.numpy().copy()
                f.rhs.grad.assign(f.rhs.grad.numpy() + mu)
                gc = field_c_vjp(cproj.numpy(), phi_val, mu, geom)
                cproj.grad.assign(cproj.grad.numpy() + gc)
            sv.record_func(backward=bwd, arrays=[b, cproj, pw])
        return pw, inf

    poisson.set_coefficients = traced_set
    poisson.solve = traced_solve

    f64 = wp.float64
    h, dt = geom.h, f.dt
    rho_f = geom.rho_f
    inv_rho_h = f64(1.0 / (rho_f * h))
    cc = f64(dt / (rho_f * h))

    def step_vjp(seed_u, seed_v, seed_w, seed_p):
        wp.copy(f.u, _wx(u_s_)); wp.copy(f.v, _wx(v_s_))
        wp.copy(f.w, _wx(w_s_)); wp.copy(f.p, _wx(p_s_))
        # zero ALL persistent grads — backward += accumulates; stale grads on the
        # many internal arrays (beta/eps/den/us/c_proj…) drift across matvecs and
        # poison params.grad → non-deterministic matvec → Krylov fails.
        for nm in _ARRAYS:
            getattr(f, nm).grad.zero_()
        f.params.grad.zero_()
        f.poisson.levels[0]['p'].grad.zero_()
        tape = wp.Tape()
        with tape:
            wp.launch(_beta_gidaspow, dim=(n, n, n),
                      inputs=[f.eps, f.u, f.v, f.w, f.vp_cx, f.vp_cy, f.vp_cz, f.beta,
                              f64(geom.D), n, f.params], device=DEV)
            wp.launch(_faces_avg_x, dim=(n + 1, n, n), inputs=[f.beta, f.beta_x, n], device=DEV)
            wp.launch(_faces_avg_y, dim=(n, n + 1, n), inputs=[f.beta, f.beta_y, n], device=DEV)
            wp.launch(_faces_avg_z, dim=(n, n, n + 1), inputs=[f.beta, f.beta_z, n], device=DEV)
            wp.launch(_faces_avg_x, dim=(n + 1, n, n), inputs=[f.vp_cx, f.vpf_x, n], device=DEV)
            wp.launch(_faces_avg_y, dim=(n, n + 1, n), inputs=[f.vp_cy, f.vpf_y, n], device=DEV)
            wp.launch(_faces_avg_z, dim=(n, n, n + 1), inputs=[f.vp_cz, f.vpf_z, n], device=DEV)
            wp.launch(_tp_predict_u, dim=(n + 1, n, n),
                      inputs=[f.u, f.v, f.w, f.p, f.us, f64(f.nu), f64(h), f64(dt), inv_rho_h, n], device=DEV)
            wp.launch(_tp_predict_v, dim=(n, n + 1, n),
                      inputs=[f.u, f.v, f.w, f.p, f.vs, f64(f.nu), f64(h), f64(dt), inv_rho_h,
                              f64(-f.g), f64(f.u_s), n], device=DEV)
            wp.launch(_tp_predict_w, dim=(n, n, n + 1),
                      inputs=[f.u, f.v, f.w, f.p, f.ws, f64(f.nu), f64(h), f64(dt), inv_rho_h, n], device=DEV)
            us_d = wp.zeros((n + 1, n, n), dtype=f64, device=DEV, requires_grad=True)
            vs_d = wp.zeros((n, n + 1, n), dtype=f64, device=DEV, requires_grad=True)
            ws_d = wp.zeros((n, n, n + 1), dtype=f64, device=DEV, requires_grad=True)
            wp.launch(k_drag, dim=(n + 1, n, n),
                      inputs=[f.us, us_d, f.beta_x, f.eps_x, f.vpf_x, f.den_x, f64(rho_f), f64(dt)], device=DEV)
            wp.launch(k_drag_v, dim=(n, n + 1, n),
                      inputs=[f.vs, vs_d, f.beta_y, f.eps_y, f.vpf_y, f.den_y, f64(rho_f), f64(dt),
                              f64(f.u_s), n], device=DEV)
            wp.launch(k_drag, dim=(n, n, n + 1),
                      inputs=[f.ws, ws_d, f.beta_z, f.eps_z, f.vpf_z, f.den_z, f64(rho_f), f64(dt)], device=DEV)
            wp.launch(_tp_poisson_coeff, dim=(n, n, n),
                      inputs=[f.eps, f.beta, f.c_proj, f64(rho_f), f64(dt)], device=DEV)
            traced_set(f.c_proj)
            wp.launch(_tp_div_eps, dim=(n, n, n),
                      inputs=[us_d, vs_d, ws_d, f.eps_x, f.eps_y, f.eps_z, f.rhs,
                              f64(rho_f / (h * dt))], device=DEV)
            phi_sol, _ = traced_solve(f.rhs)
            # --- L2b tail: fresh outputs (correct kernels unchanged; phi_sol into "p" slot) ---
            u_out = wp.zeros((n + 1, n, n), dtype=f64, device=DEV, requires_grad=True)
            v_out = wp.zeros((n, n + 1, n), dtype=f64, device=DEV, requires_grad=True)
            w_out = wp.zeros((n, n, n + 1), dtype=f64, device=DEV, requires_grad=True)
            p_out = wp.zeros((n, n, n), dtype=f64, device=DEV, requires_grad=True)
            wp.launch(_tp_correct_u, dim=(n + 1, n, n), inputs=[u_out, us_d, phi_sol, f.den_x, cc, n], device=DEV)
            wp.launch(_tp_correct_v, dim=(n, n + 1, n), inputs=[v_out, vs_d, phi_sol, f.den_y, cc, f64(f.u_s), n], device=DEV)
            wp.launch(_tp_correct_w, dim=(n, n, n + 1), inputs=[w_out, ws_d, phi_sol, f.den_z, cc, n], device=DEV)
            wp.launch(k_accumulate, dim=(n, n, n), inputs=[f.p, phi_sol, p_out], device=DEV)
        tape.backward(grads={u_out: _wx(seed_u), v_out: _wx(seed_v),
                             w_out: _wx(seed_w), p_out: _wx(seed_p)})
        state_grad = (f.u.grad.numpy().copy(), f.v.grad.numpy().copy(),
                      f.w.grad.numpy().copy(), f.p.grad.numpy().copy())
        theta_grad = f.params.grad.numpy()[:2].copy()
        return state_grad, theta_grad

    return step_vjp, excess, info


def _excess_dp(f, geom: Geom = VALIDATED_GEOM):
    prof = f.p.numpy().mean(axis=(0, 2))            # y-profile (inlet j=0, outlet j=n-1 -> 0)
    p_face = 1.5 * prof[0] - 0.5 * prof[1]
    return float(p_face - geom.rho_f * geom.g * geom.L)


def steady_adjoint_grad(t0=150.0, t1=1.75, u_s=U_S, geom: Geom = None, fb=None):
    """dL/d(p0,p1) for L = inlet excess Δp at steady state, by fixed-point adjoint.

    Geometry: pass a ``Geom`` (built via Geom.from_primitives/from_scene), or a
    ``fb`` FluidbedScene (converted internally), or neither for the validated
    bed.  Array sizes, the (I - J^T) state-vector layout and the dL/dx seed all
    follow geom.n, so the adjoint is geometry-general."""
    if geom is None:
        geom = VALIDATED_GEOM if fb is None else Geom.from_scene(fb, u_s=u_s)
    n = geom.n
    offsets = _state_offsets(n)
    nxnz = n * n                                   # cells averaged in p.mean(axis=(0,2))
    step_vjp, excess, info = _make_solver(t0, t1, u_s=u_s, geom=geom)

    # g = -dL/dx ; only the p block is nonzero (excess_dp is a linear readout of p)
    seed_p = np.zeros((n, n, n))
    seed_p[:, 0, :] = -1.5 / nxnz
    seed_p[:, 1, :] = +0.5 / nxnz
    zu = np.zeros((n + 1, n, n)); zv = np.zeros((n, n + 1, n)); zw = np.zeros((n, n, n + 1))
    g = _pack(zu, zv, zw, seed_p)

    def matvec(vflat):
        su, sv, sw, sp = _unpack(vflat, n=n, offsets=offsets)
        (gu, gv, gw, gp), _ = step_vjp(su, sv, sw, sp)       # J^T v
        return vflat - _pack(gu, gv, gw, gp)                 # (I - J^T) v

    lam, hist = bicgstab(matvec, g, tol=1e-9)
    lu, lv, lw, lp = _unpack(lam, n=n, offsets=offsets)
    _, theta_grad = step_vjp(lu, lv, lw, lp)                 # lambda^T d step/d theta
    dL = -theta_grad                                         # dL/dtheta = -lambda^T d step/d theta
    return float(dL[0]), float(dL[1]), excess, info, hist


if __name__ == "__main__":
    import time
    t0 = time.time()
    g0, g1, excess, info, hist = steady_adjoint_grad(150.0, 1.75)
    wall = time.time() - t0
    print(f"[L2c scale] N={N} device={DEV}  state_dim={_O[4]}  wall={wall:.1f}s")
    print(f"steady: steps={info['steps']} res={info['residual']:.2e} excess_dp={excess:.4f}")
    print(f"BiCGStab: {len(hist)} iters, final res={hist[-1]:.2e}")
    print(f"[L2b adjoint] dL/dp0 = {g0:.10e}")
    print(f"[L2b adjoint] dL/dp1 = {g1:.10e}")
    print(f"ADJOINT_L2B dL/dp0={g0:.10e} dL/dp1={g1:.10e}")
    print("  Codex 金标准: dL/dp0=6.597366e-02  dL/dp1=1.830387e+00")
    raise SystemExit(0)
