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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # main simtalks (self-contained)
from simtalks.fluid.two_phase import (                       # noqa: E402
    TwoPhaseFluid3D, _beta_gidaspow, _faces_avg_x, _faces_avg_y, _faces_avg_z,
    _tp_predict_u, _tp_predict_v, _tp_predict_w,
    _tp_poisson_coeff, _tp_div_eps,
    _tp_correct_u, _tp_correct_v, _tp_correct_w)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adjoint_step import (                                  # noqa: E402
    build_eps, field_c_vjp, k_drag, k_drag_v,
    N, L, RHO_F, MU_F, D, U_S, G, H, H3, _ARRAYS)

wp.init()
DEV = os.environ.get("L2_DEVICE", "cpu")    # set L2_DEVICE=cuda for the GPU parity run (L2c)
NXNZ = N * N                       # cells averaged in p.mean(axis=(0,2))

# state flatten layout (n=4: u 80, v 80, w 80, p 64 -> 304)
_SU = (N + 1) * N * N
_SV = N * (N + 1) * N
_SW = N * N * (N + 1)
_SP = N * N * N
_O = [0, _SU, _SU + _SV, _SU + _SV + _SW, _SU + _SV + _SW + _SP]


def _pack(u, v, w, p):
    return np.concatenate([u.ravel(), v.ravel(), w.ravel(), p.ravel()])


def _unpack(x):
    return (x[_O[0]:_O[1]].reshape(N + 1, N, N),
            x[_O[1]:_O[2]].reshape(N, N + 1, N),
            x[_O[2]:_O[3]].reshape(N, N, N + 1),
            x[_O[3]:_O[4]].reshape(N, N, N))


@wp.kernel
def k_accumulate(p_in: wp.array3d(dtype=wp.float64), phi: wp.array3d(dtype=wp.float64),
                 p_out: wp.array3d(dtype=wp.float64)):
    i, j, k = wp.tid()
    p_out[i, j, k] = p_in[i, j, k] + phi[i, j, k]          # out-of-place (not _tp_accumulate)


def _wx(a):
    return wp.array(a, dtype=wp.float64, device=DEV)


def bicgstab(matvec, g, tol=1e-9, maxit=400):
    x = np.zeros_like(g)
    r = g - matvec(x)
    rhat = r.copy()
    rho_o = alpha = omega = 1.0
    p = np.zeros_like(g)
    v = np.zeros_like(g)
    bn = np.linalg.norm(g) + 1e-300
    hist = []
    for _ in range(maxit):
        rho = float(rhat @ r)
        beta = (rho / rho_o) * (alpha / omega)
        rho_o = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        alpha = rho / float(rhat @ v)
        s = r - alpha * v
        if np.linalg.norm(s) / bn < tol:
            x += alpha * p
            hist.append(np.linalg.norm(s) / bn)
            break
        t = matvec(s)
        omega = float(t @ s) / float(t @ t)
        x += alpha * p + omega * s
        r = s - omega * t
        res = np.linalg.norm(r) / bn
        hist.append(res)
        if res < tol:
            break
    return x, hist


def _make_solver(t0, t1, u_s=U_S):
    """Build fluid, march to steady x*, install requires_grad + record_func GMG
    bridge, and return a step_vjp closure + x* + observables."""
    f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=u_s, g=G, device=DEV)
    f.set_porosity(build_eps())
    f.params = wp.array([t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
                        dtype=float, device=DEV, requires_grad=True)
    info = f.run_to_steady(steady_tol=1e-9, max_steps=12000, check_every=50)
    u_s_, v_s_, w_s_, p_s_ = (f.u.numpy().copy(), f.v.numpy().copy(),
                              f.w.numpy().copy(), f.p.numpy().copy())
    excess = _excess_dp(f)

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
                gc = field_c_vjp(cproj.numpy(), phi_val, mu)
                cproj.grad.assign(cproj.grad.numpy() + gc)
            sv.record_func(backward=bwd, arrays=[b, cproj, pw])
        return pw, inf

    poisson.set_coefficients = traced_set
    poisson.solve = traced_solve

    f64 = wp.float64
    n, h, dt = N, H, f.dt
    inv_rho_h = f64(1.0 / (RHO_F * h))
    cc = f64(dt / (RHO_F * h))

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
                              f64(D), n, f.params], device=DEV)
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
                      inputs=[f.us, us_d, f.beta_x, f.eps_x, f.vpf_x, f.den_x, f64(RHO_F), f64(dt)], device=DEV)
            wp.launch(k_drag_v, dim=(n, n + 1, n),
                      inputs=[f.vs, vs_d, f.beta_y, f.eps_y, f.vpf_y, f.den_y, f64(RHO_F), f64(dt),
                              f64(f.u_s), n], device=DEV)
            wp.launch(k_drag, dim=(n, n, n + 1),
                      inputs=[f.ws, ws_d, f.beta_z, f.eps_z, f.vpf_z, f.den_z, f64(RHO_F), f64(dt)], device=DEV)
            wp.launch(_tp_poisson_coeff, dim=(n, n, n),
                      inputs=[f.eps, f.beta, f.c_proj, f64(RHO_F), f64(dt)], device=DEV)
            traced_set(f.c_proj)
            wp.launch(_tp_div_eps, dim=(n, n, n),
                      inputs=[us_d, vs_d, ws_d, f.eps_x, f.eps_y, f.eps_z, f.rhs,
                              f64(RHO_F / (h * dt))], device=DEV)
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


def _excess_dp(f):
    prof = f.p.numpy().mean(axis=(0, 2))            # y-profile (inlet j=0, outlet j=n-1 -> 0)
    p_face = 1.5 * prof[0] - 0.5 * prof[1]
    return float(p_face - RHO_F * G * L)


def steady_adjoint_grad(t0=150.0, t1=1.75, u_s=U_S):
    """dL/d(p0,p1) for L = inlet excess Δp at steady state, by fixed-point adjoint."""
    step_vjp, excess, info = _make_solver(t0, t1, u_s=u_s)

    # g = -dL/dx ; only the p block is nonzero (excess_dp is a linear readout of p)
    seed_p = np.zeros((N, N, N))
    seed_p[:, 0, :] = -1.5 / NXNZ
    seed_p[:, 1, :] = +0.5 / NXNZ
    zu = np.zeros((N + 1, N, N)); zv = np.zeros((N, N + 1, N)); zw = np.zeros((N, N, N + 1))
    g = _pack(zu, zv, zw, seed_p)

    def matvec(vflat):
        su, sv, sw, sp = _unpack(vflat)
        (gu, gv, gw, gp), _ = step_vjp(su, sv, sw, sp)       # J^T v
        return vflat - _pack(gu, gv, gw, gp)                 # (I - J^T) v

    lam, hist = bicgstab(matvec, g, tol=1e-9)
    lu, lv, lw, lp = _unpack(lam)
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
