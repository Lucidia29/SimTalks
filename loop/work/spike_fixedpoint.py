"""L2b-spike — is the steady-state map step() a contraction?

The fixed-point adjoint solves (I - J^T) lambda = g with J = d step/d x. That
linear system is well-conditioned (CG/GMRES converges) iff the spectral radius
rho(J) < 1, i.e. step() contracts toward the steady state. This spike estimates
rho(J) on the velocity subsystem (u,v,w) at the converged x* via power iteration
with a forward-FD JVP (no tape needed — this only decides the route):

  rho(J) < 1  -> fixed-point adjoint is well-posed   -> L2b uses it
  rho(J) >= 1 -> (I - J^T) ill-posed/singular        -> L2b needs checkpointing

p is held at p* during the JVP (the velocity subsystem governs contraction; the
accumulated-pressure mode p'=p+phi is marginal by construction and handled
separately in L2b).
"""
import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adjoint_step import (TwoPhaseFluid3D, build_eps, N, L, RHO_F, MU_F, D, U_S, G)  # noqa: E402

wp.init()
DEV = "cpu"


def _norm3(a, b, c):
    return float(np.sqrt((a * a).sum() + (b * b).sum() + (c * c).sum()))


def run(steady_tol=1e-9, max_steps=8000, eps=1e-7, iters=40):
    f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=U_S, g=G, device=DEV)
    f.set_porosity(build_eps())
    info = f.run_to_steady(steady_tol=steady_tol, max_steps=max_steps, check_every=50)
    us, vs, ws, ps = (f.u.numpy().copy(), f.v.numpy().copy(),
                      f.w.numpy().copy(), f.p.numpy().copy())

    def set_state(du, dv, dw):
        wp.copy(f.u, wp.array(us + du, dtype=wp.float64, device=DEV))
        wp.copy(f.v, wp.array(vs + dv, dtype=wp.float64, device=DEV))
        wp.copy(f.w, wp.array(ws + dw, dtype=wp.float64, device=DEV))
        wp.copy(f.p, wp.array(ps, dtype=wp.float64, device=DEV))   # p held at p*

    def step_read():
        f.step(p_tol=1e-12, p_max_cycles=60)                       # tight: clean JVP
        return f.u.numpy().copy(), f.v.numpy().copy(), f.w.numpy().copy()

    z = np.zeros_like
    set_state(z(us), z(vs), z(ws))
    u0, v0, w0 = step_read()                                       # step(x*) baseline

    rng = np.random.default_rng(0)
    du, dv, dw = (rng.standard_normal(us.shape), rng.standard_normal(vs.shape),
                  rng.standard_normal(ws.shape))
    rho = 0.0
    hist = []
    for it in range(iters):
        nrm = _norm3(du, dv, dw)
        du, dv, dw = du / nrm, dv / nrm, dw / nrm
        set_state(eps * du, eps * dv, eps * dw)
        u1, v1, w1 = step_read()
        Jdu, Jdv, Jdw = (u1 - u0) / eps, (v1 - v0) / eps, (w1 - w0) / eps
        rho = _norm3(Jdu, Jdv, Jdw)          # ||J delta|| / ||delta|| (delta normalized)
        hist.append(rho)
        du, dv, dw = Jdu, Jdv, Jdw
    return rho, hist, info


def _norm4(a, b, c, d):
    return float(np.sqrt((a * a).sum() + (b * b).sum() + (c * c).sum() + (d * d).sum()))


def run_full(steady_tol=1e-9, max_steps=8000, eps=1e-7, iters=60):
    """Full-state power iteration over x=(u,v,w,p) — the p-accumulation mode
    (p'=p+phi, ∂p'/∂p ⊇ I) could push an eigenvalue to ~1 and make (I-J^T)
    near-singular. top_open p=0 outlet may pin it; this measures rho(J_full)."""
    f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=U_S, g=G, device=DEV)
    f.set_porosity(build_eps())
    info = f.run_to_steady(steady_tol=steady_tol, max_steps=max_steps, check_every=50)
    us, vs, ws, ps = (f.u.numpy().copy(), f.v.numpy().copy(),
                      f.w.numpy().copy(), f.p.numpy().copy())

    def set_state(du, dv, dw, dp):
        wp.copy(f.u, wp.array(us + du, dtype=wp.float64, device=DEV))
        wp.copy(f.v, wp.array(vs + dv, dtype=wp.float64, device=DEV))
        wp.copy(f.w, wp.array(ws + dw, dtype=wp.float64, device=DEV))
        wp.copy(f.p, wp.array(ps + dp, dtype=wp.float64, device=DEV))   # p NOT frozen

    def step_read():
        f.step(p_tol=1e-12, p_max_cycles=60)
        return (f.u.numpy().copy(), f.v.numpy().copy(),
                f.w.numpy().copy(), f.p.numpy().copy())

    z = np.zeros_like
    set_state(z(us), z(vs), z(ws), z(ps))
    u0, v0, w0, p0 = step_read()                                        # step(x*) baseline

    rng = np.random.default_rng(0)
    du, dv, dw, dp = (rng.standard_normal(us.shape), rng.standard_normal(vs.shape),
                      rng.standard_normal(ws.shape), rng.standard_normal(ps.shape))
    rho, hist = 0.0, []
    for it in range(iters):
        nrm = _norm4(du, dv, dw, dp)
        du, dv, dw, dp = du / nrm, dv / nrm, dw / nrm, dp / nrm
        set_state(eps * du, eps * dv, eps * dw, eps * dp)
        u1, v1, w1, p1 = step_read()
        Jdu, Jdv, Jdw, Jdp = ((u1 - u0) / eps, (v1 - v0) / eps,
                              (w1 - w0) / eps, (p1 - p0) / eps)
        rho = _norm4(Jdu, Jdv, Jdw, Jdp)
        hist.append(rho)
        du, dv, dw, dp = Jdu, Jdv, Jdw, Jdp
    return rho, hist, info


if __name__ == "__main__":
    rho, hist, info = run()
    print(f"[velocity] steady steps={info['steps']} res={info['residual']:.2e}")
    print("[velocity] rho tail:", "  ".join(f"{r:.5f}" for r in hist[-5:]))
    print(f"SPIKE rho(J_velocity) = {rho:.6f}")

    rho_f, hist_f, info_f = run_full()
    print(f"[full x=(u,v,w,p)] steady steps={info_f['steps']} res={info_f['residual']:.2e}")
    print("[full] rho tail:", "  ".join(f"{r:.5f}" for r in hist_f[-5:]))
    verdict = ("FULL CONTRACTION (rho<1) → 完整 304 维不动点伴随良态，L2b 走完整 state"
               if rho_f < 1.0 + 1e-6 else
               "p 方向近奇异 (rho>=1) → 退 velocity-only(240) + p* 单独贡献")
    print(f"SPIKE rho(J_full) = {rho_f:.6f}  →  {verdict}")
    raise SystemExit(0)
