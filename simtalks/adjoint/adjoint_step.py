"""L2a — mixed adjoint of ONE real TwoPhaseFluid3D.step() (flow baseline).

theta=(params[0]=150, params[1]=1.75) -> _beta_gidaspow -> beta -> two branches
{drag, operator-coeff c_proj} -> GMG solve -> correct -> p.  We let wp.Tape
auto-diff the kernel chain and bridge the iterative GMG solve with record_func
(the converged-point adjoint validated in smoke_record_func.py): set_coefficients
+ solve run with tape paused, and a record_func node maps phi.grad -> {rhs.grad,
c_proj.grad} via A^T mu = phi.grad (A=A^T) + the c_proj field-VJP. The auto chain
then carries c_proj.grad -> beta.grad -> params.grad (double-branch summed
automatically by Warp).

Frozen bed (vp=0), n=4 tiny scene, single step, observable L = sum p^2 h^3.
"""
import os
import sys
from dataclasses import dataclass

import numpy as np
import warp as wp
import warp._src.context as _wpctx

from simtalks.fluid.two_phase import (
    TwoPhaseFluid3D, _beta_gidaspow, _faces_avg_x, _faces_avg_y, _faces_avg_z,
    _tp_predict_u, _tp_predict_v, _tp_predict_w,
    _tp_drag_u, _tp_drag_v, _tp_drag_w,
    _tp_poisson_coeff, _tp_div_eps)

wp.init()
DEV = "cpu"

# frozen-bed scene (case2 constants); L2_SCALE=big → n=16 for the GPU scaling run
RHO_F, MU_F, RHO_P, G = 1000.0, 1.0e-3, 2500.0, 9.81
R, SPC = 5.0e-4, 2.1
ROW, N, LAYERS = {"tiny": (8, 4, 4), "big": (32, 16, 12)}.get(
    os.environ.get("L2_SCALE", "tiny"), (8, 4, 4))
A = SPC * R
L = ROW * A / 0.95
H = L / N
D = 2.0 * R
U_S = 0.025
EPS_BED = 1.0 - (4.0 / 3.0 * np.pi * R**3) / A**3
H_BED = LAYERS * A
H3 = H**3
INV_H2 = 1.0 / H**2

_ARRAYS = ['u', 'v', 'w', 'us', 'vs', 'ws', 'p', 'phi', 'rhs', 'eps', 'beta',
           'eps_x', 'eps_y', 'eps_z', 'beta_x', 'beta_y', 'beta_z',
           'den_x', 'den_y', 'den_z', 'c_proj', 'vp_cx', 'vp_cy', 'vp_cz',
           'vpf_x', 'vpf_y', 'vpf_z']


# --------------------------------------------------------------------------
# geometry container — the single source of truth for the adjoint's array
# sizes, kernel launch dims and the scalars (L, H, D, eps_bed, …) that used
# to be module-level constants baked from the validation bed.  Mirrors the
# derived geometry of TwoPhaseFluid3D / calibration.FluidbedScene so the
# adjoint is correct at ANY (n_cells, rows, layers), not just the L2b bed.
# Build one with Geom.from_primitives(...) or Geom.from_scene(fb); the
# module-level VALIDATED Geom reproduces the historical constants exactly.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Geom:
    n: int                  # cells per axis
    L: float                # column edge length [m]
    rho_f: float
    mu_f: float
    D: float                # particle diameter [m]
    u_s: float              # superficial velocity [m/s]
    g: float
    eps_bed: float          # in-bed porosity
    h_bed: float            # packed-bed height [m]

    @property
    def h(self) -> float:           # cell size
        return self.L / self.n

    @property
    def h3(self) -> float:
        return self.h ** 3

    @property
    def inv_h2(self) -> float:
        return 1.0 / self.h ** 2

    @classmethod
    def from_primitives(cls, *, n, rows, layers, particle_radius=R, spacing=SPC,
                        rho_f=RHO_F, mu_f=MU_F, u_s=U_S, g=G):
        """Derive the full geometry from the bed primitives (same closed form
        as TwoPhaseFluid3D's caller and FluidbedScene)."""
        a = spacing * particle_radius
        L_ = rows * a / 0.95
        return cls(n=int(n), L=L_, rho_f=rho_f, mu_f=mu_f,
                   D=2.0 * particle_radius, u_s=u_s, g=g,
                   eps_bed=1.0 - (4.0 / 3.0 * np.pi * particle_radius ** 3) / a ** 3,
                   h_bed=layers * a)

    @classmethod
    def from_scene(cls, fb, u_s=None):
        """Build from a calibration.FluidbedScene (or any object exposing the
        same derived-geometry properties)."""
        return cls(n=int(fb.n_cells), L=float(fb.height), rho_f=float(fb.rho_f),
                   mu_f=float(fb.mu_f), D=float(fb.diameter),
                   u_s=float(u_s if u_s is not None else U_S), g=float(fb.g),
                   eps_bed=float(fb.eps_bed), h_bed=float(fb.bed_height))


# the validation bed (n=4, rows=8, layers=4) — exactly the historical module
# constants; the default geometry for the back-compatible call paths.
VALIDATED_GEOM = Geom.from_primitives(n=N, rows=ROW, layers=LAYERS,
                                      particle_radius=R, spacing=SPC,
                                      rho_f=RHO_F, mu_f=MU_F, u_s=U_S, g=G)


def build_eps(geom: Geom = VALIDATED_GEOM):
    n, h, h_bed, eps_bed = geom.n, geom.h, geom.h_bed, geom.eps_bed
    eps = np.ones((n, n, n))
    for j in range(n):
        if (j + 0.5) * h < h_bed:
            eps[:, j, :] = eps_bed
    return eps


@wp.kernel
def k_L(p: wp.array3d(dtype=wp.float64), out: wp.array(dtype=wp.float64), h3: wp.float64):
    i, j, k = wp.tid()
    wp.atomic_add(out, 0, p[i, j, k] * p[i, j, k] * h3)


# Non-in-place drag (reads us_in, writes fresh us_out) — the in-place _tp_drag_*
# (us = us*inv_den) corrupts the beta_x adjoint because warp loses us_old.
@wp.kernel
def k_drag(us_in: wp.array3d(dtype=wp.float64), us_out: wp.array3d(dtype=wp.float64),
           beta_f: wp.array3d(dtype=wp.float64), eps_f: wp.array3d(dtype=wp.float64),
           vpf: wp.array3d(dtype=wp.float64), den_out: wp.array3d(dtype=wp.float64),
           rho_f: wp.float64, dt: wp.float64):
    i, j, k = wp.tid()
    kf = beta_f[i, j, k] / (rho_f * eps_f[i, j, k])
    inv_den = wp.float64(1.0) / (wp.float64(1.0) + dt * kf)
    den_out[i, j, k] = inv_den
    us_out[i, j, k] = (us_in[i, j, k] + dt * kf * vpf[i, j, k]) * inv_den


@wp.kernel
def k_drag_v(vs_in: wp.array3d(dtype=wp.float64), vs_out: wp.array3d(dtype=wp.float64),
             beta_f: wp.array3d(dtype=wp.float64), eps_f: wp.array3d(dtype=wp.float64),
             vpf: wp.array3d(dtype=wp.float64), den_out: wp.array3d(dtype=wp.float64),
             rho_f: wp.float64, dt: wp.float64, u_s: wp.float64, n: int):
    i, j, k = wp.tid()
    kf = beta_f[i, j, k] / (rho_f * eps_f[i, j, k])
    inv_den = wp.float64(1.0) / (wp.float64(1.0) + dt * kf)
    den_out[i, j, k] = inv_den
    if j == 0:
        vs_out[i, j, k] = u_s                  # inlet pin (mirrors _tp_drag_v)
        return
    vs_out[i, j, k] = (vs_in[i, j, k] + dt * kf * vpf[i, j, k]) * inv_den


def field_c_vjp(c, p, lam, geom: Geom = VALIDATED_GEOM):
    """dL/dc field = -lam^T (dA/dc) p for the variable-coeff GMG (n=geom.n), the
    transpose of the c->p solve map (same as smoke_record_func).

    The operator is the harmonic-mean-face open-top Laplacian of
    PoissonGMGVar3D: interior faces (ax loops, t=1..n-1) use the harmonic mean
    of the two adjacent cell coefficients, and the j=n outlet face carries the
    Dirichlet coefficient 2*c[:,n-1,:].  Sizes/loops follow geom.n and the
    1/h^2 scale follows geom.inv_h2, so the VJP is geometry-general."""
    n, inv_h2 = geom.n, geom.inv_h2
    gc = np.zeros((n, n, n))
    for ax in range(3):
        for t in range(1, n):
            if ax == 0:
                a, b = c[t - 1, :, :], c[t, :, :]
                pL, pR = p[t - 1, :, :], p[t, :, :]
                lL, lR = lam[t - 1, :, :], lam[t, :, :]
            elif ax == 1:
                a, b = c[:, t - 1, :], c[:, t, :]
                pL, pR = p[:, t - 1, :], p[:, t, :]
                lL, lR = lam[:, t - 1, :], lam[:, t, :]
            else:
                a, b = c[:, :, t - 1], c[:, :, t]
                pL, pR = p[:, :, t - 1], p[:, :, t]
                lL, lR = lam[:, :, t - 1], lam[:, :, t]
            dcf_da = 2.0 * b * b / (a + b) ** 2
            dcf_db = 2.0 * a * a / (a + b) ** 2
            fac = -inv_h2 * (pR - pL) * (lL - lR)
            if ax == 0:
                gc[t - 1, :, :] += fac * dcf_da; gc[t, :, :] += fac * dcf_db
            elif ax == 1:
                gc[:, t - 1, :] += fac * dcf_da; gc[:, t, :] += fac * dcf_db
            else:
                gc[:, :, t - 1] += fac * dcf_da; gc[:, :, t] += fac * dcf_db
    gc[:, n - 1, :] += -lam[:, n - 1, :] * inv_h2 * (-p[:, n - 1, :]) * 2.0
    return gc


def adjoint_grad(t0=150.0, t1=1.75, verify=False):
    if verify:
        wp.config.verify_autograd_array_access = True
    f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=U_S, g=G, device=DEV)
    f.set_porosity(build_eps())
    f.params = wp.array([t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
                        dtype=float, device=DEV, requires_grad=True)
    for nm in _ARRAYS:
        getattr(f, nm).requires_grad = True
    poisson = f.poisson
    poisson.levels[0]['p'].requires_grad = True
    rt = _wpctx.runtime
    orig_set, orig_solve = poisson.set_coefficients, poisson.solve

    def traced_set(c):
        saved = rt.tape; rt.tape = None
        orig_set(c)
        rt.tape = saved

    def traced_solve(b, p0=None, tol=1e-8, max_cycles=20):
        saved = rt.tape; rt.tape = None
        pw, info = orig_solve(b, p0=p0, tol=tol, max_cycles=max_cycles)
        rt.tape = saved
        if saved is not None:
            cproj = f.c_proj

            def bwd():
                dphi = pw.grad.numpy()
                phi_val = pw.numpy().copy()          # SAVE phi: orig_solve below overwrites L0['p']=pw
                sv = rt.tape; rt.tape = None
                muw, _ = orig_solve(wp.array(dphi, dtype=wp.float64, device=DEV),
                                    tol=1e-10, max_cycles=60)
                rt.tape = sv
                mu = muw.numpy().copy()
                if not os.environ.get("L2A_NORHS"):
                    b.grad.assign(b.grad.numpy() + mu)             # dL/drhs
                gc = field_c_vjp(cproj.numpy(), phi_val, mu)       # use SAVED phi, not overwritten pw
                if not os.environ.get("L2A_NOCPROJ"):
                    cproj.grad.assign(cproj.grad.numpy() + gc)     # dL/dc_proj
                if os.environ.get("L2A_DBG"):
                    print(f"[dbg] |mu|={np.abs(mu).max():.3e} |gc(dL/dc_proj)|={np.abs(gc).max():.3e} "
                          f"|c_proj.grad after|={np.abs(cproj.grad.numpy()).max():.3e}")
            saved.record_func(backward=bwd, arrays=[b, cproj, pw])
            pw.mark_write(); b.mark_read(); cproj.mark_read()      # warp access flags (per copy() pattern)
        return pw, info

    poisson.set_coefficients = traced_set
    poisson.solve = traced_solve

    # Replicate step()'s L-PATH launches only (two_phase.py:579-639): the chain
    # params -> beta -> {drag, c_proj} -> rhs -> phi.  SKIP correct/accumulate:
    # they only set the NEXT step's velocity (off the single-step L=sum p^2 path)
    # and are the cross-launch write-after-read source (correct writes u/v/w that
    # predict read).  With them skipped, u/v/w/p are read-only -> clean tape.
    f64 = wp.float64
    n, h, dt = N, H, f.dt
    inv_rho_h = f64(1.0 / (RHO_F * h))
    Lout = wp.zeros(1, dtype=wp.float64, device=DEV, requires_grad=True)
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
        # drag into FRESH outputs (non-in-place) so warp keeps us_old for the adjoint
        us_d = wp.zeros((n + 1, n, n), dtype=wp.float64, device=DEV, requires_grad=True)
        vs_d = wp.zeros((n, n + 1, n), dtype=wp.float64, device=DEV, requires_grad=True)
        ws_d = wp.zeros((n, n, n + 1), dtype=wp.float64, device=DEV, requires_grad=True)
        wp.launch(k_drag, dim=(n + 1, n, n),
                  inputs=[f.us, us_d, f.beta_x, f.eps_x, f.vpf_x, f.den_x, f64(RHO_F), f64(dt)], device=DEV)
        wp.launch(k_drag_v, dim=(n, n + 1, n),
                  inputs=[f.vs, vs_d, f.beta_y, f.eps_y, f.vpf_y, f.den_y, f64(RHO_F), f64(dt),
                          f64(f.u_s), n], device=DEV)
        wp.launch(k_drag, dim=(n, n, n + 1),
                  inputs=[f.ws, ws_d, f.beta_z, f.eps_z, f.vpf_z, f.den_z, f64(RHO_F), f64(dt)], device=DEV)
        wp.launch(_tp_poisson_coeff, dim=(n, n, n),
                  inputs=[f.eps, f.beta, f.c_proj, f64(RHO_F), f64(dt)], device=DEV)
        traced_set(f.c_proj)                                   # paused (off tape)
        wp.launch(_tp_div_eps, dim=(n, n, n),
                  inputs=[us_d, vs_d, ws_d, f.eps_x, f.eps_y, f.eps_z, f.rhs,
                          f64(RHO_F / (h * dt))], device=DEV)
        phi_sol, info = traced_solve(f.rhs)                    # paused + record_func bridge
        wp.copy(f.phi, phi_sol)                                # p_out = p(=0) + phi = phi
        wp.launch(k_L, dim=(n, n, n), inputs=[f.phi, Lout, f64(H3)], device=DEV)
    tape.backward(loss=Lout)
    if os.environ.get("L2A_DBG"):
        print(f"[dbg] after backward: |beta.grad|={np.abs(f.beta.grad.numpy()).max():.3e} "
              f"|c_proj.grad|={np.abs(f.c_proj.grad.numpy()).max():.3e} "
              f"|rhs.grad|={np.abs(f.rhs.grad.numpy()).max():.3e} "
              f"|eps.grad|={np.abs(f.eps.grad.numpy()).max():.3e}")
    g = f.params.grad.numpy()
    return float(g[0]), float(g[1]), float(Lout.numpy()[0]), bool(info["converged"])


def objective_fwd(t0, t1):
    """Own forward objective for an adjoint self-check (full step + f.p, matching
    the observable; independent of Codex's golden)."""
    f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=U_S, g=G, device=DEV)
    f.set_porosity(build_eps())
    f.params = wp.array([t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F],
                        dtype=float, device=DEV)
    f.step()
    p = f.p.numpy()
    return float(np.sum(p * p) * H3)


if __name__ == "__main__":
    import os as _os
    if _os.environ.get("L2A_SELFFD"):
        base = (150.0, 1.75)
        g0, _, _, _ = adjoint_grad(150.0, 1.75)
        for hr in (1e-1, 3e-2, 1e-2):
            hh = hr * 150.0
            fd = (objective_fwd(150.0 + hh, 1.75) - objective_fwd(150.0 - hh, 1.75)) / (2 * hh)
            print(f"[selfFD p0] h_rel={hr:.0e} fd={fd:.6e}  adjoint={g0:.6e}  rel={abs(g0-fd)/abs(fd):.2e}")
        raise SystemExit(0)
    g0, g1, Lval, conv = adjoint_grad(150.0, 1.75)
    print(f"[L2a adjoint] converged={conv}  L={Lval:.6e}")
    print(f"[L2a adjoint] dL/dp0 = {g0:.10e}")
    print(f"[L2a adjoint] dL/dp1 = {g1:.10e}")
    print(f"ADJOINT_L2A dL/dp0={g0:.10e} dL/dp1={g1:.10e}")
    raise SystemExit(0)
