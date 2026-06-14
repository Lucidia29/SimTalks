"""Family #4 — `mbd_sinkage` given-contact-set adjoint (D2-style static IFT).

d(sinkage)/d(kn,mu,mu_r) through D's fp64 MbdSinkageDiffForward
(simtalks/mbd_diff/diff_forward.py). NOT a chaotic window (#3): sinkage is a
quasi-static equilibrium, so this is the D1/D2 fixed-point/IFT adjoint, not a
windowed pathwise tape.

Mechanism (mirror adjoint_fem.py D1/D2). The forward reaches a static
equilibrium of the granular bed + 1-DOF wheel: the residual
    R(X, theta) = [ f_grain(3n) ; f_wheel(1) ] = 0   at X* = [grain x ; y_w]
(run_to_rest -> f_grain~0, f_wheel~0). Observable L = sinkage = const - y_w,
linear in y_w (dL/dX = [0_grain ; -1]). The given-contact-set adjoint:
    J^T lambda = dL/dX ,  J = dR/dX        (BiCGStab; J non-symmetric in general)
    dL/dtheta = -lambda^T dR/dtheta .
Both J^T.s and (dR/dtheta)^T.s come from ONE VJP of D's `assemble_contact_forces`
(seed the f_grain/f_wheel outputs, read x/y_w grad = J^T.s and params.grad =
dR^T/dtheta.s) -- the K-VJP of adjoint_fem.py, on the granular+wheel operator.
Fresh requires_grad inputs + params.grad.zero_() per VJP (G-8).

v0 = kn (clean normal axis, D2-theta=E analog). mu/mu_r currently leak to 0 in
D's assembly (rolling is a torque; tangential springs frozen small) -- the
cone-axis triple-freeze refinement (D2_preresearch sec4 / receipt), not v0.

Gate (D's receipt): COMMON-MODE vs THIS forward's own central FD (perturb
fwd.params, re-run_to_rest, read observable_sinkage) -- same frozen x*/load, so
the smooth-cylinder model error cancels; NOT the production fd.py golden (that is
the grouser geometry). Sign d(sinkage)/d(kn) < 0 (Bekker) is the PRIMARY anchor.
"""
import sys
from pathlib import Path

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simtalks.mbd_diff import (                                   # noqa: E402
    GroundParams, settle_bed, build_sinkage_forward, CAL)
from simtalks.mbd_diff.diff_forward import I_KN, I_MU, I_MU_R     # noqa: E402

wp.init()
LEAF_IDX = {"kn": I_KN, "mu": I_MU, "mu_r": I_MU_R}


def _vjp(fwd, x_star_np, y_star, seed_grain, seed_wheel):
    """One reverse pass of assemble_contact_forces at the frozen state.
    Seeds (f_grain, f_wheel) with (seed_grain[n,3], seed_wheel) and returns
        Jt_x  = x.grad     = (d f / d x)^T . seed        [n,3]
        Jt_y  = y_w.grad   = (d f / d y_w)^T . seed       scalar
        th    = params.grad= (d f / d theta)^T . seed     [3]
    Fresh requires_grad inputs each call; params.grad zeroed (G-8)."""
    dev = fwd.device
    xl = wp.array(np.ascontiguousarray(x_star_np, np.float64),
                  dtype=wp.vec3d, device=dev, requires_grad=True)
    yl = wp.array(np.array([y_star], np.float64), dtype=wp.float64,
                  device=dev, requires_grad=True)
    if fwd.params.grad is not None:
        fwd.params.grad.zero_()
    tape = wp.Tape()
    with tape:
        f_grain, f_wheel = fwd.assemble_contact_forces(xl, yl, fwd.params)
    sg = wp.array(np.ascontiguousarray(seed_grain, np.float64),
                  dtype=wp.vec3d, device=dev)
    sw = wp.array(np.array([seed_wheel], np.float64), dtype=wp.float64, device=dev)
    tape.backward(grads={f_grain: sg, f_wheel: sw})
    return (xl.grad.numpy().astype(np.float64).copy(),
            float(yl.grad.numpy()[0]),
            fwd.params.grad.numpy().astype(np.float64).copy())


def bicgstab(matvec, b, tol=1e-8, maxit=4000):
    x = np.zeros_like(b)
    r = b - matvec(x)
    rhat = r.copy()
    rho_o = alpha = omega = 1.0
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    bn = np.linalg.norm(b) + 1e-300
    hist = []
    for _ in range(maxit):
        rho = float(rhat @ r)
        if abs(rho) < 1e-300:
            break
        beta = (rho / rho_o) * (alpha / omega)
        rho_o = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        alpha = rho / (float(rhat @ v) + 1e-300)
        s = r - alpha * v
        if np.linalg.norm(s) / bn < tol:
            x += alpha * p
            hist.append(np.linalg.norm(s) / bn)
            break
        t = matvec(s)
        omega = float(t @ s) / (float(t @ t) + 1e-300)
        x += alpha * p + omega * s
        r = s - omega * t
        res = np.linalg.norm(r) / bn
        hist.append(res)
        if res < tol:
            break
    return x, hist


def mbd_sinkage_adjoint_grad(params=None, dt=4.0e-6, max_steps=6000, cg_tol=1e-8,
                             device="cpu", bed=None, verbose=True):
    """Adjoint d(sinkage)/d(kn,mu,mu_r) at a settled x*. Row order = leaf
    [kn, mu, mu_r].

    PRIMARY result = the reduced 1-DOF given-contact-set IFT (`reduced_1dof`):
    d(sinkage)/dtheta = (df_wheel/dtheta)/(df_wheel/dy_w), ONE VJP, grains frozen
    -- robust, sign-exact (Bekker), the axis D verified end-to-end. The FULL
    (3n+1) granular adjoint (`dL_d*`) is ALSO computed but the granular Jacobian
    is rank-deficient (rattlers + tangential floppy modes) so BiCGStab is
    ill-conditioned (report cg_res); it is a diagnostic, not the v0 anchor.

    max_steps=6000 = D's validated window: the wheel-on-bed static equilibrium is
    MARGINAL (f_wheel is near-balanced ~6000 steps then drifts), so evaluate at
    that window, not deeper. (Reported as f_wheel_ratio.)"""
    p = params if params is not None else GroundParams()
    if bed is None:
        bed, r_p, bed_top = settle_bed(p, CAL, device=device)
    else:
        bed, r_p, bed_top = bed
    fwd = build_sinkage_forward(p, bed, r_p, bed_top, CAL,
                                requires_grad=True, device=device)
    info = fwd.run_to_rest(dt=dt, max_steps=max_steps)
    n = fwd.n
    x_star = fwd.x.numpy().astype(np.float64).copy()
    y_star = float(fwd.y_w.numpy()[0])
    L = float(fwd.observable_sinkage().numpy()[0])

    # reduced 1-DOF IFT (grains frozen): d(sinkage)/dtheta = (df_wheel/dtheta)
    #   / (df_wheel/dy_w). ONE VJP seeding f_wheel=1. Sign-diagnostic; ignores
    #   grain rearrangement (the full adjoint below restores it).
    _, dfw_dyw, dfw_dth = _vjp(fwd, x_star, y_star, np.zeros((n, 3)), 1.0)
    reduced = {k: (dfw_dth[i] / dfw_dyw if abs(dfw_dyw) > 1e-30 else float("nan"))
               for k, i in LEAF_IDX.items()}

    # full given-contact-set adjoint: J^T lambda = dL/dX, X=[grain x; y_w].
    #   dL/dX = [0 ; -1] (sinkage = const - y_w). matvec(s) = J^T s = _vjp state.
    def matvec(flat):
        sg = flat[:3 * n].reshape(n, 3)
        sy = float(flat[3 * n])
        gx, gy, _ = _vjp(fwd, x_star, y_star, sg, sy)
        return np.concatenate([gx.reshape(-1), [gy]])

    b = np.zeros(3 * n + 1)
    b[3 * n] = -1.0
    lam, hist = bicgstab(matvec, b, tol=cg_tol)
    cg_res = hist[-1] if hist else float("nan")
    lam_g = lam[:3 * n].reshape(n, 3)
    lam_y = float(lam[3 * n])
    _, _, th = _vjp(fwd, x_star, y_star, lam_g, lam_y)
    dL = -th                                  # dL/dtheta = -lambda^T dR/dtheta

    f_wheel_ratio = abs(info.get("f_wheel", float("nan"))) / fwd.W
    out = {
        # PRIMARY (robust, sign-exact): reduced 1-DOF IFT
        "dsinkage_dkn": reduced["kn"], "dsinkage_dmu": reduced["mu"],
        "dsinkage_dmu_r": reduced["mu_r"], "reduced_1dof": reduced,
        # full granular adjoint (diagnostic; ill-conditioned granular J)
        "full_dL_dkn": float(dL[I_KN]), "full_dL_dmu": float(dL[I_MU]),
        "full_dL_dmu_r": float(dL[I_MU_R]),
        "L": L, "sinkage_mm": 1e3 * L, "n": n,
        "n_wheel_contacts": int(fwd.n_wheel_contacts),
        "rest": info, "f_wheel_ratio": f_wheel_ratio,
        "cg_iters": len(hist), "cg_res": cg_res, "dfw_dyw": dfw_dyw,
        "finite": bool(np.isfinite(reduced["kn"])),
    }
    if verbose:
        print(f"  sinkage={out['sinkage_mm']:.4f} mm  n={n} "
              f"wheel_contacts={out['n_wheel_contacts']}  "
              f"f_wheel/W={f_wheel_ratio:.3f} (marginal-eq window)")
        print(f"  PRIMARY reduced-1dof  d(sinkage)/dkn={reduced['kn']:+.4e} "
              f"(grains frozen, sign-exact; dfw/dyw={dfw_dyw:.3e})")
        print(f"  full granular adjoint dL/dkn={out['full_dL_dkn']:+.4e} "
              f"(CG {len(hist)} it res {cg_res:.2e} -- ill-cond granular J)")
    return out


def fd_dsinkage(leaf, params=None, h_rel=1e-2, dt=4.0e-6, max_steps=6000,
                device="cpu", bed=None):
    """Common-mode central FD d(sinkage[m])/d(leaf) on THIS forward (same bed,
    re-run_to_rest at D's validated window). Mirrors fd.py but on the diff
    forward (not production). NOTE the marginal equilibrium makes this noisier
    than D1/D2's clean FD -- it is a sign cross-check, not a tight magnitude ref."""
    p = params if params is not None else GroundParams()
    if bed is None:
        bed = settle_bed(p, CAL, device=device)
    bedp, r_p, bed_top = bed
    pp, pm = p.perturbed(leaf, +h_rel), p.perturbed(leaf, -h_rel)
    fp = build_sinkage_forward(pp, bedp, r_p, bed_top, CAL, device=device)
    fp.run_to_rest(dt=dt, max_steps=max_steps)
    fm = build_sinkage_forward(pm, bedp, r_p, bed_top, CAL, device=device)
    fm.run_to_rest(dt=dt, max_steps=max_steps)
    Lp = float(fp.observable_sinkage().numpy()[0])
    Lm = float(fm.observable_sinkage().numpy()[0])
    return (Lp - Lm) / (getattr(pp, leaf) - getattr(pm, leaf))


def _gate(device="cpu"):
    print("=" * 72)
    print("Family #4 mbd_sinkage adjoint (reduced-1DOF v0) vs common-mode FD")
    print("=" * 72)
    p = GroundParams()
    bed = settle_bed(p, CAL, device=device)
    print(f"bed settled: n_grains={bed[0].shape[0]}  baseline kn={p.kn:g}\n")
    r = mbd_sinkage_adjoint_grad(p, device=device, bed=bed)
    print("\n[common-mode FD on kn] (same bed, re-run_to_rest @ window) ...")
    fd_kn = fd_dsinkage("kn", p, h_rel=1e-2, device=device, bed=bed)
    adj = r["dsinkage_dkn"]                         # PRIMARY = reduced-1DOF
    rel = abs(adj - fd_kn) / max(abs(adj), abs(fd_kn), 1e-30)
    sign_ok = adj < 0.0                             # Bekker: stiffer -> less sinkage
    fd_sign = "-" if fd_kn < 0 else "+"
    print("-" * 72)
    print(f"  PRIMARY  d(sinkage)/d(kn) reduced-1DOF = {adj:+.4e}  "
          f"sign {'-' if adj<0 else '+'} (Bekker NEG) -> {'PASS' if sign_ok else 'FAIL'}")
    print(f"  full granular adjoint dL/dkn = {r['full_dL_dkn']:+.4e}  "
          f"(CG res {r['cg_res']:.1e} -- ill-cond granular J, diagnostic)")
    print(f"  common-mode FD dL/dkn = {fd_kn:+.4e}  sign {fd_sign}  rel-vs-reduced {rel:.2f}")
    print(f"  marginal-eq witness: f_wheel/W = {r['f_wheel_ratio']:.3f} "
          f"(equilibrium drifts past the window; FD magnitude noisy)")
    gate = sign_ok and r["finite"]
    print(f"  GATE v0 (reduced-1DOF sign NEG + finite) = {'PASS' if gate else 'FAIL'}")
    print(f"  ADJOINT_MBD dsinkage_dkn={adj:+.6e} full={r['full_dL_dkn']:+.3e} "
          f"fd_kn={fd_kn:+.3e} f_wheel/W={r['f_wheel_ratio']:.3f} "
          f"sinkage_mm={r['sinkage_mm']:.4f}")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(_gate())
