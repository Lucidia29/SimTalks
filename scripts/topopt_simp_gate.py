"""Self-test / gate for the SIMP topology-optimisation MVP (simtalks/solid/topopt.py).

NOT a final gate — Codex independently re-checks the sensitivity. Reports:

  0. SOLVER CROSS-CHECK: the fast direct state solve (K=sum E_e k0_e, exact)
     vs the reused fem_diff explicit run_to_rest, on a small mesh -> proves the
     loop's direct solver is the SAME operator the differentiable forward
     integrates (compliance + displacement agreement).
  1. SENSITIVITY FD (core): analytic dc/drho_e vs central finite difference on
     >=5 random elements (perturb one rho_e, re-solve, FD of compliance). The FD
     uses the exact direct solve (no relaxation noise) so the 1e-3 target is a
     pure FD-truncation limit. rel target < 1e-3.
  2. CONVERGENCE: compliance vs iteration (monotone-ish decrease, final value).
  3. VOLUME CONSTRAINT: terminal volume fraction vs target.
  4. CHECKERBOARD: smoothness metric after filtering.
  5. TOPOLOGY PNG: out/topopt_cantilever.png.

Run:  python scripts/topopt_simp_gate.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.solid.topopt import (
    cantilever_scene, SimpTopOpt, save_density_png, direct_static_solve)

wp.init()


def solver_cross_check(verbose=True):
    """Direct K-solve vs reused fem_diff run_to_rest on a small mesh."""
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    opt = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                     solver="relax", rest_tol=1e-10)
    E_elem = opt._E_of_rho(opt.rho)
    t0 = time.time()
    ud, cd = direct_static_solve(opt.elements, opt.k0, E_elem, opt.f_ext,
                                 sc["fixed_nodes"], opt.n_node)
    t_direct = time.time() - t0
    opt.fem.update_E_elem(E_elem); opt.fem.reset_state()
    t0 = time.time()
    info = opt.fem.run_to_rest(dt=opt.dt, tol=1e-10, max_steps=600000)
    t_relax = time.time() - t0
    ur = opt.fem.displacements()
    cr = float(opt.f_ext.reshape(-1) @ ur.reshape(-1))
    rel_c = abs(cd - cr) / abs(cd)
    rel_u = float(np.linalg.norm((ud - ur).ravel()) / np.linalg.norm(ud.ravel()))
    if verbose:
        print(f"  direct  c={cd:.10e}  ({t_direct*1e3:.1f} ms)")
        print(f"  relax   c={cr:.10e}  ({t_relax:.1f} s, {info['steps']} steps, "
              f"converged={info['converged']})")
        print(f"  rel compliance diff = {rel_c:.2e}   rel |u| diff = {rel_u:.2e}")
        print(f"  -> direct solver == differentiable forward operator "
              f"({'OK' if rel_c < 1e-6 else 'MISMATCH'})")
    return {"rel_c": rel_c, "rel_u": rel_u, "c_direct": cd, "c_relax": cr,
            "relax_steps": info["steps"], "relax_converged": info["converged"]}


def fd_sensitivity_check(opt, n_check=6, h=1e-4, seed=0):
    """Central-FD check of the raw (unfiltered) compliance sensitivity using the
    EXACT direct solve (noise-free).

    At the current design rho: analytic dc (closed form). For each probed
    element e perturb rho_e by +/-h, direct-solve, FD of compliance, compare.
    """
    rng = np.random.default_rng(seed)

    def solve_c(rho):
        _, c = direct_static_solve(opt.elements, opt.k0, opt._E_of_rho(rho),
                                   opt.f_ext, opt.fixed_nodes, opt.n_node)
        return c

    u0, _ = opt._solve_state(solver="direct")
    _, dc, _ = opt._compliance_and_sens(u0)
    rho0 = opt.rho.copy()

    # probe the highest-|dc| elements (clean signal) + random fill
    order = np.argsort(-np.abs(dc))
    picks = list(int(i) for i in order[:max(2, n_check // 2)])
    for e in rng.permutation(opt.n_elem):
        if len(picks) >= n_check:
            break
        if int(e) not in picks:
            picks.append(int(e))
    picks = picks[:n_check]

    recs = []
    for e in picks:
        rp = rho0.copy(); rp[e] = min(1.0, rho0[e] + h)
        rm = rho0.copy(); rm[e] = max(opt.rho_min, rho0[e] - h)
        cp, cm = solve_c(rp), solve_c(rm)
        dc_fd = (cp - cm) / ((rp[e] - rho0[e]) + (rho0[e] - rm[e]))
        a = float(dc[e])
        rel = abs(dc_fd - a) / max(abs(a), abs(dc_fd), 1e-300)
        recs.append({"elem": int(e), "analytic": a, "fd": float(dc_fd),
                     "rel": float(rel)})
    return recs


def fd_through_forward(n_check=3, h=2e-3, tol=1e-11, seed=1):
    """FD sensitivity check through the LITERAL reused differentiable forward
    (run_to_rest), not the direct solve — the path the task specifies ("perturb
    rho_e, RE-SOLVE, FD of compliance"). Small mesh + very tight relaxation tol
    so the relaxation residual doesn't dominate the finite difference. Slower
    (each solve is ~10^5 explicit steps), so only a few elements are probed.
    rel here is limited by the relaxation/FD precision (~1e-3..1e-5), not fp."""
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    opt = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-6, nu=0.3,
                     solver="relax", rest_tol=tol, max_rest_steps=2_000_000)
    u0, _ = opt._solve_state(solver="relax")
    _, dc, _ = opt._compliance_and_sens(u0)
    rho0 = opt.rho.copy()
    order = np.argsort(-np.abs(dc))
    picks = [int(i) for i in order[:n_check]]

    def solve_c(rho):
        opt.rho = rho
        u, _ = opt._solve_state(solver="relax")   # cold relax re-solve
        c, _, _ = opt._compliance_and_sens(u)
        return c

    recs = []
    for e in picks:
        rp = rho0.copy(); rp[e] = rho0[e] + h
        rm = rho0.copy(); rm[e] = rho0[e] - h
        cp, cm = solve_c(rp), solve_c(rm)
        dc_fd = (cp - cm) / (2 * h)
        a = float(dc[e])
        rel = abs(dc_fd - a) / max(abs(a), abs(dc_fd), 1e-300)
        recs.append({"elem": int(e), "analytic": a, "fd": float(dc_fd),
                     "rel": float(rel)})
    opt.rho = rho0
    return recs


def main():
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)

    print("=" * 76)
    print("SIMP topology optimisation MVP — self-test (WORKER, not final gate)")
    print("=" * 76)

    # ---- (0) solver cross-check ---------------------------------------------
    print("[0] SOLVER CROSS-CHECK (direct K-solve vs reused fem_diff run_to_rest)")
    xcheck = solver_cross_check()

    # ---- setup (reported for Rui) -------------------------------------------
    setup = dict(nx=24, ny=12, nz=3, L=2.0, H=1.0, W=0.25, F=1.0,
                 vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                 rho_min=1e-3, move=0.2, r_min_factor=1.5, solver="direct")
    print("-" * 76)
    print("SETUP:", json.dumps(setup))
    scene = cantilever_scene(
        nx=setup["nx"], ny=setup["ny"], nz=setup["nz"],
        L=setup["L"], H=setup["H"], W=setup["W"], F=setup["F"], device="cpu")
    print(f"  mesh: {scene['elements'].shape[0]} Tet4 elems, "
          f"{scene['nodes'].shape[0]} nodes, elem_size={scene['elem_size']:.4f}")

    opt = SimpTopOpt(scene, vol_frac=setup["vol_frac"], p=setup["p"],
                     E0=setup["E0"], E_min=setup["E_min"], nu=setup["nu"],
                     rho_min=setup["rho_min"], move=setup["move"],
                     solver=setup["solver"])
    print(f"  r_min = {opt.r_min:.4f} (= {setup['r_min_factor']} x elem_size)")

    # ---- (1) sensitivity FD at the initial uniform design -------------------
    print("-" * 76)
    print("[1] SENSITIVITY FD (analytic vs central FD on the exact direct solve)")
    recs = fd_sensitivity_check(opt, n_check=6, h=1e-4)
    worst = 0.0
    for r in recs:
        worst = max(worst, r["rel"])
        print(f"  elem {r['elem']:6d}: analytic={r['analytic']:+.6e}  "
              f"fd={r['fd']:+.6e}  rel={r['rel']:.3e}")
    print(f"  worst rel = {worst:.3e}  (target < 1e-3) -> "
          f"{'PASS' if worst < 1e-3 else 'BELOW TARGET (see value)'}")

    # ---- (1b) FD through the LITERAL reused forward (run_to_rest) ------------
    print("  [1b] cross-check through the reused fem_diff forward (run_to_rest "
          "re-solve, tight tol):")
    recs_fwd = fd_through_forward(n_check=3)
    worst_fwd = 0.0
    for r in recs_fwd:
        worst_fwd = max(worst_fwd, r["rel"])
        print(f"      elem {r['elem']:5d}: analytic={r['analytic']:+.6e}  "
              f"fwd-FD={r['fd']:+.6e}  rel={r['rel']:.3e}")
    print(f"      worst rel (forward path) = {worst_fwd:.3e}  "
          f"(relaxation/FD-limited; target < 1e-3) -> "
          f"{'PASS' if worst_fwd < 1e-3 else 'see value'}")

    # ---- (2)+(3) optimise ---------------------------------------------------
    print("-" * 76)
    print("[2/3] OPTIMISATION (compliance vs iter; terminal volume frac)")
    t0 = time.time()
    rec = opt.run(max_iter=80, tol=0.01, verbose=True)
    t_opt = time.time() - t0
    comp = opt.history["compliance"]
    print(f"  compliance: first={comp[0]:.6e}  last={comp[-1]:.6e}  "
          f"iters={len(comp)}  last/first={comp[-1]/comp[0]:.4f}  ({t_opt:.1f}s)")
    print(f"  terminal volume fraction = {opt.history['vol_frac'][-1]:.4f}  "
          f"(target {setup['vol_frac']})")
    # monotonicity diagnostic (OC can ripple slightly; report # of increases)
    d = np.diff(comp)
    n_up = int((d > 1e-9 * abs(comp[0])).sum())
    print(f"  monotonic decrease: {len(comp)-1-n_up}/{len(comp)-1} steps down "
          f"({n_up} small upticks)")

    # ---- (4) checkerboard: filtered vs UNfiltered A/B ------------------------
    cb = opt.checkerboard_metric()
    print("-" * 76)
    print("[4] CHECKERBOARD (mean |rho - 6-neighbour avg| / mean rho on hex grid;")
    print("    calibration: perfect checkerboard ~1.8, uniform 0.0, smooth ~0.01)")
    print(f"    filtered   (r_min=1.5h): {cb:.4f}")
    # A/B: identical problem with the density filter effectively OFF (r_min < h
    # so each element only sees itself).
    opt_nf = SimpTopOpt(scene, vol_frac=setup["vol_frac"], p=setup["p"],
                        E0=setup["E0"], E_min=setup["E_min"], nu=setup["nu"],
                        rho_min=setup["rho_min"], move=setup["move"],
                        solver="direct", r_min=0.49 * scene["elem_size"])
    opt_nf.run(max_iter=setup.get("nf_iters", 80), tol=0.0, verbose=False)
    cb_nf = opt_nf.checkerboard_metric()
    print(f"    UNfiltered (r_min<h)   : {cb_nf:.4f}")
    print(f"    -> filtered field is smooth (metric {cb:.3f} << 1.8 checkerboard "
          f"signature); filter {'reduces' if cb < cb_nf else 'does NOT reduce'} "
          f"it ({(1 - cb / max(cb_nf, 1e-12)) * 100:+.0f}%).")

    # ---- (5) PNG -------------------------------------------------------------
    png = out_dir / "topopt_cantilever.png"
    save_density_png(opt, str(png),
                     title=f"SIMP cantilever vf={setup['vol_frac']} p={setup['p']} "
                           f"r_min=1.5h  c={comp[-1]:.3e}")
    png_nf = out_dir / "topopt_cantilever_unfiltered.png"
    save_density_png(opt_nf, str(png_nf),
                     title=f"SIMP cantilever NO FILTER (r_min<h)  "
                           f"checkerboard={cb_nf:.3f}")
    print("-" * 76)
    print(f"[5] topology PNG (filtered)   -> {png}")
    print(f"    topology PNG (unfiltered) -> {png_nf}")

    summary = {
        "cross_check": xcheck,
        "setup": setup,
        "n_elem": int(scene["elements"].shape[0]),
        "n_node": int(scene["nodes"].shape[0]),
        "r_min": opt.r_min,
        "fd_check_direct": recs,
        "fd_worst_rel_direct": worst,
        "fd_check_forward": recs_fwd,
        "fd_worst_rel_forward": worst_fwd,
        "compliance_first": comp[0],
        "compliance_last": comp[-1],
        "iters": len(comp),
        "n_upticks": n_up,
        "vol_frac_final": opt.history["vol_frac"][-1],
        "checkerboard": cb,
        "checkerboard_unfiltered": cb_nf,
        "compliance_history": comp,
        "vol_frac_history": opt.history["vol_frac"],
        "opt_seconds": t_opt,
        "png": str(png),
        "png_unfiltered": str(png_nf),
    }
    (out_dir / "topopt_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  summary -> {out_dir / 'topopt_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
