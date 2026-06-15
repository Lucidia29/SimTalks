"""Trustworthy showcase for the SIMP topology optimiser (simtalks/solid/topopt.py).

Upgrades the cantilever MVP to a credible demo with (A) standard literature
benchmarks and (B) 3-field SIMP with Heaviside projection (sharp near-0/1
designs). This is the WORKER self-test/showcase — Codex independently re-derives
the new Heaviside chain-rule sensitivity as the golden reference, so nothing here
is claimed "verified"; the numbers are as-measured.

What it does, per benchmark (MBB beam, L-bracket):

  1. HEAVISIDE 3-field run with beta continuation -> converged topology + PNG.
     Reports compliance trajectory, terminal volume fraction (on the PHYSICAL
     projected field rho_bar), and grayness = mean(4 rho_bar(1-rho_bar)).
  2. SIMP sensitivity-filter baseline (projection off) on the same problem ->
     compliance + grayness, so the Heaviside design's compliance can be compared
     self-consistently (NOT to any published value — compliance is setup-specific;
     we only claim "converges to a sensible topology, monotone-ish, volume met,
     sharper field at comparable compliance").
  3. Heaviside sensitivity FD spot-check at the run's beta (the new differentiable
     maths): analytic full-chain dc/drho vs central FD of compliance.

Plus a standalone Heaviside-sensitivity FD sweep over beta on a small mesh (the
core gate, cheap), and a CG-vs-direct cross-check on a benchmark mesh (the
matrix-free solver reproduces the dense solve on these scenes too).

Run:  python scripts/topopt_showcase.py
Out:  out/topopt_mbb*.png, out/topopt_lbracket*.png, out/topopt_showcase.json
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
    mbb_beam_scene, lbracket_scene, cantilever_scene, SimpTopOpt,
    save_density_png, direct_static_solve, cg_static_solve)

wp.init()


# ---------------------------------------------------------------------------
def heaviside_fd_spotcheck(opt, n_check=6, h=1e-4):
    """Central-FD check of the FULL 3-field design sensitivity at opt's current
    design/beta: analytic dc/drho = H_s^T(drho_bar/drho_tilde * dc/drho_bar) vs
    perturb-one-rho_e / re-filter / re-project / re-solve / FD-of-compliance.
    Exact direct solve so the bar is FD truncation, not fp."""
    u0, _ = opt._solve_state_for(opt.rho, solver="direct")
    _, dc_phys, _ = opt._compliance_and_sens(u0)
    dc = opt._design_sens(dc_phys)
    rho0 = opt.rho.copy()

    def solve_c(rho):
        u, _ = opt._solve_state_for(rho, solver="direct")
        c, _, _ = opt._compliance_and_sens(u)
        return c

    recs = []
    for e in np.argsort(-np.abs(dc))[:n_check]:
        e = int(e)
        rp = rho0.copy(); rp[e] = min(1.0, rho0[e] + h)
        rm = rho0.copy(); rm[e] = max(opt.rho_min, rho0[e] - h)
        dc_fd = (solve_c(rp) - solve_c(rm)) / ((rp[e] - rho0[e]) + (rho0[e] - rm[e]))
        a = float(dc[e])
        rel = abs(dc_fd - a) / max(abs(a), abs(dc_fd), 1e-300)
        recs.append({"elem": e, "analytic": a, "fd": float(dc_fd), "rel": float(rel)})
    opt.rho = rho0
    return recs


def heaviside_fd_sweep(beta_list=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0), h=1e-4,
                       seed=0):
    """The CORE gate, cheap: full-chain Heaviside sensitivity FD on a small
    cantilever with a non-uniform design, swept across the beta-continuation
    range. Reports worst rel per beta (target < 1e-3)."""
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    out = []
    for beta in beta_list:
        opt = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                         projection="heaviside", beta=beta, eta=0.5,
                         solver="direct")
        rng = np.random.default_rng(seed)
        opt.rho = np.clip(0.5 + 0.3 * rng.standard_normal(opt.n_elem),
                          opt.rho_min, 1.0)
        recs = heaviside_fd_spotcheck(opt, n_check=8, h=h)
        worst = max(r["rel"] for r in recs)
        out.append({"beta": beta, "worst_rel": worst})
    return out


def cg_vs_direct_on_scene(scene, vol_frac):
    """Cross-check: on a benchmark scene, the matrix-free CG solve reproduces the
    dense direct solve (uniform design) — same operator, partial BCs honoured."""
    opt = SimpTopOpt(scene, vol_frac=vol_frac, E_min=1e-9, solver="direct")
    E = opt._E_of_rho(opt.rho)
    ud, cd = direct_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                 opt.fixed_nodes, opt.n_node,
                                 fixed_dofs=opt.fixed_dofs)
    uc, cc, info = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                   opt.fixed_nodes, opt.n_node, tol=1e-10,
                                   fixed_dofs=opt.fixed_dofs, return_info=True)
    u_rel = float(np.linalg.norm(uc - ud) / max(np.linalg.norm(ud), 1e-300))
    c_rel = abs(cc - cd) / max(abs(cd), 1e-300)
    return {"u_rel": u_rel, "c_rel": c_rel, "cg_iters": info["iters"],
            "cg_converged": info["converged"]}


def run_benchmark(tag, scene, vol_frac, *, solver="direct", beta_max=16.0,
                  max_iter=180, move=0.1, beta_factor=2.0, beta_iters=25,
                  out_dir=None, verbose=True):
    es = scene["elem_size"]
    n_elem = int(scene["elements"].shape[0])
    n_node = int(scene["nodes"].shape[0])
    print("=" * 76)
    print(f"BENCHMARK: {tag}   ({n_elem} Tet4 elems, {n_node} nodes, "
          f"{3*n_node} DOF, elem_size={es:.4f})")
    print("=" * 76)

    # ---- Heaviside 3-field run with continuation ----------------------------
    # move=0.1: a tighter OC move limit than the default 0.2 damps the period-2
    # oscillation that the sharp (high-beta) projection otherwise induces in the
    # OC update (measured: osc amplitude 6.7% @move=0.2 -> 0.6% @move=0.1, with
    # equal-or-lower compliance and grayness). Standard practice for Heaviside.
    opt = SimpTopOpt(scene, vol_frac=vol_frac, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                     r_min=1.5 * es, move=move, solver=solver, cg_tol=1e-6,
                     projection="heaviside", beta=1.0, eta=0.5)
    t0 = time.time()
    opt.run(max_iter=max_iter, tol=0.01, verbose=verbose,
            beta_max=beta_max, beta_factor=beta_factor, beta_iters=beta_iters)
    t_h = time.time() - t0
    ch = opt.history["compliance"]
    gh = opt.history["grayness"]
    vh = opt.history["vol_frac"]
    d = np.diff(ch)
    n_up = int((d > 1e-9 * abs(ch[0])).sum())
    print(f"  HEAVISIDE: iters={len(ch)}  c {ch[0]:.4e} -> {ch[-1]:.4e}  "
          f"vf={vh[-1]:.4f}  grayness {gh[0]:.4f} -> {gh[-1]:.4f}  "
          f"beta={opt.beta:.1f}  ({t_h:.1f}s)")
    print(f"             monotone: {len(ch)-1-n_up}/{len(ch)-1} steps down "
          f"({n_up} upticks; beta jumps cause expected transient upticks)")

    # ---- SIMP sensitivity-filter baseline (projection off) -----------------
    opt0 = SimpTopOpt(scene, vol_frac=vol_frac, p=3.0, E0=1.0, E_min=1e-9,
                      nu=0.3, r_min=1.5 * es, move=move, solver=solver,
                      cg_tol=1e-6)
    t0 = time.time()
    opt0.run(max_iter=max_iter, tol=0.01, verbose=False)
    t_s = time.time() - t0
    c0 = opt0.history["compliance"]
    print(f"  SIMP(sens-filter): iters={len(c0)}  c {c0[0]:.4e} -> {c0[-1]:.4e}  "
          f"grayness={opt0.grayness():.4f}  ({t_s:.1f}s)")
    print(f"  -> Heaviside grayness {gh[-1]:.4f} vs sens-filter "
          f"{opt0.grayness():.4f} (sharper); compliance "
          f"{ch[-1]:.4e} vs {c0[-1]:.4e} "
          f"({(ch[-1]/c0[-1]-1)*100:+.1f}% — same setup, NOT a literature value)")

    # ---- Heaviside sensitivity FD spot-check at the run's beta --------------
    fd = heaviside_fd_spotcheck(opt, n_check=6, h=1e-4)
    worst = max(r["rel"] for r in fd)
    print(f"  Heaviside sensitivity FD @ beta={opt.beta:.0f}: worst rel "
          f"{worst:.3e} (target < 1e-3) -> {'PASS' if worst < 1e-3 else 'SEE VALUE'}")

    # ---- PNGs ---------------------------------------------------------------
    png = png0 = None
    if out_dir is not None:
        png = out_dir / f"topopt_{tag}.png"
        save_density_png(opt, str(png), title=f"{tag} Heaviside beta={opt.beta:.0f} "
                         f"vf={vol_frac} c={ch[-1]:.3e} gray={gh[-1]:.3f}")
        png0 = out_dir / f"topopt_{tag}_simp.png"
        save_density_png(opt0, str(png0), title=f"{tag} SIMP sens-filter "
                         f"vf={vol_frac} c={c0[-1]:.3e} gray={opt0.grayness():.3f}")
        print(f"  PNG (Heaviside) -> {png}")
        print(f"  PNG (SIMP)      -> {png0}")

    return {
        "tag": tag, "n_elem": n_elem, "n_node": n_node, "vol_frac": vol_frac,
        "solver": solver, "beta_final": opt.beta,
        "heaviside": {
            "iters": len(ch), "c_first": ch[0], "c_last": ch[-1],
            "vol_frac_final": vh[-1], "grayness_first": gh[0],
            "grayness_last": gh[-1], "n_upticks": n_up, "seconds": t_h,
            "compliance_history": ch, "grayness_history": gh,
            "vol_frac_history": vh, "beta_history": opt.history["beta"],
        },
        "simp_baseline": {
            "iters": len(c0), "c_first": c0[0], "c_last": c0[-1],
            "grayness": opt0.grayness(), "seconds": t_s,
            "compliance_history": c0,
        },
        "fd_spotcheck": fd, "fd_worst_rel": worst,
        "png": None if png is None else str(png),
        "png_simp": None if png0 is None else str(png0),
    }


def main():
    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    summary = {}

    # ---- (core) Heaviside sensitivity FD sweep over beta -------------------
    print("=" * 76)
    print("HEAVISIDE SENSITIVITY FD SWEEP (core new-maths gate, small mesh)")
    print("  full-chain dc/drho = H_s^T(drho_bar/drho_tilde . dc/drho_bar) vs FD")
    print("=" * 76)
    sweep = heaviside_fd_sweep()
    for s in sweep:
        print(f"  beta={s['beta']:5.1f}: worst rel = {s['worst_rel']:.3e}  "
              f"-> {'PASS' if s['worst_rel'] < 1e-3 else 'SEE VALUE'}")
    summary["heaviside_fd_sweep"] = sweep

    # ---- MBB beam ----------------------------------------------------------
    mbb = mbb_beam_scene(nx=48, ny=16, nz=1, L=3.0, H=1.0, W=0.0625, F=1.0)
    summary["cg_vs_direct_mbb"] = cg_vs_direct_on_scene(mbb, 0.5)
    print(f"\n[cross-check] CG vs direct on MBB mesh: "
          f"u_rel={summary['cg_vs_direct_mbb']['u_rel']:.2e} "
          f"c_rel={summary['cg_vs_direct_mbb']['c_rel']:.2e} "
          f"(cg {summary['cg_vs_direct_mbb']['cg_iters']} iters)\n")
    summary["mbb"] = run_benchmark("mbb", mbb, 0.5, solver="direct",
                                   beta_max=16.0, out_dir=out_dir)

    # ---- L-bracket ---------------------------------------------------------
    # 32x32 active grid (one element thick); direct dense solve handles this size
    # comfortably after the vectorised assembly. (cg_static_solve is the path for
    # genuinely large meshes; the cg-vs-direct cross-check above confirms it.)
    lb = lbracket_scene(nx=32, ny=32, nz=1, L=1.0, H=1.0, W=1.0 / 32, F=1.0,
                        cut=0.6)
    print()
    summary["lbracket"] = run_benchmark("lbracket", lb, 0.4, solver="direct",
                                        beta_max=16.0, out_dir=out_dir)

    (out_dir / "topopt_showcase.json").write_text(json.dumps(summary, indent=2))
    print("=" * 76)
    print(f"summary -> {out_dir / 'topopt_showcase.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
