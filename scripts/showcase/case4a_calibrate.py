"""Showcase 4a — differentiable contact-parameter calibration (the crown demo).

End-to-end: *give a target macroscopic behaviour (repose angle), recover the
microscopic contact parameter (rolling friction mu_r) by autodiff gradient
descent through the DEM solver itself.* No surrogate, no bolted-on ML — the
adjoint of the simulation provides d(angle)/d(parameter) directly. EDEM and
every other commercial DEM cannot do this: their solvers are not differentiable.

This packages E-stream PoC-2 (docs/diff_feasibility.md sec 5, green) into a
self-contained demonstration for Prof. Feng (ML / data-driven granular). It
reuses PoC-2's *validated* differentiable kernel and gradient recipe verbatim
(experiments/diff/poc2_repose_mur.py): step-double-buffered Hertz + EPSD rolling
resistance, device-side moment-cone repose-angle observable, and the recipe that
makes contact gradients usable — a dissipative-phase tape window (60%) plus a
soft Coulomb/EPSD clamp (q=8). See PoC-2 for why the raw full-trajectory
gradient is unusable (chaotic-phase adjoint blow-up, finding E-14).

What it shows (honest framing — contact parameters are the HARD end of the
differentiability boundary; smooth closures like drag, case 4b, are even cleaner,
see PoC-3):

  (1) CONVERGENCE  autodiff gradient descent vs gradient-free baselines, by
      number of forward simulations. For ONE parameter, bisection is genuinely
      competitive (PoC-2 said so); the honest contrast is against naive grid /
      trial-and-error tuning — the actual EDEM workflow. The decisive autodiff
      win is multi-parameter (see SCALING).
  (2) SENSITIVITY  the SAME backward pass that drives calibration yields
      d(angle)/d(mu_r) AND d(angle)/d(mu_s) for free — a parameter-sensitivity
      / identifiability spectrum no gradient-free method produces. It shows
      mu_r dominates the repose angle (~5x mu_s) — quantified, not folklore.
  (3) RECOVERY  the calibration recovers the true mu_r that generated the
      target (self-consistent target -> exact recovery is checkable).
  (4) SCALING   autodiff calibration cost is O(#observables) backward passes,
      INDEPENDENT of #parameters; finite-difference is O(#obs * #params) and
      grid search is O(resolution^#params). For P closure constants this is the
      moat. Concrete multi-parameter proof already executed: PoC-3 gate C
      inverts the Ergun pair (150, 1.75) in one Gauss-Newton step, the tape
      Jacobian matching analytic to 1e-7.

Run (CPU, ~3 min; needs warp + numpy + matplotlib):
    .venv\\Scripts\\python.exe scripts\\showcase\\case4a_calibrate.py

Outputs: docs/showcase/figs/case4a_{convergence,sensitivity,calibration}.png
         docs/showcase/case4a_results.json
"""

import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# reuse PoC-2's validated differentiable kernel + recipe (do not reimplement)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "experiments", "diff"))
import poc2_repose_mur as p2     # noqa: E402  (path set above)

# -- configuration -----------------------------------------------------------
MU_S_TRUE = p2.MU_S            # sliding friction (fixed/known here) = 0.5
MU_R_TRUE = 0.20               # the micro-parameter to recover (well-conditioned)
MU_R_INIT = 0.32               # deliberately wrong starting guess (1.6x off)
TOL_DEG = 0.30                 # calibration tolerance on the repose angle
SOFT_Q = 8.0                   # PoC-2 soft-clamp (gate C: ~0.9x FD envelope)
SEEDS = (42, 7, 123)           # heap seeds for the sensitivity ensemble
GRID_N = 16                    # naive uniform scan resolution (trial-and-error)
MU_R_RANGE = (0.05, 0.40)

OUT_FIG = os.path.join(_ROOT, "docs", "showcase", "figs")
OUT_JSON = os.path.join(_ROOT, "docs", "showcase", "case4a_results.json")


class Heap:
    """One settled-cone scene + its reusable diff workspace (PoC-2 full config)."""

    def __init__(self, seed=42):
        self.base, self.steps = p2.configs("full")
        self.window = int(p2.TAPE_FRAC * self.steps)
        self.x0 = p2.build_cone(p2.R, p2.THETA0_DEG, self.base, seed=seed)
        self.n = len(self.x0)
        self.ws = p2.Workspace(self.n, self.steps, self.n * p2.SLOTS_PER_PARTICLE)

    def angle(self, mu_r, mu_s=MU_S_TRUE):
        """Forward only -> repose angle [deg] (moment-cone estimator)."""
        return p2.run_repose(self.ws, self.x0, mu_r, mu_s_val=mu_s,
                             soft_q=SOFT_Q, tape_window=self.window)["alpha_deg"]

    def angle_and_grad(self, mu_r, mu_s=MU_S_TRUE):
        """Forward + one backward -> (angle, d(angle)/d(mu_r), d(angle)/d(mu_s)),
        all three from a SINGLE adjoint pass (the free-sensitivity point)."""
        r = p2.run_repose(self.ws, self.x0, mu_r, mu_s_val=mu_s, soft_q=SOFT_Q,
                          tape_window=self.window, grad_of="alpha")
        return (r["alpha_deg"], math.degrees(r["grad_mu_r"]),
                math.degrees(r["grad_mu_s"]))


# -- (1) calibration: autodiff vs gradient-free ------------------------------

def calibrate_autodiff(heap, target_deg):
    """Damped Newton on the repose angle with the tape gradient + a backtracking
    line search and a sign safeguard (the windowed gradient is truncation-biased
    small and can mis-sign far from the well-conditioned region — PoC-2 gate A).
    Returns (mu_final, history, n_sims). history rows carry cumulative n_sims."""
    mu, n_sims, hist = MU_R_INIT, 0, []
    for it in range(10):
        a, g_r, g_s = heap.angle_and_grad(mu); n_sims += 1
        resid = a - target_deg
        hist.append({"n_sims": n_sims, "mu_r": mu, "angle": a,
                     "abs_err_deg": abs(resid), "grad_mu_r": g_r, "grad_mu_s": g_s})
        if abs(resid) < TOL_DEG:
            break
        if g_r * resid <= 0.0 or abs(g_r) < 2.0:       # mis-signed / flat -> safe step
            step = -0.02 * math.copysign(1.0, resid)
        else:
            step = float(np.clip(-0.6 * resid / g_r, -0.06, 0.06))
        mu_new = float(np.clip(mu + step, *MU_R_RANGE))
        a_new = heap.angle(mu_new); n_sims += 1
        bt = 0
        while abs(a_new - target_deg) > abs(resid) and bt < 2:   # backtrack
            mu_new = 0.5 * (mu + mu_new); a_new = heap.angle(mu_new)
            n_sims += 1; bt += 1
        mu = mu_new
    return mu, hist, n_sims


def calibrate_bisection(heap, target_deg):
    """Smart gradient-free baseline (angle monotone-increasing in mu_r)."""
    lo, hi = MU_R_RANGE
    n_sims, hist, found = 0, [], None
    a_lo = heap.angle(lo); n_sims += 1
    a_hi = heap.angle(hi); n_sims += 1
    for _ in range(14):
        mid = 0.5 * (lo + hi); a = heap.angle(mid); n_sims += 1
        hist.append({"n_sims": n_sims, "mu_r": mid, "angle": a,
                     "abs_err_deg": abs(a - target_deg)})
        if abs(a - target_deg) < TOL_DEG:
            found = mid; break
        if a > target_deg:
            hi = mid
        else:
            lo = mid
    return (found if found is not None else 0.5 * (lo + hi)), hist, n_sims


def scan_grid(heap, target_deg):
    """Naive uniform scan = the manual trial-and-error EDEM workflow. Returns the
    full angle(mu_r) curve (for the calibration plot) + the eval index of the
    first sample within tolerance."""
    grid = np.linspace(*MU_R_RANGE, GRID_N)
    curve, first_hit = [], None
    for q in grid:
        a = heap.angle(float(q))
        curve.append({"mu_r": float(q), "angle": a, "abs_err_deg": abs(a - target_deg)})
        if first_hit is None and abs(a - target_deg) < TOL_DEG:
            first_hit = len(curve)
    return curve, first_hit


# -- (2) sensitivity spectrum (free byproduct, seed-ensembled) ---------------

def sensitivity_spectrum(target_mu_r):
    """d(angle)/d(mu_r), d(angle)/d(mu_s) at the recovered parameter, averaged
    over heap seeds (the windowed-tape estimate is noisy per-seed; the ensemble
    mean is the robust identifiability statistic)."""
    g_r, g_s = [], []
    for s in SEEDS:
        h = Heap(seed=s)
        _, gr, gs = h.angle_and_grad(target_mu_r)
        g_r.append(gr); g_s.append(gs)
    return {"mu_r": {"mean": float(np.mean(g_r)), "std": float(np.std(g_r)),
                     "samples": g_r},
            "mu_s": {"mean": float(np.mean(g_s)), "std": float(np.std(g_s)),
                     "samples": g_s},
            "seeds": list(SEEDS)}


# -- plots -------------------------------------------------------------------

def plot_convergence(ad_hist, bis_hist, grid_curve, grid_first, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.semilogy([h["n_sims"] for h in ad_hist], [h["abs_err_deg"] for h in ad_hist],
                "o-", color="#1f77b4", lw=2.2, ms=8, label=f"autodiff gradient ({ad_hist[-1]['n_sims']} sims)")
    ax.semilogy([h["n_sims"] for h in bis_hist], [h["abs_err_deg"] for h in bis_hist],
                "s--", color="#2ca02c", lw=1.8, ms=6, label=f"bisection ({bis_hist[-1]['n_sims']} sims)")
    ax.semilogy(range(1, len(grid_curve) + 1), [c["abs_err_deg"] for c in grid_curve],
                "^:", color="#d62728", lw=1.4, ms=5, alpha=0.8,
                label=f"grid / trial-and-error ({len(grid_curve)} sims, blind)")
    ax.axhline(TOL_DEG, color="gray", ls=":", lw=1, label=f"tolerance {TOL_DEG} deg")
    ax.set_xlabel("forward DEM simulations"); ax.set_ylabel("|repose angle - target|  [deg]")
    ax.set_title("Calibration convergence: gradient descent through the solver\n"
                 "vs gradient-free (one parameter, mu_r)")
    ax.legend(loc="upper right", fontsize=9); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_sensitivity(spec, path):
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    names = [r"$\partial\alpha/\partial\mu_r$" + "\n(rolling)",
             r"$\partial\alpha/\partial\mu_s$" + "\n(sliding)"]
    means = [abs(spec["mu_r"]["mean"]), abs(spec["mu_s"]["mean"])]
    errs = [spec["mu_r"]["std"], spec["mu_s"]["std"]]
    bars = ax.bar(names, means, yerr=errs, capsize=6,
                  color=["#1f77b4", "#ff7f0e"], width=0.55)
    ratio = means[0] / max(means[1], 1e-9)
    ax.set_ylabel("|sensitivity|  [deg per unit parameter]")
    ax.set_ylim(0, max(m + e for m, e in zip(means, errs)) * 1.25)
    ax.set_title(f"Parameter sensitivity from ONE backward pass\n"
                 f"rolling friction dominates repose angle "
                 f"~{ratio:.0f}x  (mean of {len(spec['seeds'])} heaps)")
    for b, m, e in zip(bars, means, errs):
        ax.text(b.get_x() + b.get_width() / 2, m + e + 0.6, f"{m:.0f}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_calibration(grid_curve, ad_hist, target_deg, mu_star, mu_recovered, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    g = sorted(grid_curve, key=lambda c: c["mu_r"])
    ax.plot([c["mu_r"] for c in g], [c["angle"] for c in g], "-",
            color="#7f7f7f", lw=1.6, label=r"solver: repose angle $\alpha(\mu_r)$")
    ax.axhline(target_deg, color="#d62728", ls="--", lw=1.6,
               label=f"target angle {target_deg:.1f} deg")
    ax.plot([h["mu_r"] for h in ad_hist], [h["angle"] for h in ad_hist],
            "o-", color="#1f77b4", lw=2, ms=8, label="autodiff descent path")
    ax.axvline(mu_star, color="#2ca02c", ls=":", lw=1.5,
               label=fr"true $\mu_r$ = {mu_star:.3f}")
    ax.plot([mu_recovered], [target_deg], "*", color="#1f77b4", ms=18,
            label=fr"recovered $\mu_r$ = {mu_recovered:.3f}")
    ax.set_xlabel(r"rolling friction $\mu_r$"); ax.set_ylabel("repose angle [deg]")
    ax.set_title("Give a target behaviour -> recover the micro-parameter")
    ax.legend(loc="lower right", fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# -- main --------------------------------------------------------------------

def main():
    os.makedirs(OUT_FIG, exist_ok=True)
    print("=" * 72)
    print("Showcase 4a: differentiable contact-parameter calibration")
    print("  recover micro rolling-friction mu_r from a target repose angle,")
    print("  by autodiff gradient descent through the DEM solver itself.")
    print("=" * 72)

    heap = Heap(seed=SEEDS[0])
    print(f"scene: {heap.n} particles, {heap.steps} steps, "
          f"{heap.window}-step dissipative tape window, soft-clamp q={SOFT_Q}")

    # self-consistent target: the angle the TRUE mu_r produces
    target = heap.angle(MU_R_TRUE)
    print(f"\nreference experiment: mu_r*={MU_R_TRUE} (mu_s={MU_S_TRUE}) "
          f"-> repose angle {target:.2f} deg  [the calibration target]")

    print(f"\n--- (1) calibrate from a wrong guess mu_r={MU_R_INIT} ---")
    mu_ad, ad_hist, ad_sims = calibrate_autodiff(heap, target)
    for h in ad_hist:
        print(f"  autodiff  sims={h['n_sims']:2d}  mu_r={h['mu_r']:.4f}  "
              f"angle={h['angle']:.2f}  |err|={h['abs_err_deg']:.2f}  "
              f"grad d(a)/d(mu_r)={h['grad_mu_r']:+.0f}")
    mu_bis, bis_hist, bis_sims = calibrate_bisection(heap, target)
    grid_curve, grid_first = scan_grid(heap, target)
    print(f"\n  autodiff gradient : mu_r -> {mu_ad:.4f}  "
          f"(err {abs(mu_ad - MU_R_TRUE):.4f})  in {ad_sims} sims")
    print(f"  bisection         : mu_r -> {mu_bis:.4f}  in {bis_sims} sims "
          f"(competitive for ONE parameter)")
    print(f"  grid/trial-error  : first within tol at sim {grid_first} "
          f"of {len(grid_curve)} (blind sampling, the manual EDEM workflow)")

    print(f"\n--- (2) sensitivity spectrum (free, from the SAME backward) ---")
    spec = sensitivity_spectrum(MU_R_TRUE)
    rr, rs = spec["mu_r"]["mean"], spec["mu_s"]["mean"]
    print(f"  d(angle)/d(mu_r) = {rr:+.1f} +/- {spec['mu_r']['std']:.1f} deg/unit")
    print(f"  d(angle)/d(mu_s) = {rs:+.1f} +/- {spec['mu_s']['std']:.1f} deg/unit")
    print(f"  -> rolling friction is ~{abs(rr) / max(abs(rs), 1e-9):.0f}x more "
          f"influential than sliding friction (identifiability, free)")

    print(f"\n--- plots ---")
    p_conv = os.path.join(OUT_FIG, "case4a_convergence.png")
    p_sens = os.path.join(OUT_FIG, "case4a_sensitivity.png")
    p_cal = os.path.join(OUT_FIG, "case4a_calibration.png")
    plot_convergence(ad_hist, bis_hist, grid_curve, grid_first, p_conv)
    plot_sensitivity(spec, p_sens)
    plot_calibration(grid_curve, ad_hist, target, MU_R_TRUE, mu_ad, p_cal)
    for p in (p_conv, p_sens, p_cal):
        print(f"  wrote {os.path.relpath(p, _ROOT)}")

    out = {
        "scene": {"n": heap.n, "steps": heap.steps, "window": heap.window,
                  "soft_q": SOFT_Q, "estimator": "moment-cone repose angle"},
        "target": {"mu_r_true": MU_R_TRUE, "mu_s": MU_S_TRUE,
                   "angle_deg": target, "tol_deg": TOL_DEG},
        "calibration": {
            "autodiff": {"mu_r": mu_ad, "abs_err": abs(mu_ad - MU_R_TRUE),
                         "n_sims": ad_sims, "history": ad_hist},
            "bisection": {"mu_r": mu_bis, "n_sims": bis_sims},
            "grid": {"n": len(grid_curve), "first_within_tol": grid_first,
                     "curve": grid_curve}},
        "sensitivity_spectrum": spec,
        "scaling_note": ("autodiff calibration cost = O(#observables) backward "
                         "passes, independent of #parameters; finite-difference "
                         "= O(#obs * #params); grid = O(resolution^#params). "
                         "Multi-parameter proof executed in PoC-3 gate C (Ergun "
                         "150/1.75, one Gauss-Newton step, tape Jacobian = "
                         "analytic to 1e-7)."),
        "moat": ("the DEM solver itself is differentiable (discrete adjoint via "
                 "wp.Tape); EDEM and commercial DEM are not -- this is solver-"
                 "level gradient-based calibration + sensitivity, not a bolted-on "
                 "ML surrogate."),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(p2._clean(out), fh, indent=2)
    print(f"  wrote {os.path.relpath(OUT_JSON, _ROOT)}")
    print("\ndone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
