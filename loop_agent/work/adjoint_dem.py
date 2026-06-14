"""Family #3 — DEM contact-parameter calibration adjoint (G-line `dem_repose`).

A WINDOWED PATHWISE reverse-mode adjoint (NOT a steady fixed-point like the two
registered backends adjoint_steady/adjoint_fem).  A gravity-driven heap is a
trajectory through a chaotic transient, not a static equilibrium with a tractable
(I-J^T) -- so the proven recipe is case4a / E-PoC-2: wp.Tape over the DISSIPATIVE
TAIL only.  This drives B's already-tape-ready DiffDemForward (simtalks/dem_diff.py,
the (mu_s,mu_r,e) leaf + double-buffered step + given-pair-set table) with E's
E-14 playbook (docs/diff_feasibility.md sec 5, PoC-2):

  - dissipative-phase tape window  W = 0.60 * steps  (E-14 / G-7): run steps-W
    un-taped, tape only the last W steps + the observable.  Both ends are
    pathological (signal-starved short / chaos-amplified long, ratio-to-FD -249x
    at 100%); 60% is the validated correctness selector, NOT a memory trick.
  - soft Coulomb/EPSD cap q=8 (G-4): already in B's cap_scale; keep.
  - sqrt(delta) FLOOR (E-13/G-4 corollary): DELTA_FLOOR in B's kernels; keep.
  - multiplicative spring projection xi_new=xi*sc (E-12/G-6): already in B.
  - given-pair-set (E-3/E-4): _PairTable frozen per K_REBUILD segment; the adjoint
    differentiates WITHIN the pair set -- no face-freeze needed (sphere-sphere +
    analytic plane).  The cheap end of the contact-discontinuity problem.
  - grad hygiene (G-8): a FRESH DiffDemForward per theta/seed eval -> all grads
    start zero.

CHAOS / GATE.  A single settled config is chaotic in theta (B's finding, E-14):
per-trajectory gradients are clean but the PHYSICAL sensitivity is an ensemble
property.  So the gate is NOT D1/D2's rel<1e-3 (no fp64-rest-state floor exists
here): it is (PRIMARY) SIGN agreement with Codex's ensemble-FD golden (+,+,-),
and (SECONDARY) ensemble-mean magnitude within the golden's OWN multi-step spread
(0.47-0.66).  The ensemble-mean adjoint averages chaos exactly as the FD golden does.

Entry `dem_adjoint_grad(scene, theta)` returns a D1-shaped dict; the row order is
[dL/dmu_s, dL/dmu_r, dL/de] = params layout (I_MU_S,I_MU_R,I_E = 0,1,2) so A's
_dem_jacobian slices it by param_indices().  Ensemble wrapper averages over seeds.
"""
import sys
from pathlib import Path

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simtalks.dem_diff import (                                   # noqa: E402
    DiffDemForward, dem_scene,
    sum_xy, finalize_centroid, sum_moments, finalize_alpha,
    MARGIN, I_MU_S, I_MU_R, I_E, SOFT_Q, K_REBUILD)

wp.init()

TAPE_FRAC = 0.60                       # E-14 validated dissipative window (case4a)


def _tape_windowed_repose(dem, window):
    """Run steps-W un-taped, then wp.Tape the last W step()s + the moment-cone
    observable, and backward off the alpha wp.array (device-side; G-1, no host
    readback inside the tape).  Returns (alpha_rad, grad[3] = dL/d[mu_s,mu_r,e]).

    The observable intermediates are allocated requires_grad here (B's
    observable_repose() allocates them grad-less and does a .numpy() readback,
    which is fine for the forward but not tapeable) -- same launches as
    DiffDemForward.observable_repose, mirroring _repose_sim.run_repose."""
    steps, n, dev = dem.steps, dem.n, dem.device
    W = int(min(window, steps))
    for s in range(steps - W):         # un-taped prefix (drop/impact/chaos phase)
        dem.step(s)
    n_inv = 1.0 / float(n)
    g = dict(dtype=float, requires_grad=True, device=dev)
    acc = wp.zeros(2, **g)
    cent = wp.zeros(2, **g)
    acc2 = wp.zeros(2, **g)
    alpha = wp.zeros(1, **g)
    tape = wp.Tape()
    with tape:
        for s in range(steps - W, steps):     # taped dissipative tail
            dem.step(s)                        # _rebuild's .numpy() is host-only,
                                               # off-tape (int pair table); OK
        wp.launch(sum_xy, dim=n, inputs=[dem.x, steps, acc], device=dev)
        wp.launch(finalize_centroid, dim=1, inputs=[acc, n_inv, cent], device=dev)
        wp.launch(sum_moments, dim=n, inputs=[dem.x, steps, cent, acc2], device=dev)
        wp.launch(finalize_alpha, dim=1, inputs=[acc2, n_inv, cent, alpha], device=dev)
    tape.backward(loss=alpha)
    grad = dem.params.grad.numpy().astype(np.float64).copy()
    return float(alpha.numpy()[0]), grad


def dem_adjoint_grad(scene, theta, window_frac=TAPE_FRAC, soft_q=SOFT_Q,
                     device=None):
    """Single-seed windowed pathwise adjoint of the repose angle w.r.t.
    theta=(mu_s, mu_r, e).  Returns a D1-shaped dict; row order matches the
    params leaf [mu_s, mu_r, e].  A FRESH DiffDemForward per call (grad hygiene)."""
    mu_s, mu_r, e = float(theta[0]), float(theta[1]), float(theta[2])
    dem = DiffDemForward(scene["x0"], scene["steps"], mu_s=mu_s, mu_r=mu_r, e=e,
                         r_box=scene["r_box"], soft_q=soft_q,
                         requires_grad=True, device=device)
    W = int(window_frac * dem.steps)
    alpha, grad = _tape_windowed_repose(dem, W)
    return {
        "dL_dmu_s": float(grad[I_MU_S]), "dL_dmu_r": float(grad[I_MU_R]),
        "dL_de": float(grad[I_E]), "L": alpha,
        "window": W, "window_frac": float(window_frac),
        "ke_per_particle": dem.ke_per_particle(),
        "margin_worst_frac": float(dem.margin_worst / (0.5 * MARGIN)),
        "pairs_peak": int(dem._table.peak),
        "finite": bool(np.all(np.isfinite(grad))),
        "seed": int(scene.get("seed", -1)),
    }


def dem_adjoint_grad_ensemble(theta, kind="heap", scale="tiny",
                              seeds=(42, 7, 123, 2024), window_frac=TAPE_FRAC,
                              soft_q=SOFT_Q, device=None, verbose=False):
    """Ensemble-mean adjoint: average the per-seed windowed gradient over
    independent settled configs.  Chaos cancels in the mean exactly as it does
    for the FD golden, leaving the stable physical sensitivity.  The PRIMARY
    invariant is the sign of the mean; magnitudes scatter (per-seed std reported)."""
    rows = []
    for sd in seeds:
        r = dem_adjoint_grad(dem_scene(kind, scale, seed=sd), theta,
                             window_frac=window_frac, soft_q=soft_q, device=device)
        rows.append(r)
        if verbose:
            print(f"  seed {sd:5d}: dmu_s={r['dL_dmu_s']:+.4f} "
                  f"dmu_r={r['dL_dmu_r']:+.4f} de={r['dL_de']:+.4f} "
                  f"L={r['L']:.4f} finite={r['finite']}")
    G = np.array([[r["dL_dmu_s"], r["dL_dmu_r"], r["dL_de"]] for r in rows])
    mean, std = G.mean(0), G.std(0)
    return {
        "dL_dmu_s": float(mean[I_MU_S]), "dL_dmu_r": float(mean[I_MU_R]),
        "dL_de": float(mean[I_E]), "L": float(np.mean([r["L"] for r in rows])),
        "std": {"mu_s": float(std[I_MU_S]), "mu_r": float(std[I_MU_R]),
                "e": float(std[I_E])},
        "signs": {"mu_s": "+" if mean[I_MU_S] > 0 else "-",
                  "mu_r": "+" if mean[I_MU_R] > 0 else "-",
                  "e": "+" if mean[I_E] > 0 else "-"},
        "seeds": list(seeds), "window_frac": float(window_frac),
        "all_finite": all(r["finite"] for r in rows), "per_seed": rows,
    }


if __name__ == "__main__":
    THETA0 = (0.5, 0.4, 0.5)           # = bdiff_fd_golden.json theta0
    print("=" * 72)
    print("Family #3 adjoint smoke — windowed pathwise dem_repose grad")
    print(f"  theta0 (mu_s,mu_r,e) = {THETA0}; golden signs (+,+,-)")
    print("=" * 72)

    sc = dem_scene("heap", "tiny", seed=42)
    print(f"scene: kind=heap tiny  n={sc['n']} steps={sc['steps']} "
          f"K_REBUILD={K_REBUILD}")

    print("\n[single seed 42, window 0.60]")
    r = dem_adjoint_grad(sc, THETA0)
    print(f"  L(repose)={r['L']:.4f} rad  pairs_peak={r['pairs_peak']} "
          f"margin_frac={r['margin_worst_frac']:.2f} ke/N={r['ke_per_particle']:.2e}")
    print(f"  dL/dmu_s={r['dL_dmu_s']:+.4f}  dL/dmu_r={r['dL_dmu_r']:+.4f}  "
          f"dL/de={r['dL_de']:+.4f}  finite={r['finite']}")
    sgn = (np.sign(r["dL_dmu_s"]), np.sign(r["dL_dmu_r"]), np.sign(r["dL_de"]))
    print(f"  signs = ({'+' if sgn[0]>0 else '-'},{'+' if sgn[1]>0 else '-'},"
          f"{'+' if sgn[2]>0 else '-'})  (golden +,+,-; per-seed may scatter)")

    print("\n[window self-check: 0.60 vs 1.00 (E-14 — 100% is chaos-amplified)]")
    r_full = dem_adjoint_grad(sc, THETA0, window_frac=1.0)
    print(f"  W=0.60: dmu_r={r['dL_dmu_r']:+.4f}   "
          f"W=1.00: dmu_r={r_full['dL_dmu_r']:+.4f}")
    print(f"  -> 100%/60% mu_r ratio = {r_full['dL_dmu_r']/r['dL_dmu_r']:+.1f} "
          f"(PoC-2: -249x at 100%; window is a correctness selector)")
    raise SystemExit(0)
