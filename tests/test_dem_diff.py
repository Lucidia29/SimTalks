"""Gate for the DEM contact-calibration S1-prep forward (simtalks/dem_diff.py,
MULTIPHYSICS_OVERNIGHT §流B).

S1-prep gate (the adjoint itself is E's later S2): forward determinism, the
theta=(mu_s, mu_r, e) parameter leaf actually flowing into the kernel, and an
ENSEMBLE finite-difference sensitivity spectrum with physically-correct signs.

Why ensemble: a single settled granular configuration is chaotic in theta
(E-14), so a single-config finite difference of any macroscopic observable is
microstructure noise. Seed-averaging cancels the chaos; the strong-theta-signal
repose angle then yields a stable, physical d(observable)/d(theta). See the
simtalks/dem_diff.py module docstring.
"""
import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.diff import (dem_scene, dem_forward, dem_forward_ensemble,
                              DiffDemForward, R)


def test_forward_bitwise_deterministic():
    """Double-run the forward -> bitwise-identical observable (gate: 双跑
    bitwise). Holds for both scene kinds.

    CPU-only property: contact forces are accumulated with wp.atomic_add
    (dem_diff.py:173-175), whose cross-thread ordering is nondeterministic on
    GPU, and fp32 addition is not associative -> two GPU runs differ in the last
    bits, amplified by the chaotic settling into a ~1e-3 macroscopic spread. So
    bitwise equality is asserted only on CPU; on CUDA it cannot hold and we skip
    (the production engine is not run-to-run bitwise-reproducible on GPU)."""
    if wp.get_device().is_cuda:
        pytest.skip("forward is not bitwise-reproducible on GPU: atomic_add "
                    "ordering is nondeterministic + fp32 add is non-associative")
    hs = dem_scene("heap", seed=42)
    a1 = dem_forward(hs, (0.5, 0.4, 0.5))["L"]
    a2 = dem_forward(hs, (0.5, 0.4, 0.5))["L"]
    assert a1 == a2
    bs = dem_scene("bed", seed=42)
    z1 = dem_forward(bs, (0.5, 0.3, 0.8))["L"]
    z2 = dem_forward(bs, (0.5, 0.3, 0.8))["L"]
    assert z1 == z2


def test_param_leaf_is_calibratable_array():
    """theta lives in a wp.array leaf (requires_grad settable), read in-kernel
    — not baked as Python floats, so it can enter a future adjoint graph."""
    dem = DiffDemForward(dem_scene("heap")["x0"], 50, mu_s=0.5, mu_r=0.4,
                         e=0.5, r_box=1e9, requires_grad=True)
    assert dem.params.requires_grad
    assert dem.params.shape[0] == 3
    assert np.allclose(dem.params.numpy(), [0.5, 0.4, 0.5])
    dem.set_params(0.6, 0.2, 0.9)
    assert np.allclose(dem.params.numpy(), [0.6, 0.2, 0.9])


def test_param_leaf_flows_into_observable():
    """Changing each theta component changes the observable (the leaf reaches
    the force kernel and the dynamics)."""
    hs = dem_scene("heap", seed=42)
    base = dem_forward(hs, (0.5, 0.4, 0.5))["L"]
    for k, dv in ((0, 0.3), (1, 0.3), (2, 0.3)):
        th = [0.5, 0.4, 0.5]
        th[k] += dv
        assert dem_forward(hs, tuple(th))["L"] != base


def test_repose_observable_physical():
    """The repose-angle forward settles to a physical heap (a few hundred
    spheres, finite angle in a sane range, low residual KE)."""
    hs = dem_scene("heap", seed=42)
    r = dem_forward(hs, (0.5, 0.4, 0.5))
    assert math.degrees(r["L"]) == pytest.approx(24.0, abs=12.0)
    assert r["info"]["ke_per_particle"] < 1e-4
    assert r["info"]["margin_worst_frac"] < 1.0


def test_ensemble_fd_sensitivity_signs():
    """Gate sensitivity spectrum: the ensemble (chaos-cancelling) central
    finite difference of the repose angle has physically-correct signs —
      d(alpha)/d(mu_s) > 0  (more sliding friction -> steeper heap),
      d(alpha)/d(mu_r) > 0  (more rolling resistance -> steeper heap),
      d(alpha)/d(e)    < 0  (more restitution -> bouncier -> flatter heap).
    Magnitudes are operating-point dependent (case4a's ~4-5x mu_r:mu_s holds at
    a mu_r-dominant base); here both frictions contribute and e dominates. A
    SINGLE-config FD would be sign-unstable (the chaotic-contact reality)."""
    seeds = (42, 7, 123)
    base, h = (0.5, 0.4, 0.5), 0.08

    def alpha(theta):
        return math.degrees(dem_forward_ensemble(theta, seeds=seeds)["L"])

    a0 = alpha(base)
    grads = {}
    for k, name in ((0, "mu_s"), (1, "mu_r"), (2, "e")):
        tp, tm = list(base), list(base)
        tp[k] += h
        tm[k] -= h
        grads[name] = (alpha(tp) - alpha(tm)) / (2.0 * h)
    assert grads["mu_s"] > 0.0, grads
    assert grads["mu_r"] > 0.0, grads
    assert grads["e"] < 0.0, grads
    # all three are real contributions, not float noise about zero
    assert min(abs(g) for g in grads.values()) > 1.0, grads
