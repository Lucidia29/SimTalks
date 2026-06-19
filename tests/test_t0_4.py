"""T0-4 oblique impact vs Kharaz et al. (2001).

The Hertz-Mindlin tangential history spring must reproduce two experimental
signatures (digitized data in docs/validation_data/kharaz_2001_oblique.csv):
  1. tangential restitution e_t dips to ~0.6 near 20 deg incidence;
  2. rebound angle goes negative in the ~10-30 deg window (tangential velocity
     reversal) — the feature a history-free friction model cannot produce.
beta is fixed at the value calibrated for e_n=0.98 (see kharaz_oblique.py);
the test re-checks e_n to guard against regressions.
"""

import math

import numpy as np
import pytest

from scripts.kharaz_oblique import (
    run_oblique, _normal_restitution, load_reference)

BETA = 0.0064   # calibrated so e_n = 0.98 (Al2O3/glass, Hertz). Re-calibrated from
#                 0.0144 after the auto/10 Hertz-damping fix (standard Tsuji form is
#                 ~2.24x stronger): 0.0144 now yields e_n=0.956, 0.0064 -> e_n=0.980.
#                 The experimental e_n=0.98 anchor is unchanged; only the knob moves.


def test_t0_4_normal_restitution_calibration():
    en = _normal_restitution(BETA)
    assert abs(en - 0.98) < 0.01, f"e_n={en:.4f}"


def test_t0_4_tangential_restitution_curve():
    et_ref, _ = load_reference()
    # Gate on the transition + gross-sliding regime (incidence >= 9 deg).
    # HM no-slip overpredicts e_t at near-normal incidence (it lacks the full
    # Mindlin-Deresiewicz partial-slip loading history); see provenance #6.
    pts = [(a, v) for a, v in et_ref if a >= 9.0]
    angles = [a for a, _ in pts]
    ref = np.array([v for _, v in pts])
    sim = np.array([run_oblique(a, BETA)[0] for a in angles])
    rms = math.sqrt(np.mean((sim - ref) ** 2))
    assert rms < 0.03, f"e_t RMS (>=9deg) vs Kharaz = {rms:.4f}\n{list(zip(angles, sim, ref))}"
    # dip near 20 deg
    imin = int(np.argmin(sim))
    assert 15 <= angles[imin] <= 25, f"e_t minimum at {angles[imin]} deg"
    assert 0.55 < sim[imin] < 0.68, f"e_t minimum value {sim[imin]:.3f}"


def test_t0_4_gross_sliding_analytic():
    """Source-independent check: in the gross-sliding regime the COM tangential
    restitution follows e_t = 1 - mu(1+e_n)cot(theta) (rigid-body sliding
    relation; Maw regime III). Holds without any digitized data."""
    mu, e_n = 0.092, 0.98
    for theta in (50.0, 60.0, 70.0, 80.0):
        analytic = 1.0 - mu * (1.0 + e_n) / math.tan(math.radians(theta))
        sim = run_oblique(theta, BETA)[0]
        assert abs(sim - analytic) < 0.02, (
            f"theta={theta}: sim e_t={sim:.4f} analytic={analytic:.4f}")


def test_t0_4_negative_rebound_window():
    """The Mindlin signature: rebound angle < 0 in the 10-30 deg window."""
    ra = {a: run_oblique(a, BETA)[1] for a in [10, 15, 20, 25, 30]}
    assert ra[15] < 0 and ra[20] < 0 and ra[25] < 0, ra
    assert min(ra.values()) < -4.0, f"min rebound {min(ra.values()):.2f} deg"
    # outside the window, rebound is positive (forward scattering)
    assert run_oblique(50, BETA)[1] > 20.0
    assert run_oblique(5, BETA)[1] > 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
