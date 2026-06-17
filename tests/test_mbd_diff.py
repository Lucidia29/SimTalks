"""S1-prep gate for the differentiable terramechanics line (simtalks.multibody.diff).

  1. leaves      — GroundParams leaf vector round-trips + as_sand wiring;
  2. determinism — observe() is bitwise-identical on a double run (the forward
                   is the T0-16 deterministic coupled path);
  3. FD golden   — central-FD Jacobian over (kn, mu, mu_r): the Bekker static-
                   sinkage signs are all negative (soil-strengthening grain
                   params reduce sinkage) and stable across step size, and the
                   clean quasi-equilibrium anchor converges in magnitude.

The Wong traction gradient is grain-chaos-noise-limited at this small test
scale and is reported, not gated (denoised by the S2 frozen adjoint or
showcase scale — see simtalks/mbd_diff/observe.py). Heavy (settles a bed +
runs the coupled rig many times); the bed is settled once per process.
"""
import numpy as np
import warp as wp

from simtalks.multibody.diff import (GroundParams, LEAVES, BOUNDS, settle_bed,
                              observe, CAL, fd_consistency,
                              check_signs, EXPECTED_SIGN)


def _device():
    """cuda when available so the GPU gate exercises the coupled forward
    (sim + mbd share it); cpu locally."""
    return "cuda" if wp.is_cuda_available() else "cpu"


_BED = {}


def _bed(dev):
    if dev not in _BED:
        _BED[dev] = settle_bed(GroundParams(), CAL, device=dev)
    return _BED[dev]                       # (positions, r_p, bed_top)


def test_params_leaves():
    p = GroundParams()
    v = p.to_vector()
    assert list(v) == [p.kn, p.mu, p.mu_r]
    # round-trip through a vector
    v2 = v * 1.1
    q = p.with_vector(v2)
    assert np.allclose(q.to_vector(), v2)
    # kt tracks kn; as_sand carries the leaves
    sand = q.as_sand()
    assert sand["kn"] == q.kn and sand["mu"] == q.mu and sand["mu_r"] == q.mu_r
    assert abs(sand["kt"] - q.kt_ratio * q.kn) < 1e-9
    # perturb clamps to bounds and stays positive
    hot = p.perturbed("mu", +1e6)
    assert hot.mu == BOUNDS["mu"][1]


def test_forward_determinism():
    dev = _device()
    bed, r_p, bed_top = _bed(dev)
    o1 = observe(GroundParams(), bed, r_p, bed_top, CAL, dev)
    o2 = observe(GroundParams(), bed, r_p, bed_top, CAL, dev)
    assert set(o1) == {"traction", "sinkage_mm"}
    for k in o1:
        assert o1[k] == o2[k], f"{k} not bitwise-identical: {o1[k]} vs {o2[k]}"
    assert o1["sinkage_mm"] > 0.0          # wheel bites the bed


def test_fd_golden_signs_and_consistency():
    dev = _device()
    bed, r_p, bed_top = _bed(dev)
    per_h, report = fd_consistency(GroundParams(), bed, r_p, bed_top, CAL,
                                   device=dev)
    jac = per_h[0]
    # every gated (Bekker static-sinkage) sign matches the physics
    signs = check_signs(jac)
    assert signs, "no gated sign anchors"
    for (o, leaf), ok in signs.items():
        assert ok, (f"d({o})/d({leaf}) sign {np.sign(jac[o][leaf]):+.0f} "
                    f"!= expected {EXPECTED_SIGN[(o, leaf)]:+d}")
    # all three sinkage leaves are negative (soil-strengthening -> less sinkage)
    assert all(jac["sinkage_mm"][leaf] < 0 for leaf in LEAVES)
    # signs stable across step size + the clean anchor converges in magnitude
    assert report["sign_stable"], f"a gated sign flips across h: {report['rtol']}"
    assert report["consistent"], (
        f"clean anchor not converged: rtol={report['clean_anchor_rtol']:.3f}")
