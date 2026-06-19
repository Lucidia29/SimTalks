"""T0-4-MD: Mindlin-Deresiewicz partial-slip tangential model (hertz_md).

Physics references (see docs/provenance_register.md #20):
  - Branch theory: Mindlin & Deresiewicz (1953); Cattaneo-Mindlin loading +
    Masing-doubled unload/reload (textbook partial-slip results).
  - DEM incremental form: Thornton & Randall (1988); restated in the DEM
    contact-model review arXiv:2509.07461 (eqs. 2-4).
  - Benchmark: Kharaz, Gorham & Salman (2001) oblique impact, digitized in
    docs/validation_data/kharaz_2001_oblique.csv (Chung & Ooi 2011 route).

Validation layers, strongest first:
  1. Masing loop closure (analytic discriminator): with the 2*mu*N Masing
     denominator a symmetric load cycle closes exactly; with mu*N it does
     not. This pins the coefficient that sets the hysteresis (= dissipation).
  2. Kernel-vs-skeleton: the Warp kernel force trace under forced tangential
     oscillation at constant overlap must match the 1D analytic skeleton.
  3. Kharaz end-to-end: near-normal e_t (the defect this model fixes),
     full-curve RMS, gross-sliding analytic limit, negative rebound window.

Known v1 limitations (documented in provenance #20): lumped single-theta
approximation of the distributed micro-slip annulus (Maw theory) leaves a
residual ~+0.08 overprediction of e_t at 2-4 deg incidence (experimental
scatter below 20 deg is itself strong, per the literature); single-level
turning-point memory (no nested-loop stack).
"""
import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver, MODEL_HERTZ_MD, MD_TH3_FLOOR
from scripts.kharaz_oblique import run_oblique, load_reference, _dt

BETA = 0.0144         # calibrated for e_n = 0.98 (same as test_t0_4)


# ---------------------------------------------------------------------------
# layer 1: analytic 1D skeleton + Masing loop-closure discriminator
# ---------------------------------------------------------------------------

def _skeleton_step(tau, t_peak, t_rev, ds, kt, limit, denom=2.0):
    """One step of the constant-N MD branch logic (mirrors the kernel)."""
    if ds >= 0.0:
        if tau >= t_peak - 1e-6 * limit:
            th3 = 1.0 - tau / limit                      # virgin loading
        else:
            th3 = 1.0 - (tau - t_rev) / (denom * limit)  # reloading
    else:
        th3 = 1.0 - (t_peak - tau) / (denom * limit)     # unloading
    theta = max(0.0, min(1.0, th3)) ** (1.0 / 3.0)
    tau = tau + kt * theta * ds
    tau = max(-limit, min(limit, tau))                   # Coulomb cap
    if ds >= 0.0:
        t_peak = max(t_peak, tau)
    else:
        t_rev = min(t_rev, tau)
    return tau, t_peak, t_rev


def test_cattaneo_mindlin_closed_form_anchor():
    """The incremental skeleton must integrate to the closed-form
    Cattaneo-Mindlin loading curve and the Masing-doubled unloading curve:

      loading:    delta(T)        = (3 mu N)/(16 G* a) [1 - (1 - T/(mu N))^(2/3)]
      unloading:  delta1 - delta  = 2 * delta_load((T1 - T)/2)

    (constant N; both are textbook partial-slip results). The wrong
    unloading denominator (mu*N instead of Masing's 2*mu*N) produces a
    visibly different unloading curve — this anchors the coefficient that
    controls the hysteresis loop area, i.e. the dissipation."""
    kt, limit = 1.0, 1.0          # kt = 8 G* a; delta_load = (3 limit)/(2 kt)[...]
    n = 4000
    dstep = 0.9 * limit / (kt * n)

    def d_load(T):                # closed-form loading displacement
        return 1.5 * limit / kt * (1.0 - (1.0 - T / limit) ** (2.0 / 3.0))

    # numeric loading curve vs closed form
    tau, t_peak, t_rev, delta = 0.0, 0.0, 0.0, 0.0
    errs = []
    for _ in range(n):
        tau, t_peak, t_rev = _skeleton_step(tau, t_peak, t_rev, dstep,
                                            kt, limit, denom=2.0)
        delta += dstep
        errs.append(abs(delta - d_load(tau)))
    assert max(errs) < 2e-3 * (1.5 * limit / kt), \
        f"loading curve vs Cattaneo-Mindlin closed form: {max(errs):.2e}"
    tau1 = tau

    # numeric unloading curve vs the Masing-doubled closed form, for both
    # denominators: 2*mu*N matches, mu*N must NOT (discriminating power)
    for denom, should_match in ((2.0, True), (1.0, False)):
        t, tp, tr, d_back = tau1, t_peak, t_rev, 0.0
        errs = []
        for _ in range(n):
            t, tp, tr = _skeleton_step(t, tp, tr, -dstep, kt, limit, denom)
            d_back += dstep
            errs.append(abs(d_back - 2.0 * d_load((tau1 - t) / 2.0)))
        err = max(errs) / (1.5 * limit / kt)
        if should_match:
            assert err < 2e-3, f"Masing unloading curve: err {err:.2e}"
        else:
            assert err > 5e-2, \
                "mu*N variant matched the Masing curve — test lost its teeth"


def test_kernel_matches_analytic_skeleton():
    """Warp kernel tangential force under forced oscillation at constant
    overlap matches the 1D skeleton step-for-step (rel ~1e-3, fp32)."""
    R, RHO = 0.01, 2500.0
    M = RHO * 4.0 / 3.0 * math.pi * R ** 3
    E, NU, MU = 1e8, 0.3, 0.5
    delta0 = 1e-5 * R                     # constant overlap against the floor
    y0 = R - delta0
    sim = DEMSolver(n=1, radius=R, mass=M, box_lo=(0, 0, 0),
                 box_hi=(0.2, 0.2, 0.2), model="hertz_md",
                 materials=[{"E": E, "nu": NU, "mu": MU, "ct": 0.0}],
                 mat=[0], wall_material=0, open_faces=(False,) * 6,
                 gravity=(0.0, 0.0, 0.0))
    x0 = np.array([[0.1, y0, 0.1]])
    sim.set_state(x=x0, v=np.zeros((1, 3)))

    # calibrate kt / limit from the kernel itself (one probe step) so the
    # comparison isolates the BRANCH LOGIC from fp32 parameter rounding
    V, dt = 1e-4, 1e-6                    # ds per step = V*dt
    sim.set_state(x=[[0.1, y0, 0.1]], v=[[V, 0.0, 0.0]])
    sim.step(dt)
    kt = -float(sim.f.numpy()[0][0]) / (V * dt)     # theta=1 on first step
    n_el = float(sim.md_aux.numpy()[0][0][2])       # elastic normal stored
    limit = MU * n_el
    assert kt > 0.0 and limit > 0.0

    # moderate excursion (theta > ~0.6): the theta(tau) sensitivity
    # d(theta)/d(tau) ~ theta^-2 stays O(1), so any BRANCH error shows up
    # as tens of percent while fp32 rounding stays ~1e-3
    plan = [(+1, 149), (-1, 300), (+1, 300)]   # load / unload / reload
    tau, t_peak, t_rev = _skeleton_step(0.0, 0.0, 0.0, V * dt, kt, limit)
    tau_k, tau_s = [], []
    for sgn, steps in plan:
        for _ in range(steps):
            sim.set_state(x=[[float(sim.get_state()[0][0][0]), y0, 0.1]],
                          v=[[sgn * V, 0.0, 0.0]])
            sim.step(dt)
            fx = float(sim.f.numpy()[0][0])
            tau_k.append(-fx)             # force resists +x motion -> -x
            tau, t_peak, t_rev = _skeleton_step(
                tau, t_peak, t_rev, sgn * V * dt, kt, limit)
            tau_s.append(tau)
    tau_k, tau_s = np.array(tau_k), np.array(tau_s)
    err = np.abs(tau_k - tau_s).max() / limit
    assert err < 1e-2, f"kernel vs analytic skeleton: max err {err:.2e}"
    # the trace must actually exercise all three branches
    assert tau_s.max() > 0.15 * limit and tau_s.min() < -0.03 * limit


# ---------------------------------------------------------------------------
# layer 3: Kharaz oblique-impact end-to-end
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dt4():
    return _dt() / 4.0    # MD stick-slip transitions need finer resolution


def test_md_near_normal_restitution(dt4):
    """The defect hertz_md exists to fix: near-normal e_t. no-slip gives
    ~1.0; Kharaz measured 0.7965 / 0.7463 at 2.24 / 4.22 deg. The lumped MD
    model must close >50% of the no-slip error and land within 0.09 of the
    experiment (residual = lumped-theta approximation of the distributed
    micro-slip annulus + documented experimental scatter below 20 deg)."""
    for angle, ref in ((2.24, 0.7965), (4.22, 0.7463)):
        et_md = run_oblique(angle, BETA, model="hertz_md", dt=dt4)[0]
        et_ns = run_oblique(angle, BETA, model="hertz", dt=dt4)[0]
        err_md, err_ns = abs(et_md - ref), abs(et_ns - ref)
        assert err_md < 0.09, \
            f"theta={angle}: MD e_t={et_md:.4f} vs Kharaz {ref} (err {err_md:.3f})"
        assert err_md < 0.5 * err_ns, \
            f"theta={angle}: MD closes only {1 - err_md / err_ns:.0%} of the " \
            f"no-slip error (MD {et_md:.4f}, no-slip {et_ns:.4f}, ref {ref})"


def test_md_full_curve_rms(dt4):
    """Transition + gross-sliding regime: MD must be at least as good as the
    no-slip gate (RMS < 0.03 at >= 9 deg); measured 0.017 at dt/4."""
    et_ref, _ = load_reference()
    pts = [(a, v) for a, v in et_ref if a >= 9.0]
    sim = np.array([run_oblique(a, BETA, model="hertz_md", dt=dt4)[0]
                    for a, _ in pts])
    ref = np.array([v for _, v in pts])
    rms = math.sqrt(np.mean((sim - ref) ** 2))
    assert rms < 0.025, f"MD e_t RMS (>=9deg) vs Kharaz = {rms:.4f}"


def test_md_gross_sliding_analytic(dt4):
    """Source-independent: gross sliding obeys e_t = 1 - mu(1+e_n)cot(theta)
    (Maw regime III) — same anchor as the no-slip test."""
    mu, e_n = 0.092, 0.98
    for theta in (50.0, 60.0, 70.0, 80.0):
        analytic = 1.0 - mu * (1.0 + e_n) / math.tan(math.radians(theta))
        sim = run_oblique(theta, BETA, model="hertz_md", dt=dt4)[0]
        assert abs(sim - analytic) < 0.02, (
            f"theta={theta}: MD e_t={sim:.4f} analytic={analytic:.4f}")


def test_md_th3_floor_present_and_forward_harmless():
    """th3 floor (E-13 reverse-AD guard): theta = th3^(1/3) has an unbounded
    adjoint as th3 -> 0, so th3 is floored (not at 0). The floor must sit
    above the fp32 ulp(1.0) noise yet far below the working range, and be
    forward-harmless: in deep gross sliding |T| saturates EXACTLY at the
    Coulomb limit mu*N (the floored residual stiffness is absorbed by the
    cap). The bounded-adjoint check itself is E's G-review (diff_feasibility).
    """
    assert 1.2e-7 < MD_TH3_FLOOR < 1e-4

    R, RHO = 0.01, 2500.0
    M = RHO * 4.0 / 3.0 * math.pi * R ** 3
    E, NU, MU = 1e8, 0.3, 0.5
    delta0 = 1e-5 * R
    y0 = R - delta0
    sim = DEMSolver(n=1, radius=R, mass=M, box_lo=(0, 0, 0),
                 box_hi=(0.2, 0.2, 0.2), model="hertz_md",
                 materials=[{"E": E, "nu": NU, "mu": MU, "ct": 0.0}],
                 mat=[0], wall_material=0, open_faces=(False,) * 6,
                 gravity=(0.0, 0.0, 0.0))
    sim.set_state(x=[[0.1, y0, 0.1]], v=[[0.0, 0.0, 0.0]])
    V, dt = 1.0, 1e-6                 # ds per step >> stick range -> slides
    for _ in range(30):
        x = sim.get_state()[0]
        sim.set_state(x=[[float(x[0][0]), y0, 0.1]], v=[[V, 0.0, 0.0]])
        sim.step(dt)
    fx = float(sim.f.numpy()[0][0])
    n_el = float(sim.md_aux.numpy()[0][0][2])
    assert math.isfinite(fx)
    assert abs(abs(fx) - MU * n_el) < 1e-4 * MU * n_el, \
        f"gross-sliding |T| must saturate at mu*N: {abs(fx):.4e} vs {MU*n_el:.4e}"


def test_md_negative_rebound_window():
    """The Mindlin signature survives the MD branches: contact-point
    velocity reversal (negative rebound angle) in the 10-30 deg window."""
    ra = {a: run_oblique(a, BETA, model="hertz_md")[1]
          for a in (10, 15, 20, 25, 30)}
    assert ra[15] < 0 and ra[20] < 0 and ra[25] < 0, ra
    assert min(ra.values()) < -4.0, f"min rebound {min(ra.values()):.2f} deg"
    assert run_oblique(50, BETA, model="hertz_md")[1] > 20.0
    assert run_oblique(5, BETA, model="hertz_md")[1] > 0.0


# ---------------------------------------------------------------------------
# state management: lazy allocation + checkpoint roundtrip
# ---------------------------------------------------------------------------

def test_md_state_lazy_allocation():
    """Default models keep 1x1 dummy MD arrays (memory-identical paths)."""
    kw = dict(n=4, radius=0.01, mass=1e-3, box_lo=(0, 0, 0),
              box_hi=(1, 1, 1), open_faces=(False,) * 6)
    dry = DEMSolver(model="hertz", e_star=1e8, nu=0.3, **kw)
    assert dry.md_aux.shape == (1, 1) and dry.md_dir.shape == (1, 1)
    md = DEMSolver(model="hertz_md", e_star=1e8, nu=0.3, **kw)
    assert md.md_aux.shape == (4, md.k_slots)
    assert md.model == MODEL_HERTZ_MD


def test_md_checkpoint_roundtrip(tmp_path):
    """fmt6: MD turning-point memory persists; a reloaded sim continues
    bit-identically with the original (same positions/velocities/forces)."""
    R, RHO = 0.0025, 4000.0
    M = RHO * 4.0 / 3.0 * math.pi * R ** 3
    sim = DEMSolver(n=1, radius=R, mass=M, box_lo=(0, 0, 0),
                 box_hi=(0.2, 0.2, 0.2), model="hertz_md",
                 materials=[{"E": 380e9, "nu": 0.23, "beta": BETA,
                             "mu": 0.092, "ct": 0.0},
                            {"E": 70e9, "nu": 0.25, "beta": BETA,
                             "mu": 0.092, "ct": 0.0}],
                 mat=[0], wall_material=1, open_faces=(False,) * 6,
                 gravity=(0.0, 0.0, 0.0))
    th = math.radians(15.0)
    sim.set_state(x=[[0.1, R * 0.999, 0.1]],
                  v=[[3.9 * math.sin(th), -3.9 * math.cos(th), 0.0]])
    dt = _dt()
    for _ in range(18):            # mid-contact (full contact ~50 steps);
        sim.step(dt)               # past separation prune would zero MD state
    assert float(np.abs(sim.md_aux.numpy()).max()) > 0.0, \
        "MD state should be non-trivial mid-contact"
    p = str(tmp_path / "md_ckpt")
    sim.save(p)
    sim2 = DEMSolver.load(p)
    assert np.array_equal(sim2.md_aux.numpy(), sim.md_aux.numpy())
    assert np.array_equal(sim2.md_dir.numpy(), sim.md_dir.numpy())
    for s in (sim, sim2):
        for _ in range(120):
            s.step(dt)
    x1, v1 = sim.get_state()
    x2, v2 = sim2.get_state()
    assert np.array_equal(x1, x2) and np.array_equal(v1, v2), \
        "restart must continue bit-identically (T0-16 discipline)"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
