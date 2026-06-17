"""Forward observation model: ground/contact params -> terramechanics scalars.

case-3 single wheel, the fixed-slip soil-bin protocol of simtalks.multibody.diff.rig.
Two scalar observables on the Wong/Bekker families:

  traction   = DP/W at a reference slip (a point on the Wong traction-slip
               curve). The Wong axis.
  sinkage_mm = static lug sinkage at a reference load (Bekker pressure-
               sinkage). The Bekker axis.

Honest S1 boundary (this is why S2 exists): the STATIC sinkage gradients are
quasi-equilibrium and robust — clean signs + finite-difference consistency at
this tractable scale. The DYNAMIC traction gradient is grain-chaos-noise-
limited at the small test scale (a difference of short-window shear averages);
its robust gradient needs either showcase scale (case3_wheel --gpu) or the S2
frozen given-contact-set adjoint evaluated at a settled x* (which sidesteps the
chaos — D2_preresearch). So S1 GATES the Bekker (sinkage) signs and REPORTS
traction without gating its gradient at test scale.

The leaves are DEM *grain* parameters, so the signs follow soil strength, not
a wheel-axle intuition: higher grain friction (mu) and higher grain rolling
friction (mu_r) both raise the bulk shear strength / internal friction angle
(angular-sand behaviour), and stiffer grains (kn) reduce bulk compressibility
— all three therefore REDUCE static sinkage (d(sinkage)/d(leaf) < 0).

Calibration protocol (and why it is cheap + well-posed for FD): the bed is
settled ONCE at the baseline parameters and that configuration is reused as
the initial condition for every parameter perturbation. Only the wheel-soil
interaction run varies with the leaves, so a finite-difference step probes the
contact response from a fixed granular state — the expensive pack+settle is
out of the FD loop, and the observable is a function of the leaves alone (not
of a re-randomised bed). This mirrors the frozen-configuration philosophy of
the S2 adjoint (D2_preresearch): differentiate the response at a fixed x*.

The forward is bitwise-deterministic (the coupled DEM+MBD path is, T0-16), so
observe() called twice on the same inputs returns identical floats — the S1
double-run gate.
"""
import numpy as np

from . import rig as R

# Small calibration rig — sized so a full central-FD Jacobian over 3 leaves is
# minutes on CPU. Absolute numbers are coarse at this scale; S1 gates the
# gradient *infrastructure* (determinism, FD consistency, physical signs), not
# a quantitative Bekker fit (that is the GPU showcase scale, case3_wheel --gpu).
CAL = dict(
    box_lo=(0.0, 0.0, -0.02), box_hi=(0.13, 0.09, 0.02), bed_top=0.028,
    r_p=0.004, dt=2.0e-5, seed=0,
    wheel=dict(wheel_radius=0.028, wheel_width=0.022, n_grousers=8,
               grouser_h=0.005, wheel_mass=0.12),
    wheel_x0=0.065, v_x=0.05,
    slip_ref=0.40,               # the Wong traction point
    slider_traction=0.6,         # load for the traction run
    slider_static=0.6,           # load for the static-sinkage run
    n_run=2000, n_skip=1200,     # traction steady window = steps > n_skip
    n_static=2800, n_static_skip=1700,
)


def settle_bed(params, cfg=CAL, device="cpu", cache_dir=None, verbose=False):
    """Pack + settle the bed ONCE at `params` (baseline). Returns
    (bed_positions, r_p, bed_top_measured). Reused as the fixed IC by every
    observe() call so the pack/settle stays out of the FD loop."""
    bed, r_p = R.make_bed(cfg["box_lo"], cfg["box_hi"], cfg["bed_top"],
                          cfg["r_p"], sand=params.as_sand(), seed=cfg["seed"],
                          device=device, dt=cfg["dt"], settle_time=0.30,
                          cache_dir=cache_dir, verbose=verbose)
    w = cfg["wheel"]["wheel_width"] / 2
    bed_top = R.bed_surface_y(bed, r_p,
                              (cfg["wheel_x0"] - 0.04, cfg["wheel_x0"] + 0.04), w)
    return bed, r_p, bed_top


def _steady(rec, key, t_skip):
    return float(np.mean(rec[key][rec["t"] > t_skip]))


def _drawbar_over_load(params, bed, r_p, bed_top, cfg, omega, slider, device):
    rig = R.build_rig(bed, r_p, box_lo=cfg["box_lo"], box_hi=cfg["box_hi"],
                      bed_top=bed_top, wheel_x0=cfg["wheel_x0"],
                      sand=params.as_sand(), v_x=cfg["v_x"], omega=omega,
                      slider_mass=slider, device=device, **cfg["wheel"])
    rec, _ = R.run_rig(rig, cfg["dt"], cfg["n_run"], sample_every=100)
    t_skip = cfg["dt"] * cfg["n_skip"]
    dp = _steady(rec, "fx", t_skip)
    w_load = _steady(rec, "fy", t_skip)
    return dp / w_load, rig


def observe(params, bed, r_p, bed_top, cfg=CAL, device="cpu"):
    """params (GroundParams) -> {'traction', 'sinkage_mm'} on the fixed bed IC.
    Deterministic (double-run identical)."""
    r_lug = cfg["wheel"]["wheel_radius"] + cfg["wheel"]["grouser_h"]
    # Wong traction point: DP/W at the reference slip
    omega = -cfg["v_x"] / (r_lug * (1.0 - cfg["slip_ref"]))
    traction, _ = _drawbar_over_load(params, bed, r_p, bed_top, cfg, omega,
                                     cfg["slider_traction"], device)

    # Bekker static pressure-sinkage at the reference load
    rig = R.build_rig(bed, r_p, box_lo=cfg["box_lo"], box_hi=cfg["box_hi"],
                      bed_top=bed_top, wheel_x0=cfg["wheel_x0"],
                      sand=params.as_sand(), v_x=0.0, omega=0.0,
                      slider_mass=cfg["slider_static"], device=device,
                      **cfg["wheel"])
    rec, _ = R.run_rig(rig, cfg["dt"], cfg["n_static"], sample_every=100)
    t_skip = cfg["dt"] * cfg["n_static_skip"]
    sinkage_mm = 1e3 * float(np.mean(
        R.lug_sinkage(rig, rec["y_w"][rec["t"] > t_skip])))
    return {"traction": traction, "sinkage_mm": sinkage_mm}


OBSERVABLES = ("traction", "sinkage_mm")

# d(observable)/d(leaf) sign expectations.
#   +1/-1 = gated sign anchor (robust at the test scale).
#   None  = reported, not gated at test scale.
# GATED = the Bekker static-sinkage axis: every soil-strengthening / -stiffening
# grain parameter REDUCES static sinkage, so all three are negative. The Wong
# (traction) gradients are grain-chaos-noise-limited at this scale -> reported,
# not gated (S2 frozen adjoint / showcase scale denoises them; see module doc).
EXPECTED_SIGN = {
    ("sinkage_mm", "kn"):   -1,   # stiffer grains  -> less compressible bed
    ("sinkage_mm", "mu"):   -1,   # grain friction  -> higher shear strength
    ("sinkage_mm", "mu_r"): -1,   # grain roll-fric -> higher friction angle
    ("traction", "mu"):     None,
    ("traction", "mu_r"):   None,
    ("traction", "kn"):     None,
}
