"""Central finite-difference Jacobian over the calibratable leaves — the S1
golden reference.

S1-prep has no analytic adjoint yet (that is S2/E). The deliverable is a
trustworthy FD Jacobian d(observable)/d(leaf): the reference E's frozen
given-contact-set adjoint will later be checked against (the same way D2's
adjoint is checked vs Codex's FD, loop_dfem/tasks/codex_D2_fd.md). Codex runs
an independent FD double-blind; the two FD implementations must agree, which
certifies the golden before any adjoint exists.

Central FD with a relative step (the leaves span decades: kn~1e4, mu~1,
mu_r~0.1). Granular observables are noisy, so "consistency" here is judged the
way it is robust for chaotic forwards: the gated entry's SIGN must be stable
across h (not flip), and the one clean quasi-equilibrium anchor
(sinkage_mm/mu) must converge in magnitude. Raw magnitude rtol is reported for
every entry as a diagnostic. mu is set-changing (D2_preresearch §2) — FD
captures the *total* derivative including stick/slip moves, so it is the
correct ground truth here; a frozen adjoint would leak there (an S2 concern).
"""
import numpy as np

from .observe import observe, OBSERVABLES, EXPECTED_SIGN
from .params import LEAVES

# the cleanest quasi-equilibrium anchor: magnitude must converge across h
CLEAN_ANCHOR = ("sinkage_mm", "mu")


def fd_jacobian(params, bed, r_p, bed_top, cfg, h_rel=1e-2, device="cpu"):
    """Central-FD Jacobian {observable: {leaf: d_obs/d_leaf}} at h_rel.
    Uses the actual (post-clamp) leaf values for the denominator so a leaf
    pinned at a bound still yields a correct step."""
    jac = {o: {} for o in OBSERVABLES}
    steps = {}
    for leaf in LEAVES:
        p_plus = params.perturbed(leaf, +h_rel)
        p_minus = params.perturbed(leaf, -h_rel)
        denom = getattr(p_plus, leaf) - getattr(p_minus, leaf)
        o_plus = observe(p_plus, bed, r_p, bed_top, cfg, device)
        o_minus = observe(p_minus, bed, r_p, bed_top, cfg, device)
        steps[leaf] = denom
        for o in OBSERVABLES:
            jac[o][leaf] = (o_plus[o] - o_minus[o]) / denom
    return jac, steps


def check_signs(jac):
    """{(obs,leaf): ok} for the sign-anchored (gated) entries only."""
    return {(o, leaf): int(np.sign(jac[o][leaf])) == want
            for (o, leaf), want in EXPECTED_SIGN.items() if want is not None}


def fd_consistency(params, bed, r_p, bed_top, cfg, h_rels=(1.5e-2, 7e-3),
                   device="cpu"):
    """fd_jacobian at several h_rel + a robustness report. Returns
    (per_h, report) where report has:
      rtol             {(obs,leaf): max adjacent relative change}  (diagnostic)
      sign_stable      every gated entry keeps one sign across all h  (robust)
      clean_anchor_rtol  magnitude rtol of CLEAN_ANCHOR  (must converge)
      consistent       sign_stable and clean_anchor_rtol < 0.2
    """
    per_h = [fd_jacobian(params, bed, r_p, bed_top, cfg, h, device)[0]
             for h in h_rels]
    rtol = {}
    for o in OBSERVABLES:
        for leaf in LEAVES:
            vals = [jh[o][leaf] for jh in per_h]
            scale = max(abs(v) for v in vals)
            rtol[(o, leaf)] = 0.0 if scale < 1e-12 else max(
                abs(vals[k + 1] - vals[k]) / scale
                for k in range(len(vals) - 1))
    gated = [k for k, s in EXPECTED_SIGN.items() if s is not None]
    sign_stable = all(
        len({int(np.sign(jh[o][leaf])) for jh in per_h}) == 1
        for (o, leaf) in gated)
    o, leaf = CLEAN_ANCHOR
    clean_rtol = rtol[(o, leaf)]
    report = dict(rtol=rtol, sign_stable=sign_stable,
                  clean_anchor_rtol=clean_rtol,
                  consistent=bool(sign_stable and clean_rtol < 0.2))
    return per_h, report
