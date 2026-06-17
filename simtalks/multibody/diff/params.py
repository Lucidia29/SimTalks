"""Calibratable ground/contact parameters — the differentiable leaves.

S1-prep makes the terramechanics-relevant contact parameters a clean,
bounded, perturbable leaf vector. S1 validates the forward observables and
the finite-difference Jacobian over these leaves (with a Codex double-blind
FD golden); the analytic adjoint that consumes the same leaves is S2 (E,
reusing the given-contact-set frozen-adjoint recipe in
loop_dfem/spec/D2_preresearch.md).

These are DEM *grain* parameters, so their signs follow the soil's bulk
strength/stiffness, not a wheel-axle intuition. The S1 sign gate is the
Bekker static-sinkage axis, where all three have an unambiguous sign:

  kn    grain normal stiffness   -> less bulk compressibility.
  mu    grain sliding friction   -> higher bulk shear strength / friction angle.
  mu_r  grain rolling friction   -> higher friction angle (suppresses rolling,
                                    angular-sand behaviour).

All three STRENGTHEN/STIFFEN the bed, so all three REDUCE static sinkage:
d(sinkage)/d(kn,mu,mu_r) < 0 (the gated anchors). The Wong traction gradient
is reported but not gated at the small test scale (grain-chaos-noise-limited;
see observe.py).

mu / position / radius are "set-changing" axes (D2_preresearch §2): a frozen
contact-set adjoint leaks on them at cone/contact boundaries. S1's FD golden
is the *total* derivative (it sees set changes), so it is the correct
reference; the leakage is an S2 adjoint concern, documented there, not here.
"""
from dataclasses import dataclass, replace

import numpy as np

LEAVES = ("kn", "mu", "mu_r")

# calibration bounds (also the FD safety box: a perturbed leaf stays positive
# and physical). Plenty wide for a sign/golden check, not a tight prior.
BOUNDS = {"kn": (5.0e3, 1.0e5), "mu": (0.05, 1.2), "mu_r": (0.0, 0.5)}


@dataclass(frozen=True)
class GroundParams:
    """Contact parameters for the terramechanics bed. Leaves (kn, mu, mu_r)
    are calibrated; kt tracks kn (kt = kt_ratio * kn), the rest are fixed."""
    kn: float = 2.0e4
    mu: float = 0.6
    mu_r: float = 0.15
    cn: float = 1.0
    ct: float = 0.5
    kt_ratio: float = 0.285        # SAND default kt/kn ~ 2/7
    model: str = "linear"

    def to_vector(self):
        """The leaf vector, in LEAVES order."""
        return np.array([getattr(self, n) for n in LEAVES], dtype=float)

    def with_vector(self, v):
        return replace(self, **{n: float(v[i]) for i, n in enumerate(LEAVES)})

    def perturbed(self, name, h_rel):
        """Copy with leaf `name` scaled by (1 + h_rel), clamped to BOUNDS.
        Relative step keeps the FD well-scaled across the kn/mu/mu_r decades."""
        lo, hi = BOUNDS[name]
        val = float(np.clip(getattr(self, name) * (1.0 + h_rel), lo, hi))
        return replace(self, **{name: val})

    def as_sand(self):
        """The contact spec dict consumed by simtalks.multibody.diff.rig (make_bed /
        build_rig **sand)."""
        return dict(model=self.model, kn=self.kn, cn=self.cn,
                    kt=self.kt_ratio * self.kn, ct=self.ct,
                    mu=self.mu, mu_r=self.mu_r)
