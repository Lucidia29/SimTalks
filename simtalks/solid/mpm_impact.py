"""Explicit-dynamics impact solver (MPM) — Phase-0 scaffold.

See docs/MPM_PLAN.md. Target: high-speed impact / projectile penetration into
continuous media via the Material Point Method (explicit APIC/MLS-MPM + damage
material points + multi-material grid contact).

THIS FILE IS A SCAFFOLD, NOT A WORKING SOLVER YET. It contains:
  - MpmMaterial: material constants + derived Lamé params and wave speed (DONE,
    tested).
  - j2_radial_return: single-point von-Mises (J2) perfect-plasticity return
    mapping, pure NumPy (DONE, tested) — this is the golden the future Warp
    constitutive kernel must reproduce (Codex Phase-0 gate #3).
  - MpmImpact: the MPM step loop (reset grid -> P2G -> grid update/BC -> G2P ->
    constitutive) as a DOCUMENTED STUB. Implementing the Warp P2G/G2P transfer +
    grid is the first focused loop session (Phase-0 gates #1 momentum
    conservation, #2 elastic wave speed). Reuse simtalks/solid/fem_explicit.py
    conventions (CFL, atomic-free gather, device-resident arrays, V&V).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MpmMaterial:
    """Isotropic elastic(-plastic) material. yield_stress=None -> elastic only."""
    density: float          # rho [kg/m^3]
    youngs: float           # E [Pa]
    poisson: float          # nu
    yield_stress: float | None = None   # sigma_y [Pa] (von Mises), None = elastic

    @property
    def lame_mu(self) -> float:
        """Shear modulus G = E / (2(1+nu))."""
        return self.youngs / (2.0 * (1.0 + self.poisson))

    @property
    def lame_lambda(self) -> float:
        """Lamé's first parameter lambda = E nu / ((1+nu)(1-2nu))."""
        nu = self.poisson
        return self.youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def p_wave_speed(self) -> float:
        """Longitudinal (P-) wave speed c = sqrt((lambda + 2 mu) / rho).
        Sets the CFL bound dt <= CFL * h / c for the explicit MPM update."""
        return float(np.sqrt((self.lame_lambda + 2.0 * self.lame_mu) / self.density))


def j2_radial_return(sigma_trial: np.ndarray, yield_stress: float):
    """Von-Mises (J2) PERFECT-plasticity radial return of a trial stress tensor.

    sigma_trial: (3,3) symmetric Cauchy stress from the elastic predictor.
    Returns (sigma, dgamma): the returned stress and the (scalar) plastic
    multiplier proxy ||s_trial - s|| / (2 mu) is NOT computed here (perfect
    plasticity, no hardening); dgamma is the deviatoric over-stress fraction
    that was shed, a non-negative measure of plastic activity (0 if elastic).

    The volumetric part is unchanged; the deviator is scaled to the yield
    surface s <- s * sigma_y / sigma_vm when sigma_vm > sigma_y. This is the
    canonical radial return and is the NumPy golden the Warp kernel must match.
    """
    s = sigma_trial - np.trace(sigma_trial) / 3.0 * np.eye(3)
    s_norm = float(np.sqrt(np.tensordot(s, s)))            # ||s|| (Frobenius)
    sigma_vm = float(np.sqrt(1.5) * s_norm)                # von Mises = sqrt(3/2) ||s||
    if sigma_vm <= yield_stress or s_norm == 0.0:
        return sigma_trial.copy(), 0.0
    scale = yield_stress / sigma_vm
    sigma = (np.trace(sigma_trial) / 3.0 * np.eye(3)) + scale * s
    dgamma = (sigma_vm - yield_stress) / yield_stress      # shed over-stress fraction
    return sigma, dgamma


class MpmImpact:
    """Explicit MPM impact solver (SCAFFOLD — step() not implemented yet).

    Phase-0 implementation plan (first focused loop session):
      reset_grid()      -> zero grid mass/momentum/force
      p2g()             -> scatter particle mass/momentum (+APIC affine) to nodes
      grid_update()     -> v = p/m; apply gravity, BCs, (later) multi-material
                           contact; integrate node velocities
      g2p()             -> gather node velocities back; update particle x, v, C,
                           and deformation gradient F
      constitutive()    -> stress from F (corotated/Neo-Hookean elastic; then J2
                           via j2_radial_return; then Johnson-Cook + damage)
    Gates: momentum conservation (uniform translation), elastic wave speed
    c=sqrt((lambda+2mu)/rho) within 3-5%, single-point J2 vs j2_radial_return.
    """

    def __init__(self, material: MpmMaterial, cell_size: float, cfl: float = 0.3):
        self.material = material
        self.h = float(cell_size)
        self.cfl = float(cfl)

    @property
    def dt_cfl(self) -> float:
        """Stable explicit timestep dt = cfl * h / c (+|v| in the moving case)."""
        return self.cfl * self.h / self.material.p_wave_speed

    def step(self, dt: float):                              # pragma: no cover
        raise NotImplementedError(
            "MPM step (P2G/grid/G2P/constitutive) is the Phase-0 implementation "
            "task — see docs/MPM_PLAN.md. This scaffold provides the validated "
            "material derivation and the J2 golden only.")
