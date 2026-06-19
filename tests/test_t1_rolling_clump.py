"""T1-10: Rolling clump on inclined plane.

Salomon et al., Data in Brief 53 (2024); Zenodo 10.5281/zenodo.10411062
Two-sphere dumbbell (AR=1.5) on 45-degree incline.  Two regimes tested:
rolling (phi >> phi_lim) and sliding (phi << phi_lim).  Angular velocity
verified against closed-form torque-balance solution using simtalks's own
mass/inertia (no overlap correction, self-consistent check).
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

# --- geometry ---------------------------------------------------------------
R = 0.5              # sphere radius (m)
D_CC = 0.5           # center-to-center distance (m)
RHO = 2650.0         # density (kg/m^3)
M_SPHERE = 4.0 / 3.0 * math.pi * R**3 * RHO   # single sphere mass

# simtalks clump: no overlap correction → total mass = 2 M_sphere
M_CLUMP = 2.0 * M_SPHERE
# I_xx: both sphere centers lie on x-axis through COM → d_perp = 0
I_XX = 2.0 * (2.0 / 5.0 * M_SPHERE * R**2)

# --- contact ----------------------------------------------------------------
E = 60e9             # Young's modulus (Pa)
NU = 0.2
E_STAR = E / (2.0 * (1.0 - NU**2))   # identical materials
BETA_DAMP = 0.69     # heavy damping (~COR 0.05, Tsuji formula)

# --- incline ----------------------------------------------------------------
INCLINE_DEG = 45.0
INCLINE_RAD = math.radians(INCLINE_DEG)
G = 9.81
GY = G * math.sin(INCLINE_RAD)    # downslope (+y)
GZ = -G * math.cos(INCLINE_RAD)   # into floor (-z)

# --- analytical helpers -----------------------------------------------------
ALPHA = 1.0 + M_CLUMP * R**2 / I_XX   # = 3.5 (same as solid sphere)
PHI_LIM = math.degrees(math.atan(math.tan(INCLINE_RAD) / ALPHA))


def _omega_rolling(t):
    """Rolling regime angular velocity (linear in t)."""
    return M_CLUMP * G * math.sin(INCLINE_RAD) * R / (I_XX + M_CLUMP * R**2) * t


def _omega_sliding(mu, t):
    """Sliding regime angular velocity (linear in t)."""
    return M_CLUMP * G * math.cos(INCLINE_RAD) * mu * R / I_XX * t


def _make_sim(mu):
    sim = DEMSolver(
        n=2, radius=R, mass=M_SPHERE,
        box_lo=(0, 0, 0), box_hi=(5, 5, 5),
        model="hertz", e_star=E_STAR, nu=NU,
        beta=BETA_DAMP, mu=mu, mu_r=0.0,
        open_faces=(False,) * 6,
        gravity=(0.0, GY, GZ),
    )
    sim.set_state(
        x=[[1.0, 1.0, R], [1.0 + D_CC, 1.0, R]],
        v=[[0, 0, 0], [0, 0, 0]],
    )
    sim.bind_clumps([0, 0])
    return sim


# ---------------------------------------------------------------------------

class TestRollingClump:
    """T1-10 rolling clump on inclined plane (Salomon et al. 2024)."""

    DT = 1e-5
    T_END = 0.2
    N_STEPS = int(T_END / DT)

    def test_rolling_regime(self):
        """phi=60 deg >> phi_lim: pure rolling, omega_x matches analytical."""
        phi = 60.0
        assert phi > PHI_LIM, f"phi_lim={PHI_LIM:.1f} should be < {phi}"
        mu = math.tan(math.radians(phi))
        sim = _make_sim(mu)

        for _ in range(self.N_STEPS):
            sim.step(self.DT)

        omega_x = abs(sim.c_w.numpy()[0][0])
        expected = abs(_omega_rolling(self.T_END))
        rel_err = abs(omega_x - expected) / expected
        assert rel_err < 0.05, (
            f"rolling: omega_x={omega_x:.4f} vs expected={expected:.4f}, "
            f"err={rel_err:.2%}")

    def test_sliding_regime(self):
        """phi=10 deg < phi_lim: sliding, omega_x from friction torque."""
        phi = 10.0
        assert phi < PHI_LIM, f"phi_lim={PHI_LIM:.1f} should be > {phi}"
        mu = math.tan(math.radians(phi))
        sim = _make_sim(mu)

        for _ in range(self.N_STEPS):
            sim.step(self.DT)

        omega_x = abs(sim.c_w.numpy()[0][0])
        expected = abs(_omega_sliding(mu, self.T_END))
        rel_err = abs(omega_x - expected) / expected
        assert rel_err < 0.05, (
            f"sliding: omega_x={omega_x:.4f} vs expected={expected:.4f}, "
            f"err={rel_err:.2%}")

    def test_regime_transition(self):
        """Rolling angular displacement is independent of phi above phi_lim."""
        omegas = []
        for phi in (30.0, 60.0, 80.0):
            mu = math.tan(math.radians(phi))
            sim = _make_sim(mu)
            for _ in range(self.N_STEPS):
                sim.step(self.DT)
            omegas.append(abs(sim.c_w.numpy()[0][0]))

        spread = (max(omegas) - min(omegas)) / np.mean(omegas)
        assert spread < 0.02, (
            f"rolling omega should be independent of phi: {omegas}, "
            f"spread={spread:.2%}")
