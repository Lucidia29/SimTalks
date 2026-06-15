"""Phase-0 gates for the MPM impact solver (simtalks/solid/mpm_impact.py).

Two gates are LIVE now (the scaffold's validated pieces):
  - material wave-speed derivation,
  - single-point J2 radial return vs an independent computation (Codex gate #3).

Two gates are the SPEC for the first implementation session (skipped until the
MPM transfer exists): momentum conservation + elastic longitudinal wave speed.
See docs/MPM_PLAN.md.
"""
import numpy as np
import pytest

from simtalks.solid.mpm_impact import MpmMaterial, MpmImpact, j2_radial_return


def test_material_lame_and_wave_speed():
    """E/nu -> Lamé + P-wave speed c = sqrt((lambda+2mu)/rho)."""
    m = MpmMaterial(density=2700.0, youngs=70e9, poisson=0.3)   # ~aluminium
    assert m.lame_mu == pytest.approx(70e9 / 2.6)
    assert m.lame_lambda == pytest.approx(70e9 * 0.3 / (1.3 * 0.4))
    c = np.sqrt((m.lame_lambda + 2 * m.lame_mu) / 2700.0)
    assert m.p_wave_speed == pytest.approx(c)
    assert 5000.0 < m.p_wave_speed < 7000.0      # Al P-wave ~6.2 km/s sanity


def test_dt_cfl_positive_and_scales():
    m = MpmMaterial(density=2700.0, youngs=70e9, poisson=0.3)
    s = MpmImpact(m, cell_size=1e-3, cfl=0.3)
    assert s.dt_cfl == pytest.approx(0.3 * 1e-3 / m.p_wave_speed)
    assert MpmImpact(m, 2e-3).dt_cfl == pytest.approx(2.0 * MpmImpact(m, 1e-3).dt_cfl)


def test_j2_elastic_below_yield_is_unchanged():
    """A trial stress below yield returns unchanged (no plastic activity)."""
    sig = np.diag([10e6, -5e6, 2e6]).astype(float)
    out, dg = j2_radial_return(sig, yield_stress=100e6)
    assert np.allclose(out, sig)
    assert dg == 0.0


def test_j2_radial_return_to_yield_surface():
    """Above yield: deviator scaled to the von-Mises surface, volumetric part
    preserved, deviatoric DIRECTION preserved (radial return)."""
    sy = 50e6
    # uniaxial trial well above yield -> known von Mises = |s_axial|*... build a
    # clearly-yielding deviatoric state plus a hydrostatic part.
    sig = np.diag([200e6, 20e6, 20e6]).astype(float) + 30e6 * np.eye(3)
    out, dg = j2_radial_return(sig, yield_stress=sy)
    # returned von Mises == yield
    s_out = out - np.trace(out) / 3.0 * np.eye(3)
    vm_out = np.sqrt(1.5 * np.tensordot(s_out, s_out))
    assert vm_out == pytest.approx(sy, rel=1e-10)
    # volumetric (pressure) unchanged
    assert np.trace(out) == pytest.approx(np.trace(sig), rel=1e-12)
    # deviatoric direction unchanged (radial)
    s_in = sig - np.trace(sig) / 3.0 * np.eye(3)
    cos = np.tensordot(s_in, s_out) / (
        np.linalg.norm(s_in) * np.linalg.norm(s_out))
    assert cos == pytest.approx(1.0, abs=1e-10)
    assert dg > 0.0


def test_j2_idempotent_on_surface():
    """Returning an already-on-surface stress is a no-op (within fp)."""
    sy = 50e6
    sig = np.diag([200e6, 20e6, 20e6]).astype(float)
    once, _ = j2_radial_return(sig, sy)
    twice, dg2 = j2_radial_return(once, sy)
    assert np.allclose(once, twice, atol=1.0)      # 1 Pa of 50 MPa
    assert dg2 == pytest.approx(0.0, abs=1e-9)


@pytest.mark.skip(reason="Phase-0 MPM MVP: implement P2G/grid/G2P next session")
def test_uniform_translation_conserves_momentum():
    """SPEC: a block of material points in uniform translation through P2G->G2P
    conserves total linear momentum to ~machine precision."""


@pytest.mark.skip(reason="Phase-0 MPM MVP: implement P2G/grid/G2P next session")
def test_elastic_bar_wave_speed():
    """SPEC: a 1D elastic bar reproduces c=sqrt((lambda+2mu)/rho) within 3-5%."""
