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
    g = (4, 4, 4)
    s = MpmImpact(m, grid_dims=g, cell_size=1e-3, cfl=0.3)
    assert s.dt_cfl == pytest.approx(0.3 * 1e-3 / m.p_wave_speed)
    assert (MpmImpact(m, g, cell_size=2e-3).dt_cfl
            == pytest.approx(2.0 * MpmImpact(m, g, cell_size=1e-3).dt_cfl))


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


def test_uniform_translation_conserves_momentum():
    """A block of material points in uniform translation through P2G->grid->G2P
    conserves total mass exactly and total linear momentum to ~fp precision."""
    mat = MpmMaterial(density=1000.0, youngs=1e6, poisson=0.3)
    s = MpmImpact(mat, grid_dims=(24, 24, 24), cell_size=0.02, gravity=(0, 0, 0))
    s.seed_block((0.1, 0.1, 0.1), (0.3, 0.3, 0.3), ppc_axis=2,
                 velocity=(0.5, -0.2, 0.1))
    m0, p0 = s.total_mass(), s.total_momentum()
    dt = 0.4 * s.dt_cfl
    for _ in range(60):
        s.step(dt)
    assert abs(s.total_mass() - m0) <= 1e-10 * m0
    rel = np.linalg.norm(s.total_momentum() - p0) / np.linalg.norm(p0)
    assert rel < 1e-5, f"momentum drift {rel:.2e}"
    assert np.isfinite(s.positions()).all()


def test_rigid_translation_no_spurious_strain():
    """Pure uniform translation has zero velocity gradient -> APIC C stays 0 ->
    F stays I (no spurious strain/stress). Guards the F=(I+dt C)F update."""
    mat = MpmMaterial(density=1000.0, youngs=1e6, poisson=0.3)
    s = MpmImpact(mat, grid_dims=(24, 24, 24), cell_size=0.02)
    s.seed_block((0.1, 0.1, 0.1), (0.3, 0.3, 0.3), ppc_axis=2,
                 velocity=(0.5, 0.0, 0.0))
    dt = 0.4 * s.dt_cfl
    for _ in range(60):
        s.step(dt)
    s.check_bounds()                       # stayed full-stencil
    F = s.F.numpy()
    assert np.abs(F - np.eye(3)).max() < 1e-5, "spurious strain under translation"


def test_check_bounds_catches_edge_particles():
    """Particles in the boundary band (stencil leaves the grid) fail loud rather
    than silently losing mass (Codex review #1)."""
    mat = MpmMaterial(density=1000.0, youngs=1e6, poisson=0.3)
    s = MpmImpact(mat, grid_dims=(12, 12, 12), cell_size=0.02)   # grid [0,0.24]
    s.seed_block((0.0, 0.0, 0.0), (0.04, 0.04, 0.04), ppc_axis=2)  # at the edge
    with pytest.raises(RuntimeError):
        s.check_bounds()


def test_elastic_wave_speed():
    """A 1D elastic bar reproduces the longitudinal wave speed. With nu=0 the
    P-wave c=sqrt((lambda+2mu)/rho) equals the bar wave sqrt(E/rho), decoupling
    it from lateral confinement. A velocity-step (Riemann) launches a front into
    the at-rest half; its measured speed matches c within ~5%."""
    rho, E = 1000.0, 1e6
    mat = MpmMaterial(density=rho, youngs=E, poisson=0.0)
    c_an = np.sqrt(E / rho)
    h, xmid, v0 = 0.01, 0.45, 0.05

    def vel(pos):
        out = np.zeros_like(pos)
        out[:, 0] = np.where(pos[:, 0] < xmid, v0, 0.0)
        return out

    s = MpmImpact(mat, grid_dims=(95, 8, 8), cell_size=h)
    s.seed_block((0.05, 0.03, 0.03), (0.85, 0.05, 0.05), ppc_axis=2, velocity=vel)
    x0 = s.positions()[:, 0].copy()
    rest = x0 > xmid                       # initially-at-rest half
    dt = 0.4 * s.dt_cfl
    nsteps = int(0.009 / dt)
    for _ in range(nsteps):
        s.step(dt)
    vx = s.velocities()[:, 0]
    disturbed = rest & (np.abs(vx) > 0.25 * v0)
    assert disturbed.sum() > 0
    front = x0[disturbed].max()            # how far the wave entered the rest half
    c = (front - xmid) / (nsteps * dt)
    err = abs(c - c_an) / c_an
    assert err < 0.05, f"wave speed {c:.2f} vs analytic {c_an:.2f} ({err:.1%})"
