"""V&V for the pendular liquid-bridge (simplified Willett) capillary force.

Physics references (see docs/provenance_register.md #19):
  - Force fit:      Willett, Adams, Johnson & Seville, Langmuir 16 (2000) 9396.
  - Rupture dist.:  Lian, Thornton & Adams, J. Colloid Interface Sci. 161
                    (1993) 138.

The model (simtalks.particle.engine.capillary_willett) is the stateless pendular regime:
every particle-particle pair within the rupture distance carries a bridge of
fixed volume `V`. Independent V&V anchors used here:
  1. contact-limit force  F(S=0) = 2 pi R gamma cos(theta)   (max adhesion)
  2. rupture distance      S_c = (1 + theta/2)(V*^1/3 + V*^2/3/10) R
  3. monotonic decay, attractive sign, Newton's third law
  4. cos(theta) scaling of the contact force
  5. dynamic load capacity: a hanging sphere is held iff m g < F(S=0).
Parametric regression sweeps (V/theta/radius-ratio) are Codex's lane
(codex_B01); this file pins the physics.
"""
import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver, FIX_TRANSLATION, FIX_ROTATION


GAMMA = 0.072          # water-air surface tension, N/m
RHO = 2500.0           # kg/m^3


def _willett(S, r1, r2, gamma, V, theta):
    """Analytic simplified-Willett capillary force (>= 0, 0 beyond rupture)."""
    R = 2.0 * r1 * r2 / (r1 + r2)
    Vstar = V / R ** 3
    s_c = (1.0 + 0.5 * theta) * (Vstar ** (1.0 / 3.0)
                                 + Vstar ** (2.0 / 3.0) / 10.0) * R
    if S >= s_c:
        return 0.0, s_c
    Splus = max(S, 0.0) / np.sqrt(4.0 * V / R)
    Fstar = np.cos(theta) / (1.0 + 2.1 * Splus + 10.0 * Splus ** 2)
    return 2.0 * np.pi * R * gamma * Fstar, s_c


def _mass(r):
    return RHO * 4.0 / 3.0 * np.pi * r ** 3


def _measure_force(S, r1=1e-3, r2=1e-3, gamma=GAMMA, V=1e-12, theta=0.0):
    """Net x-force on particle 0 for two spheres at surface separation S.

    p0 at origin, p1 at +x distance (r1+r2+S). For S >= 0 there is no contact
    overlap, so the measured force is purely capillary (attractive => +x)."""
    d = r1 + r2 + S
    sim = DEMSolver(n=2, radius=[r1, r2], mass=[_mass(r1), _mass(r2)],
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e8, nu=0.3, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0),
                 liquid_bridge={'surface_tension': gamma, 'volume': V,
                                'contact_angle': theta})
    sim.x = wp.array(np.array([[0, 0, 0], [d, 0, 0]], dtype=np.float32),
                     dtype=wp.vec3, device=sim.device)
    sim.step(1e-9)
    return sim.f.numpy()


def test_contact_limit_force():
    """F(S=0) = 2 pi R gamma cos(theta) — the independent max-adhesion anchor."""
    r = 1e-3
    f = _measure_force(0.0, r1=r, r2=r, theta=0.0)
    expect = 2.0 * np.pi * r * GAMMA          # R = r for equal spheres
    assert f[0, 0] == pytest.approx(expect, rel=1e-4)
    # Newton's third law
    assert f[1, 0] == pytest.approx(-f[0, 0], rel=1e-5)


def test_attractive_direction():
    """Capillary force pulls the pair together (p0 toward +x where p1 sits)."""
    f = _measure_force(2e-5)
    assert f[0, 0] > 0.0 and f[1, 0] < 0.0


def test_force_separation_matches_willett():
    """Kernel force tracks the analytic Willett curve across the bridge range."""
    r, V, theta = 1e-3, 1e-12, 0.0
    _, s_c = _willett(0.0, r, r, GAMMA, V, theta)
    for S in np.linspace(0.0, 0.95 * s_c, 12):
        f = _measure_force(float(S), r1=r, r2=r, V=V, theta=theta)
        expect, _ = _willett(float(S), r, r, GAMMA, V, theta)
        assert f[0, 0] == pytest.approx(expect, rel=2e-4, abs=1e-9)


def test_rupture_cutoff():
    """Force is finite just inside the rupture distance and exactly 0 outside."""
    r, V, theta = 1e-3, 1e-12, 0.5
    _, s_c = _willett(0.0, r, r, GAMMA, V, theta)
    f_in = _measure_force(0.98 * s_c, r1=r, r2=r, V=V, theta=theta)
    f_out = _measure_force(1.02 * s_c, r1=r, r2=r, V=V, theta=theta)
    assert f_in[0, 0] > 0.0
    assert f_out[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_monotonic_decay():
    """F decreases monotonically from contact to rupture."""
    r, V = 1e-3, 1e-12
    _, s_c = _willett(0.0, r, r, GAMMA, V, 0.0)
    seps = np.linspace(0.0, 0.99 * s_c, 20)
    fs = [_measure_force(float(S), r1=r, r2=r, V=V)[0, 0] for S in seps]
    assert all(fs[i] >= fs[i + 1] - 1e-9 for i in range(len(fs) - 1))
    # the contact plateau is the global maximum
    assert max(fs) == pytest.approx(fs[0], rel=1e-6)


def test_contact_angle_scaling():
    """At contact F ∝ cos(theta) (same R, V)."""
    r = 1e-3
    f0 = _measure_force(0.0, r1=r, r2=r, theta=0.0)[0, 0]
    for theta in (0.3, 0.7, 1.0):
        f = _measure_force(0.0, r1=r, r2=r, theta=theta)[0, 0]
        assert f == pytest.approx(f0 * np.cos(theta), rel=1e-4)


def test_unequal_spheres_effective_radius():
    """Contact force uses the Willett radius R = 2 r1 r2 / (r1 + r2)."""
    r1, r2 = 1e-3, 3e-3
    f = _measure_force(0.0, r1=r1, r2=r2, theta=0.0)
    R = 2.0 * r1 * r2 / (r1 + r2)
    assert f[0, 0] == pytest.approx(2.0 * np.pi * R * GAMMA, rel=1e-4)


def test_disabled_by_default():
    """No liquid_bridge => identical to a dry run (zero capillary force)."""
    r = 1e-3
    sim = DEMSolver(n=2, radius=r, mass=_mass(r),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e8, nu=0.3, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0))
    assert sim.lb_gamma == 0.0 and sim.lb_scmax == 0.0
    # two spheres at a small gap: dry => no force
    sim.x = wp.array(np.array([[0, 0, 0], [2 * r + 1e-5, 0, 0]],
                              dtype=np.float32), dtype=wp.vec3,
                     device=sim.device)
    sim.step(1e-9)
    assert np.allclose(sim.f.numpy(), 0.0)


def test_zero_volume_disables():
    """gamma > 0 but volume = 0 leaves the model off (guard against /0)."""
    r = 1e-3
    sim = DEMSolver(n=2, radius=r, mass=_mass(r),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1), model='hertz',
                 e_star=1e8, nu=0.3, open_faces=(False,) * 6,
                 liquid_bridge={'surface_tension': GAMMA, 'volume': 0.0})
    assert sim.lb_gamma == 0.0


def test_dynamic_load_capacity():
    """A sphere hung from a fixed one is held iff its weight < F(S=0).

    Independent dynamic anchor: the bridge's load capacity equals the
    contact-limit force 2 pi R gamma cos(theta). With light damping the held
    sphere settles at the separation where F(S*) = m g (S* < S_c); an
    over-weight sphere ruptures the bridge and falls (separation > S_c)."""
    r, V, theta = 1e-3, 1e-12, 0.0
    f_max = 2.0 * np.pi * r * GAMMA           # R = r
    _, s_c = _willett(0.0, r, r, GAMMA, V, theta)
    m = _mass(r)

    def run(weight_fraction):
        g = weight_fraction * f_max / m       # so that m g = fraction * F_max
        sim = DEMSolver(n=2, radius=r, mass=m,
                     box_lo=(-0.1, -0.1, -0.1), box_hi=(0.1, 0.1, 0.1),
                     model='hertz', e_star=1e8, nu=0.3, mu=0.0,
                     open_faces=(False,) * 6, gravity=(0.0, -g, 0.0),
                     global_damping=200.0,
                     liquid_bridge={'surface_tension': GAMMA, 'volume': V,
                                    'contact_angle': theta})
        # p0 fixed on top, p1 hanging just below, touching (S=0)
        sim.x = wp.array(np.array([[0, 0, 0], [0, -2 * r, 0]],
                                  dtype=np.float32), dtype=wp.vec3,
                         device=sim.device)
        flags = sim.flags.numpy()
        flags[0] = FIX_TRANSLATION | FIX_ROTATION
        sim.flags = wp.array(flags, dtype=wp.int32, device=sim.device)
        max_sep = 0.0
        for _ in range(4000):
            sim.step(2e-6)
            y = sim.x.numpy()
            sep = abs(y[1, 1] - y[0, 1]) - 2 * r
            max_sep = max(max_sep, sep)
            if sep > 2 * s_c:                 # clearly ruptured, stop early
                break
        return max_sep, sep

    # held: weight at half the load capacity stays bridged (never reaches S_c)
    held_max, _ = run(0.5)
    assert held_max < s_c

    # dropped: weight at twice the load capacity ruptures and keeps falling
    _, drop_final = run(2.0)
    assert drop_final > s_c


def test_checkpoint_roundtrip(tmp_path):
    """save()/load() preserves the liquid-bridge configuration and force."""
    r = 1e-3
    f_before = _measure_force(2e-5, r1=r, r2=r)[0, 0]
    sim = DEMSolver(n=2, radius=r, mass=_mass(r),
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1), model='hertz',
                 e_star=1e8, nu=0.3, open_faces=(False,) * 6,
                 gravity=(0.0, 0.0, 0.0),
                 liquid_bridge={'surface_tension': GAMMA, 'volume': 1e-12,
                                'contact_angle': 0.0})
    p = str(tmp_path / "lb_ckpt")
    sim.save(p)
    sim2 = DEMSolver.load(p)
    assert sim2.lb_gamma == pytest.approx(GAMMA)
    assert sim2.lb_vol == pytest.approx(1e-12)
    assert sim2.lb_scmax == pytest.approx(sim.lb_scmax)
    sim2.x = wp.array(np.array([[0, 0, 0], [2 * r + 2e-5, 0, 0]],
                               dtype=np.float32), dtype=wp.vec3,
                      device=sim2.device)
    sim2.step(1e-9)
    assert sim2.f.numpy()[0, 0] == pytest.approx(f_before, rel=1e-4)
