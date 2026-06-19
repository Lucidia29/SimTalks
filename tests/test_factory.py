"""Factory (continuous generation) tests — P1 second hard-core.

  1. mass_rate mode: injected mass tracks the kg/s target; ledger consistent;
  2. [start_time, end_time] window: closed factory neither spawns nor
     accumulates quota;
  3. recycling: own particles deleted through an open face re-enter the
     pool — total throughput beats the pool size with a bounded live count;
  4. REMOVED flag semantics: outflow sets INACTIVE|REMOVED, parking sets
     only INACTIVE, recycling clears REMOVED;
  5. scene-level: recycling factory + mass-rate factory through run_json,
     report carries injectors/removed telemetry, no spurious warnings;
  6. determinism: the full step+update loop is bitwise reproducible;
  7. validation: rate/mass_rate exactly-one at both API and schema level.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, INACTIVE, REMOVED
from simtalks.particle.generate import DiskInjector, park_inactive
from simtalks.schema import Scene
from simtalks.forward import run_json

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e4
CN = 2.0 * 0.3 * math.sqrt(KN * MASS / 2.0)


def _sim(n, open_faces=(False,) * 6, box=0.3, box_h=0.6):
    return DEMSolver(n=n, radius=R, mass=MASS, box_lo=(0, 0, 0),
                  box_hi=(box, box_h, box), model="linear", kn=KN, cn=CN,
                  ct=CN, mu=0.4, open_faces=open_faces,
                  gravity=(0.0, -9.81, 0.0))


def test_mass_rate_accuracy():
    n = 400
    sim = _sim(n)
    park_inactive(sim, range(n))
    target = 600.0 * MASS                  # mass-equivalent of 600 p/s
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.0, mass_rate=target, particle_radius=R,
                       seed=2)
    dt = 2e-5
    for _ in range(int(0.5 / dt)):
        sim.step(dt)
        inj.update(sim.time, dt)
    expect = target * 0.5
    assert abs(inj.injected_mass - expect) / expect < 0.15, (
        f"injected mass {inj.injected_mass:.4g} vs target {expect:.4g}")
    assert inj.injected_mass == pytest.approx(inj.injected * MASS, rel=1e-5)


def test_factory_schedule_window():
    n = 200
    sim = _sim(n)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.0, rate=1000.0, particle_radius=R, seed=3,
                       start_time=0.1, end_time=0.2)
    dt = 2e-5
    injected_before_open = 0
    for _ in range(int(0.3 / dt)):
        sim.step(dt)
        inj.update(sim.time, dt)
        if sim.time < 0.1:
            injected_before_open = max(injected_before_open, inj.injected)
    assert injected_before_open == 0, "factory spawned before start_time"
    expect = 1000.0 * 0.1                  # open for 0.1 s
    assert abs(inj.injected - expect) / expect < 0.2, (
        f"injected {inj.injected}, expected ~{expect:.0f} in the window")


def test_factory_recycles_through_open_floor():
    n = 60
    of = (False, False, True, False, False, False)     # y-lo open
    sim = _sim(n, open_faces=of)
    park_inactive(sim, range(n))
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.5, rate=2000.0, particle_radius=R, seed=4,
                       recycle=True)
    dt = 2e-5
    for _ in range(int(1.0 / dt)):
        sim.step(dt)
        inj.update(sim.time, dt)
    assert sim.removed_count() > 0
    assert inj.recycled > 0
    assert inj.injected > n, (
        f"recycling should beat the pool size: injected {inj.injected} "
        f"<= pool {n}")
    fl = sim.flags.numpy()
    active = (fl & INACTIVE) == 0
    assert active.sum() <= n               # live count stays bounded
    xs = sim.get_state()[0]
    if active.any():
        assert (xs[active][:, 1] > -2.0 * R).all(), (
            "active particle below the open floor was not removed")
    # REMOVED hygiene: never on a live particle, never on a pooled one,
    # and the pool never accumulates duplicates (re-pooling corruption)
    assert not np.any(((fl & REMOVED) != 0) & ((fl & INACTIVE) == 0))
    assert all((fl[i] & REMOVED) == 0 for i in inj.pool)
    assert len(inj.pool) == len(set(inj.pool))


def test_removed_flag_semantics():
    sim = _sim(3)
    park_inactive(sim, [1, 2])
    fl = sim.flags.numpy()
    assert fl[1] & INACTIVE and not (fl[1] & REMOVED)
    assert fl[0] == 0

    of = (False, False, True, False, False, False)     # y-lo open
    sim2 = _sim(2, open_faces=of)
    sim2.set_state(x=[[0.15, 3 * R, 0.15], [0.15, 0.55, 0.15]],
                   v=[[0.0, -3.0, 0.0], [0.0, 0.0, 0.0]])
    dt = 2e-5
    for _ in range(2000):
        sim2.step(dt)
        if sim2.removed_count() >= 1:
            break
    assert sim2.removed_count() == 1
    fl = sim2.flags.numpy()
    assert (fl[0] & REMOVED) and (fl[0] & INACTIVE)
    assert not (fl[1] & REMOVED)

    # a factory built after outflow must NOT adopt the removed particle...
    inj = DiskInjector(sim2, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.0, rate=100.0, particle_radius=R, seed=1,
                       recycle=True)
    assert 0 not in inj.pool
    # ...but recycling its own removal clears REMOVED and re-pools it
    inj.pool = [0]            # claim ownership
    inj._pool.clear()         # simulate a drained pool
    assert inj._recycle_pool() == 1
    fl = sim2.flags.numpy()
    assert (fl[0] & INACTIVE) and not (fl[0] & REMOVED)
    assert inj.pool == [0]


def test_spawn_clears_stale_contact_history():
    """A recycled particle must be born with an empty contact-history row:
    hi-face wall slots are never geometrically pruned at the parking
    position (infinite-plane test), so spawn clears the row explicitly."""
    import warp as wp
    from simtalks.particle.engine import EMPTY_SLOT
    sim = _sim(2)
    park_inactive(sim, [0, 1])
    ids = sim.ids.numpy()
    ids[0, 0] = -3                          # stale y-hi wall slot
    xi = sim.xi_t.numpy()
    xi[0, 0] = (1e-3, 0.0, 0.0)             # stale tangential spring
    sim.ids = wp.array(ids, dtype=wp.int32, device=sim.device)
    sim.xi_t = wp.array(xi, dtype=wp.vec3, device=sim.device)
    inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                       speed=1.0, rate=1e4, particle_radius=R, seed=1)
    inj.pool = [0, 1]                       # consumed in order: 0 first
    dt = 2e-5
    for _ in range(200):
        sim.step(dt)
        if inj.update(sim.time, dt):
            break
    assert inj.injected >= 1
    assert (sim.ids.numpy()[0] == EMPTY_SLOT).all()
    assert np.all(sim.xi_t.numpy()[0] == 0.0)


def test_bonds_skip_parked_particles():
    """bond_particles must never auto-bond INACTIVE (parked) particles —
    multi-source pools may park at coincident coordinates."""
    sim = _sim(4)
    x = [[0.1, R, 0.1], [0.1 + 2.0 * R, R, 0.1],
         [0.5, 0.55, 0.5], [0.5, 0.55, 0.5]]      # 2,3 parked coincident
    fl = [0, 0, INACTIVE, INACTIVE]
    sim.set_state(x=x, v=[[0.0, 0.0, 0.0]] * 4, flags=fl)
    nb = sim.bond_particles(gap_factor=0.05)
    assert nb == 1, f"expected only the active touching pair, got {nb}"


def _scene(particles, open_faces, duration):
    return {
        "description": "factory test scene",
        "materials": [{"name": "glass", "density": 2500.0, "kn": 1e4,
                       "cn": 0.4, "friction": 0.3}],
        "domain": {"lo": [0, 0, 0], "hi": [0.3, 0.6, 0.3],
                   "wall_material": "glass", "open_faces": open_faces},
        "particles": particles,
        "solver": {"duration": duration, "dt": "auto", "device": "cpu"},
        "output": {"directory": "out/factory_test", "frame_interval": 0.0},
    }


def test_runner_recycling_factory_scene():
    src = {"kind": "injector", "material": "glass", "radius": 0.005,
           "count": 50, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "speed": 1.5, "rate": 1500.0, "recycle": True, "seed": 5}
    of = [False, False, True, False, False, False]     # y-lo open
    rep = run_json(_scene([src], of, duration=0.8))
    assert rep["final"]["finite"]
    assert rep["removed"] > 0
    inj_rep = rep["injectors"][0]
    assert inj_rep["recycled"] > 0
    assert inj_rep["injected"] > 50
    assert not any("still parked" in w for w in rep.get("warnings", [])), (
        "recycling factory must not warn about its by-design parked pool")
    # rate 1500/s is exit-limited here: the shortfall must be REPORTED
    # (recycle suppresses the pool warning, never the demand shortfall)
    assert any("unmet demand" in w for w in rep.get("warnings", [])), (
        "exit-limited recycle factory must report its rate shortfall")


def test_runner_warns_never_opened_factory():
    src = {"kind": "injector", "material": "glass", "radius": 0.005,
           "count": 20, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "speed": 1.0, "rate": 500.0, "start_time": 0.5, "recycle": True,
           "seed": 8}
    rep = run_json(_scene([src], [False] * 6, duration=0.1))
    assert rep["injectors"][0]["injected"] == 0
    assert any("never opened" in w for w in rep.get("warnings", []))


def test_runner_mass_rate_polydisperse_scene():
    target = 0.05                                       # kg/s
    src = {"kind": "injector", "material": "glass",
           "size": {"type": "uniform", "r_min": 0.004, "r_max": 0.006},
           "count": 200, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05,
           "speed": 1.0, "mass_rate": target, "seed": 6}
    rep = run_json(_scene([src], [False] * 6, duration=0.4))
    assert rep["final"]["finite"]
    got = rep["injectors"][0]["injected_mass"]
    expect = target * 0.4
    assert abs(got - expect) / expect < 0.2, (
        f"injected mass {got:.4g} vs mass_rate*duration {expect:.4g}")


def test_factory_deterministic():
    def go():
        sim = _sim(40, open_faces=(False, False, True, False, False, False))
        park_inactive(sim, range(40))
        inj = DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                           speed=1.5, rate=1500.0, particle_radius=R,
                           seed=7, recycle=True)
        dt = 2e-5
        for _ in range(int(0.5 / dt)):
            sim.step(dt)
            inj.update(sim.time, dt)
        return sim.get_state()[0], sim.flags.numpy(), inj.injected
    x1, f1, n1 = go()
    x2, f2, n2 = go()
    assert n1 == n2
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(f1, f2)


def test_injector_rate_xor_mass_rate():
    sim = _sim(4)
    park_inactive(sim, range(4))
    with pytest.raises(ValueError, match="exactly one"):
        DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                     particle_radius=R)
    with pytest.raises(ValueError, match="exactly one"):
        DiskInjector(sim, center=(0.15, 0.5, 0.15), radius=0.06,
                     rate=10.0, mass_rate=1.0, particle_radius=R)


def test_schema_factory_validation():
    base = {"kind": "injector", "material": "glass", "radius": 0.005,
            "count": 10, "center": [0.15, 0.5, 0.15], "disk_radius": 0.05}
    cases = [
        (dict(base), "rate / mass_rate"),                       # neither
        (dict(base, rate=100.0, mass_rate=0.1), "rate / mass_rate"),
        (dict(base, rate=100.0, start_time=0.2, end_time=0.1), "end_time"),
        # disk reach 0.055 pokes above domain top 0.6
        (dict(base, rate=100.0, center=[0.15, 0.58, 0.15]),
         "inside the domain"),
    ]
    for src, msg in cases:
        with pytest.raises(Exception, match=msg):
            Scene.model_validate(_scene([src], [False] * 6, 0.1))


def test_shortfall_reporting_no_silent_truncation():
    """The shortfall predicate must not hide sub-5%-of-demand losses.

    Regression guard for the merge-review blocker: the prior gate
    ``residual / demanded > 0.05`` silently dropped any shortfall under 5%
    of demand on ample-supply scenes (reproduced: 1 of 36 particles, 2.8%),
    violating the project no-silent-truncation rule (cf. ISSUES I-3). Mutation
    test: revert _is_shortfall to the relative gate and the first two assert.
    """
    from simtalks.forward import _is_shortfall
    # the reproduced blocker: 1 particle of 36 demanded (1/36 = 2.8% < 5%)
    assert _is_shortfall(36.0, 1.0000000000000135, 1.0)
    # relative-scaled magnitude: 400 of 10000 (4% < 5%) must NOT be hidden
    assert _is_shortfall(10000.0, 400.0, 1.0)
    # legitimate sub-atom idle: 0.4 of a particle cannot be emitted -> silent
    assert not _is_shortfall(35.4, 0.4, 1.0)
    # mass mode: residual below the lightest pooled particle (atom) idles
    assert not _is_shortfall(10.0, 0.5, 1.0)
    assert _is_shortfall(10.0, 1.5, 1.0)
    # nothing demanded (factory never opened) -> no shortfall here
    assert not _is_shortfall(0.0, 0.0, 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
