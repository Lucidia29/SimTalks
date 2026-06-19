"""Solver ABI contract tests (Phase 1 — protect the project's central contract).

The Solver ABI (simtalks/core/solver.py) is where the orchestrator and agents
dispatch: they read ``capabilities()`` (typed, machine-readable) and construct
through ``from_spec()``. These tests lock that contract directly:

  1. the typed capability models stay strict (extra=forbid + required
     safety-critical fields), so a typo'd or dishonest claim fails loud;
  2. the two adopted domains (DEM, MBD) describe themselves honestly —
     ``observe()`` is exactly the set declared in ``capabilities().observables``,
     and advance()/from_spec()/spec_schema() behave;
  3. forward.build() really constructs DEM through the ABI factory.
"""
import numpy as np
import pytest

from simtalks.core.solver import (
    ABI_VERSION, Capabilities, FieldSpec, ObservableSpec,
    Solver, SteppableSolver,
)


# --- 1. typed capability models are strict ----------------------------------

def _min_caps():
    # the four fields with no default: domain, method, state_access, deterministic
    return dict(domain="particle", method="dem", state_access="full",
                deterministic=True)


def test_capabilities_baseline_ok():
    c = Capabilities(**_min_caps())
    assert c.abi_version == ABI_VERSION


def test_capabilities_rejects_unknown_field():
    with pytest.raises(Exception):
        Capabilities(**_min_caps(), steppabel=True)        # typo => extra=forbid


@pytest.mark.parametrize("drop", ["domain", "method", "state_access", "deterministic"])
def test_capabilities_requires_fields_without_default(drop):
    # domain/method identify the solver; state_access/deterministic are
    # safety-critical — none may be silently defaulted.
    kw = _min_caps()
    del kw[drop]
    with pytest.raises(Exception):
        Capabilities(**kw)


def test_fieldspec_and_observablespec_strict():
    FieldSpec(name="f", location="face", quantity="force", unit="N")
    with pytest.raises(Exception):
        FieldSpec(name="f", location="face", quantity="force", unit="N",
                  directon="read")                          # typo
    ObservableSpec(name="o", unit="J")
    with pytest.raises(Exception):
        ObservableSpec(name="o", unit="J", host_readbck=True)   # typo


# --- 2. DEM domain implements the ABI honestly ------------------------------

def _dem():
    from simtalks.particle import DEMSolver
    return DEMSolver(n=1, radius=0.01, mass=1.0, box_lo=(0, 0, 0),
                     box_hi=(1, 1, 1), open_faces=(False,) * 6)


def test_dem_capabilities_typed():
    caps = _dem().capabilities()
    assert isinstance(caps, Capabilities)
    assert (caps.domain, caps.method) == ("particle", "dem")
    assert caps.deterministic is True            # cpu path is deterministic
    caps.model_dump()                            # must be machine-serialisable


def test_dem_observe_is_exactly_the_declared_set():
    s = _dem()
    for o in s.capabilities().observables:
        s.observe(o.name)                        # every declared name resolves
    with pytest.raises(KeyError):
        s.observe("not_a_real_observable")


def test_dem_steppable_factory_and_schema():
    s = _dem()
    assert isinstance(s, Solver) and isinstance(s, SteppableSolver)
    t0 = s.time
    s.advance(1e-6)
    assert s.time > t0                           # advance really steps
    assert set(s.spec_schema()["required"]) == {"n", "radius", "mass",
                                                 "box_lo", "box_hi"}
    from simtalks.particle import DEMSolver
    s2 = DEMSolver.from_spec({"n": 2, "radius": 0.02, "mass": 0.5,
                              "box_lo": (0, 0, 0), "box_hi": (1, 1, 1),
                              "open_faces": (False,) * 6})
    assert s2.n == 2


# --- 3. MBD domain implements the ABI honestly ------------------------------

def _mbd():
    from simtalks.multibody import MBDSolver
    m = MBDSolver(gravity=(0.0, -9.81, 0.0))
    m.add_body(mass=1.0, inertia=[1.0, 1.0, 1.0], x=(0.0, 1.0, 0.0))
    m.finalize()
    return m


def test_mbd_capabilities_typed_and_honest():
    caps = _mbd().capabilities()
    assert isinstance(caps, Capabilities)
    assert (caps.domain, caps.method) == ("multibody", "mbd")
    assert caps.state_access == "observable"     # no set_state/save/load
    assert caps.precision == "fp64"
    caps.model_dump()


def test_mbd_observe_is_exactly_the_declared_set():
    m = _mbd()
    for o in m.capabilities().observables:
        m.observe(o.name)
    with pytest.raises(KeyError):
        m.observe("not_a_real_observable")


def test_mbd_steppable_and_factory():
    m = _mbd()
    assert isinstance(m, Solver) and isinstance(m, SteppableSolver)
    t0 = m.time
    m.advance(1e-3)
    assert m.time > t0
    from simtalks.multibody import MBDSolver
    m2 = MBDSolver.from_spec({"gravity": (0, -1, 0), "baumgarte_factor": 0.3})
    assert m2.baumgarte_factor == 0.3


# --- 4. forward.build() constructs DEM through the ABI factory ---------------

def _base_scene():
    R, RHO = 0.005, 2500.0
    return {
        "description": "abi factory test",
        "materials": [{"name": "glass", "density": RHO, "kn": 1e4, "cn": 1.0,
                       "friction": 0.4, "rolling_friction": 0.1}],
        "domain": {"lo": (0, 0, 0), "hi": (0.3, 0.5, 0.3),
                   "wall_material": "glass", "open_faces": [False] * 6},
        "particles": [{"kind": "explicit", "material": "glass", "radius": R,
                       "positions": [(0.15, 0.05, 0.15)]}],
        "solver": {"duration": 0.05, "gravity": (0, -9.81, 0)},
    }


def test_forward_build_constructs_via_from_spec(monkeypatch):
    from simtalks.schema import Scene
    import simtalks.forward as fwd
    from simtalks.particle import DEMSolver

    calls = {"n": 0}
    orig = DEMSolver.__dict__["from_spec"].__func__   # underlying classmethod fn

    def spy(cls, spec, *, device=None):
        calls["n"] += 1
        return orig(cls, spec, device=device)

    monkeypatch.setattr(DEMSolver, "from_spec", classmethod(spy))
    sim, _ = fwd.build(Scene.model_validate(_base_scene()))
    assert calls["n"] == 1, "forward.build did not go through DEMSolver.from_spec"
    assert isinstance(sim, DEMSolver)


# --- 5. observable set/shape drift guards -----------------------------------
# Lock the exact declared observable set (so adding/removing one without intent
# fails loud), forbid duplicate names, and check observe() returns match the
# declared ObservableSpec.shape — together this pins observe() <-> capabilities().

def _assert_observables(solver, expected_names):
    obs = solver.capabilities().observables
    names = [o.name for o in obs]
    assert len(names) == len(set(names)), f"duplicate observable name(s): {names}"
    assert set(names) == expected_names, f"observable set drift: {set(names)}"
    for o in obs:
        v = solver.observe(o.name)
        if tuple(o.shape) == ():
            float(v)                                 # must be scalar-like
        else:
            assert np.asarray(v).shape == tuple(o.shape), (o.name, np.asarray(v).shape)


def test_dem_observables_exact_set_and_shapes():
    _assert_observables(_dem(), {
        "kinetic_energy", "potential_energy", "total_energy",
        "linear_momentum", "angular_momentum",
        "time", "nsteps", "slot_overflow", "removed",
    })


def test_mbd_observables_exact_set_and_shapes():
    _assert_observables(_mbd(), {
        "kinetic_energy", "potential_energy", "total_energy",
        "time", "constraint_violation",
    })
