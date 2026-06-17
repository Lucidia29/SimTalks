"""Agent layer: declarative Scene schema + runner end-to-end.

  1. JSON Schema export is well-formed and self-describing;
  2. validation rejects bad scenes with field-addressed errors;
  3. a JSON scene (settling + injector) runs end-to-end and reports sanely;
  4. a bonded-beam scene through the schema reproduces T0-9 physics.
"""

import json
import math

import numpy as np
import pytest

from simtalks.schema import Scene, json_schema
from simtalks.forward import run_json

R = 0.005
RHO = 2500.0


def _base_scene(**over):
    d = {
        "description": "test scene",
        "materials": [{"name": "glass", "density": RHO, "kn": 1e4,
                       "cn": 1.0, "friction": 0.4, "rolling_friction": 0.1}],
        "domain": {"lo": (0, 0, 0), "hi": (0.3, 0.5, 0.3),
                   "wall_material": "glass", "open_faces": [False] * 6},
        "particles": [{"kind": "explicit", "material": "glass", "radius": R,
                       "positions": [(0.15, 0.05, 0.15)]}],
        "solver": {"duration": 0.05, "gravity": (0, -9.81, 0)},
    }
    d.update(over)
    return d


def test_json_schema_export():
    js = json_schema()
    assert js["title"] == "Scene"
    txt = json.dumps(js)
    for needed in ("PackedBed", "PourInjector", "Bonds", "MeshBoundary",
                   "rolling_friction", "schema_version"):
        assert needed in txt, f"schema missing {needed}"


def test_validation_field_errors():
    bad = _base_scene()
    bad["particles"][0]["material"] = "steel"   # unknown reference
    with pytest.raises(Exception, match="steel"):
        Scene.model_validate(bad)

    bad2 = _base_scene()
    bad2["domain"]["hi"] = (0, 0, 0)
    with pytest.raises(Exception, match="domain"):
        Scene.model_validate(bad2)

    bad3 = _base_scene()
    del bad3["materials"][0]["kn"]              # linear model needs kn
    with pytest.raises(Exception, match="kn"):
        Scene.model_validate(bad3)


def test_run_json_end_to_end_injector():
    scene = _base_scene(
        particles=[{"kind": "injector", "material": "glass", "radius": R,
                    "count": 150, "center": (0.15, 0.3, 0.15),
                    "disk_radius": 0.03, "speed": 0.5, "rate": 1500.0}],
        solver={"duration": 0.6, "gravity": (0, -9.81, 0)},
        output={"frame_interval": 0.2, "formats": []},
    )
    rep = run_json(json.dumps(scene))
    assert rep["final"]["finite"]
    assert rep["n_active"] >= 100, f"only {rep['n_active']} injected"
    assert rep["n_particles"] == 150
    assert len(rep["energy_history"]) >= 2


def test_run_json_bonded_beam_matches_t0_9():
    """Same discrete cantilever as T0-9, but built entirely from JSON."""
    n_seg = 11
    bond_kn = 2e9
    positions = [(0.1 + i * 2 * R, 0.5, 0.1) for i in range(n_seg)]
    scene = _base_scene(
        materials=[{"name": "rock", "density": RHO, "kn": 1e4, "cn": 0.5,
                    "friction": 0.5}],
        domain={"lo": (0, 0, 0), "hi": (1, 1, 1), "wall_material": "rock"},
        particles=[{"kind": "explicit", "material": "rock", "radius": R,
                    "positions": positions}],
        bonds={"kn": bond_kn, "sigma_c": 1e30, "tau_c": 1e30},
        solver={"duration": 1.2, "gravity": (0, -9.81, 0),
                "global_damping": 40.0},
    )
    sc = Scene.model_validate(scene)
    from simtalks.forward import build, _auto_dt
    from simtalks.particle.engine import FIX_TRANSLATION, FIX_ROTATION
    sim, _ = build(sc)
    flags = np.zeros(n_seg, dtype=np.int32)
    flags[0] = FIX_TRANSLATION | FIX_ROTATION
    x0 = np.array(positions)
    sim.set_state(x=x0, v=np.zeros((n_seg, 3)), flags=flags)
    dt = _auto_dt(sc, sim)
    for _ in range(int(1.2 / dt)):
        sim.step(dt)
    mass = 4 / 3 * math.pi * R**3 * RHO
    i_b = 0.25 * math.pi * R**4
    s = np.arange(1, n_seg)
    k_theta = bond_kn * i_b
    delta_disc = (mass * 9.81 * R**2 / k_theta) * float(np.sum(s**2 * (2*s-1)))
    delta_disc += mass * 9.81 * float(np.sum(s)) / (0.4 * bond_kn * math.pi * R**2)
    delta_sim = x0[-1][1] - sim.get_state()[0][-1][1]
    assert abs(delta_sim - delta_disc) / delta_disc < 0.05, (
        f"{delta_sim*1e3:.3f} vs {delta_disc*1e3:.3f} mm")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
