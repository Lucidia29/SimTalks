"""Scene JSON wiring for multi-sphere clumps."""

import json

import numpy as np
import pytest

from simtalks.schema import Scene, json_schema
from simtalks.forward import run

R = 0.01
RHO = 2500.0


def _base_scene(**over):
    d = {
        "description": "clump scene wiring",
        "materials": [{"name": "glass", "density": RHO, "kn": 1e4,
                       "cn": 1.0, "friction": 0.4,
                       "rolling_friction": 0.05}],
        "domain": {"lo": (0, 0, 0), "hi": (0.3, 0.3, 0.3),
                   "wall_material": "glass", "open_faces": [False] * 6},
        "clump_templates": [
            {"name": "db", "shape": "dumbbell", "radius": R,
             "separation": 0.03},
        ],
        "particles": [
            {"kind": "clump", "template": "db", "material": "glass",
             "positions": [(0.08, 0.15, 0.15), (0.18, 0.15, 0.15)]},
        ],
        "solver": {"duration": 2e-4, "dt": 1e-5, "gravity": (0, 0, 0)},
        "output": {"formats": []},
    }
    d.update(over)
    return d


def test_clump_schema_roundtrip_and_export():
    scene = _base_scene(
        clump_templates=[
            {"name": "line", "shape": "linear", "radius": R, "n": 3,
             "overlap": 0.1},
            {"name": "skew", "shape": "explicit",
             "offsets": [(0.0, 0.0, 0.0), (0.02, 0.0, 0.0),
                         (0.0, 0.02, 0.0)],
             "radii": [R, R, 0.008]},
        ],
        particles=[
            {"kind": "clump", "template": "line", "material": "glass",
             "positions": [(0.08, 0.15, 0.15)],
             "orientations": [[0.0, 0.0, 0.0, 1.0]]},
            {"kind": "clump", "template": "skew", "material": "glass",
             "positions": [(0.18, 0.15, 0.15)]},
        ],
    )
    sc = Scene.model_validate(scene)
    rt = Scene.model_validate_json(sc.model_dump_json())
    assert [t.name for t in rt.clump_templates] == ["line", "skew"]
    assert [p.kind for p in rt.particles] == ["clump", "clump"]
    assert "clump_templates" in json.dumps(json_schema())


def test_clump_scene_rejects_bad_refs_and_shape_args():
    bad_template = _base_scene()
    bad_template["particles"][0]["template"] = "missing"
    with pytest.raises(Exception, match="unknown clump template"):
        Scene.model_validate(bad_template)

    bad_material = _base_scene()
    bad_material["particles"][0]["material"] = "steel"
    with pytest.raises(Exception, match="steel"):
        Scene.model_validate(bad_material)

    bad_linear = _base_scene(
        clump_templates=[
            {"name": "line", "shape": "linear", "radius": R},
        ],
        particles=[
            {"kind": "clump", "template": "line", "material": "glass",
             "positions": [(0.08, 0.15, 0.15)]},
        ],
    )
    with pytest.raises(Exception, match="linear clump template needs n"):
        Scene.model_validate(bad_linear)


def test_runner_binds_clump_source_members_rigidly():
    scene = Scene.model_validate(_base_scene())
    report, sim = run(scene, return_sim=True)
    assert sim.n_clumps == 2
    assert report["final"]["finite"]
    xs = sim.get_state()[0]
    assert abs(np.linalg.norm(xs[1] - xs[0]) - 0.03) < 1e-5
    assert abs(np.linalg.norm(xs[3] - xs[2]) - 0.03) < 1e-5
