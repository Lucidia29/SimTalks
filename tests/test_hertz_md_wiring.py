import copy
import json

import numpy as np
import pytest

from simtalks.forward import run
from simtalks.schema import Scene, json_schema
from simtalks.particle.engine import MODEL_HERTZ_MD

R = 0.005


def _oblique_scene(model="hertz_md", *, material=None):
    mat = {
        "name": "glass",
        "density": 2500.0,
        "young": 1e6,
        "poisson": 0.25,
        "restitution": 0.98,
        "friction": 0.3,
        "ct": 0.0,
    }
    if material is not None:
        mat = material
    return {
        "description": "minimal oblique two-particle hertz_md scene",
        "contact_model": {"type": model},
        "materials": [mat],
        "domain": {
            "lo": [0.0, 0.0, 0.0],
            "hi": [0.1, 0.1, 0.1],
            "wall_material": "glass",
            "open_faces": [False, False, False, False, False, False],
        },
        "particles": [
            {
                "kind": "explicit",
                "material": "glass",
                "radius": R,
                "positions": [[0.045, 0.05, 0.05], [0.055, 0.05, 0.05]],
                "velocities": [[0.2, 0.04, 0.0], [-0.2, -0.04, 0.0]],
            }
        ],
        "solver": {"duration": 0.004, "dt": "auto", "gravity": [0.0, 0.0, 0.0]},
        "output": {"frame_interval": 0.0, "formats": []},
    }


def test_hertz_md_scene_roundtrip_and_json_schema():
    scene = Scene.model_validate(_oblique_scene())
    dumped = scene.model_dump()

    assert dumped["contact_model"]["type"] == "hertz_md"
    assert Scene.model_validate(dumped).contact_model.type == "hertz_md"
    assert Scene.model_validate_json(scene.model_dump_json()).contact_model.type == "hertz_md"
    assert "hertz_md" in json.dumps(json_schema())


def test_hertz_md_rejects_unknown_type_and_missing_young():
    bad_type = _oblique_scene("md")
    with pytest.raises(Exception, match="contact_model"):
        Scene.model_validate(bad_type)

    missing_young = _oblique_scene(
        material={"name": "glass", "density": 2500.0, "kn": 1e4}
    )
    with pytest.raises(Exception, match="young"):
        Scene.model_validate(missing_young)


def test_runner_passes_hertz_md_model_and_auto_dt():
    scene = Scene.model_validate(_oblique_scene())

    report, sim = run(scene, return_sim=True)

    assert sim.model == MODEL_HERTZ_MD == 2
    assert report["final"]["finite"]
    assert report["dt"] > 0.0


def test_hertz_and_hertz_md_oblique_terminal_velocities_differ():
    hertz = Scene.model_validate(_oblique_scene("hertz"))
    md_data = copy.deepcopy(hertz.model_dump())
    md_data["contact_model"]["type"] = "hertz_md"
    hertz_md = Scene.model_validate(md_data)

    _, sim_hertz = run(hertz, return_sim=True)
    _, sim_md = run(hertz_md, return_sim=True)

    _, v_hertz = sim_hertz.get_state()
    _, v_md = sim_md.get_state()
    assert np.linalg.norm(v_hertz - v_md) > 1e-3

