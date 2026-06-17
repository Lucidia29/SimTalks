"""The example scene library is executable documentation: every scene must
validate against the schema and run sanely (durations shortened for the gate;
full durations are for demos)."""

import glob
import json
import os

import pytest

from simtalks.schema import Scene
from simtalks.forward import run_json

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENES = sorted(glob.glob(os.path.join(REPO, "examples", "scenes", "*.json")))


def test_examples_exist():
    assert len(SCENES) >= 5


@pytest.mark.parametrize("path", SCENES, ids=[os.path.basename(p) for p in SCENES])
def test_example_validates(path):
    with open(path, encoding="utf-8") as f:
        Scene.model_validate_json(f.read())


@pytest.mark.parametrize("path", SCENES, ids=[os.path.basename(p) for p in SCENES])
def test_example_runs_shortened(path, tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)          # stl_path is repo-root relative
    with open(path, encoding="utf-8") as f:
        scene = json.load(f)
    # shorten for the gate; redirect output to tmp; drop frames for speed
    scene["solver"]["duration"] = min(scene["solver"]["duration"], 0.15)
    scene["output"]["directory"] = str(tmp_path / "out")
    scene["output"]["frame_interval"] = 0.0
    rep = run_json(scene)
    assert rep["final"]["finite"], f"{os.path.basename(path)} not finite"
    assert rep["n_particles"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
