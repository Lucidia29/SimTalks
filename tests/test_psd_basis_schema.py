import json
from copy import deepcopy

import pytest

from simtalks.forward import run
from simtalks.schema import LognormalSize, NormalSize, Scene, UniformSize, json_schema


def _scene_with_basis(basis="mass"):
    return {
        "description": "PSD basis schema wiring",
        "materials": [
            {
                "name": "sand",
                "density": 2500.0,
                "kn": 1e4,
                "cn": 0.4,
                "friction": 0.4,
                "rolling_friction": 0.05,
            }
        ],
        "domain": {
            "lo": [0.0, 0.0, 0.0],
            "hi": [0.4, 0.6, 0.4],
            "wall_material": "sand",
            "open_faces": [False, False, False, False, False, False],
        },
        "particles": [
            {
                "kind": "packed_bed",
                "material": "sand",
                "count": 16,
                "region_lo": [0.05, 0.05, 0.05],
                "region_hi": [0.2, 0.2, 0.2],
                "size": {
                    "type": "uniform",
                    "r_min": 0.002,
                    "r_max": 0.004,
                    "basis": basis,
                },
                "seed": 11,
            },
            {
                "kind": "injector",
                "material": "sand",
                "size": {
                    "type": "lognormal",
                    "median": 0.003,
                    "sigma_g": 1.25,
                    "basis": basis,
                },
                "count": 8,
                "center": [0.3, 0.45, 0.3],
                "disk_radius": 0.04,
                "speed": 0.5,
                "rate": 100.0,
                "seed": 12,
            },
        ],
        "solver": {"duration": 0.001, "dt": 0.001},
        "output": {"frame_interval": 0.0, "formats": []},
    }


def _injector_scene(basis):
    scene = _scene_with_basis(basis)
    scene["particles"] = [
        {
            "kind": "injector",
            "material": "sand",
            "size": {
                "type": "lognormal",
                "median": 0.003,
                "sigma_g": 1.5,
                "basis": basis,
            },
            "count": 1000,
            "center": [0.2, 0.4, 0.2],
            "disk_radius": 0.08,
            "speed": 0.5,
            "rate": 100.0,
            "start_time": 1.0,
            "seed": 99,
        }
    ]
    scene["solver"] = {"duration": 0.001, "dt": 0.001}
    return scene


def test_size_basis_schema_round_trip_and_export():
    scene = Scene.model_validate(_scene_with_basis("mass"))

    dumped = scene.model_dump()
    assert Scene.model_validate(dumped).model_dump() == dumped

    dumped_json = scene.model_dump_json()
    assert Scene.model_validate_json(dumped_json).model_dump() == dumped

    txt = json.dumps(json_schema())
    assert '"basis"' in txt


def test_size_basis_rejects_invalid_literal():
    bad = _scene_with_basis("weird")
    with pytest.raises(Exception) as exc:
        Scene.model_validate(bad)
    assert "basis" in str(exc.value)


def test_size_basis_defaults_to_number():
    assert UniformSize(r_min=0.001, r_max=0.002).basis == "number"
    assert NormalSize(mean=0.001, std=0.0001).basis == "number"
    assert LognormalSize(median=0.001, sigma_g=1.4).basis == "number"


def test_runner_passes_size_basis_to_sampler():
    number_scene = Scene.model_validate(_injector_scene("number"))
    mass_dict = deepcopy(number_scene.model_dump())
    mass_dict["particles"][0]["size"]["basis"] = "mass"
    mass_scene = Scene.model_validate(mass_dict)

    _, number_sim = run(number_scene, return_sim=True)
    _, mass_sim = run(mass_scene, return_sim=True)

    number_r = number_sim.radius.numpy()
    mass_r = mass_sim.radius.numpy()
    assert not (number_r == mass_r).all()
    assert mass_r.mean() < number_r.mean()
