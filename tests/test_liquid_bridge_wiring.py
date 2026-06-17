"""Liquid-bridge Scene wiring tests.

This file checks schema/runner plumbing and a parametric regression matrix.
The single-point physics anchors remain in tests/test_liquid_bridge.py.
"""

import math

import pytest

from simtalks.forward import run
from simtalks.schema import Scene, json_schema
from test_liquid_bridge import GAMMA, _measure_force, _willett


R = 1e-3
RHO = 2500.0


def _scene_dict(**overrides):
    scene = {
        "description": "liquid bridge wiring test",
        "materials": [{
            "name": "glass", "density": RHO, "kn": 1e4, "cn": 0.2,
            "friction": 0.1,
        }],
        "domain": {
            "lo": [0.0, 0.0, 0.0], "hi": [0.04, 0.04, 0.04],
            "wall_material": "glass",
            "open_faces": [False, False, False, False, False, False],
        },
        "particles": [{
            "kind": "explicit", "material": "glass", "radius": R,
            "positions": [[0.018, 0.02, 0.02], [0.02005, 0.02, 0.02]],
        }],
        "solver": {
            "duration": 1e-8, "dt": 1e-8, "gravity": [0.0, 0.0, 0.0],
        },
    }
    scene.update(overrides)
    return scene


def test_schema_roundtrip_and_json_schema_contains_liquid_bridge():
    bridge = {
        "surface_tension": GAMMA,
        "volume": 1e-12,
        "contact_angle": 0.3,
    }
    scene = Scene.model_validate(_scene_dict(liquid_bridge=bridge))
    restored = Scene.model_validate(scene.model_dump())

    assert restored.liquid_bridge == scene.liquid_bridge
    assert restored.liquid_bridge.model_dump() == bridge
    assert "liquid_bridge" in str(json_schema())
    assert "LiquidBridge" in str(json_schema())


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"surface_tension": 0.0, "volume": 1e-12, "contact_angle": 0.0},
        {"surface_tension": -1.0, "volume": 1e-12, "contact_angle": 0.0},
        {"surface_tension": GAMMA, "volume": 0.0, "contact_angle": 0.0},
        {"surface_tension": GAMMA, "volume": -1e-12, "contact_angle": 0.0},
        {"surface_tension": GAMMA, "volume": 1e-12,
         "contact_angle": math.pi / 2},
    ],
)
def test_schema_rejects_invalid_liquid_bridge_parameters(bad_spec):
    with pytest.raises(Exception):
        Scene.model_validate(_scene_dict(liquid_bridge=bad_spec))


def test_runner_passes_liquid_bridge_to_demsim():
    bridge = {
        "surface_tension": GAMMA,
        "volume": 1e-12,
        "contact_angle": 0.25,
    }
    scene = Scene.model_validate(_scene_dict(liquid_bridge=bridge))

    report, sim = run(scene, return_sim=True)

    assert report["final"]["finite"]
    assert report["steps"] == 1
    assert sim.lb_gamma == pytest.approx(bridge["surface_tension"])
    assert sim.lb_vol == pytest.approx(bridge["volume"])
    assert sim.lb_theta == pytest.approx(bridge["contact_angle"])
    assert sim.lb_scmax > 0.0


@pytest.mark.parametrize("volume", [5e-13, 2e-12])
@pytest.mark.parametrize("theta", [0.0, 0.4, 1.0])
@pytest.mark.parametrize(
    "r1,r2",
    [(1e-3, 1e-3), (1e-3, 2e-3), (7e-4, 2e-3)],
)
def test_parametric_sweep_matches_willett_regression(volume, theta, r1, r2):
    _, s_c = _willett(0.0, r1, r2, GAMMA, volume, theta)
    for sep_fraction in (0.0, 0.45, 0.9):
        separation = sep_fraction * s_c
        measured = _measure_force(
            separation, r1=r1, r2=r2, gamma=GAMMA, V=volume, theta=theta)
        expected, _ = _willett(separation, r1, r2, GAMMA, volume, theta)

        assert measured[0, 0] == pytest.approx(expected, rel=2e-4, abs=1e-9)
