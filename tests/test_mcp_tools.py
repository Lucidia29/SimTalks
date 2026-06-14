"""MCP tool-layer tests (direct function calls; transport not needed)."""

import json

import pytest

pytest.importorskip("mcp", reason="mcp SDK is an optional (dev) dependency")
from simtalks import mcp_server as srv   # noqa: E402


def test_schema_tool():
    js = srv.get_scene_schema()
    assert js["title"] == "Scene"


def test_validate_tool_good_and_bad():
    good = {
        "materials": [{"name": "g", "density": 2500, "kn": 1e4,
                       "friction": 0.4}],
        "domain": {"lo": [0, 0, 0], "hi": [0.2, 0.4, 0.2],
                   "wall_material": "g", "open_faces": [False, False, False, False, False, False]},
        "particles": [{"kind": "explicit", "material": "g", "radius": 0.005,
                       "positions": [[0.1, 0.05, 0.1]]}],
        "solver": {"duration": 0.02},
    }
    r = srv.validate_scene(json.dumps(good))
    assert r["valid"], r["errors"]
    bad = dict(good, particles=[{"kind": "explicit", "material": "nope",
                                 "radius": 0.005,
                                 "positions": [[0.1, 0.05, 0.1]]}])
    r = srv.validate_scene(json.dumps(bad))
    assert not r["valid"] and any("nope" in e for e in r["errors"])


def test_run_query_cycle():
    scene = {
        "description": "mcp cycle",
        "materials": [{"name": "g", "density": 2500, "kn": 1e4, "cn": 1.0,
                       "friction": 0.4, "rolling_friction": 0.1}],
        "domain": {"lo": [0, 0, 0], "hi": [0.2, 0.4, 0.2],
                   "wall_material": "g", "open_faces": [False, False, False, False, False, False]},
        "particles": [{"kind": "explicit", "material": "g", "radius": 0.005,
                       "positions": [[0.1, 0.08, 0.1], [0.1, 0.12, 0.1]]}],
        "solver": {"duration": 0.3},
    }
    rep = srv.run_scene(json.dumps(scene))
    assert rep["final"]["finite"] and rep["n_active"] == 2
    q = srv.query_state("summary")
    assert q["n_active"] == 2 and q["time"] > 0.29
    b = srv.query_state("bounds")
    assert b["min"][1] > 0.0 and b["max"][1] < 0.4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
