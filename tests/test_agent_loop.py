"""Agent-native framework V&V: the full loop an LLM agent executes.

These tests verify simtalks's agent-facing contract — not the physics
(that's T0/T1), but the ability to discover, validate, run, query, and
judge simulations through the same API surface an agent uses.

  AGENT-LOOP: schema -> validate -> run -> query(summary/energy/bounds) -> verdict
  AGENT-ERR:  bad scene -> field-addressed errors -> correct -> succeeds
  MCP-GATE:   run_vv_gate returns structured green/fail result
"""

import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp", reason="mcp SDK is an optional (dev) dependency")
from simtalks import mcp_server as srv  # noqa: E402


def _good_scene():
    return {
        "description": "agent loop V&V scene",
        "materials": [{"name": "glass", "density": 2500, "kn": 1e4,
                       "cn": 1.0, "friction": 0.4, "rolling_friction": 0.1}],
        "domain": {"lo": [0, 0, 0], "hi": [0.2, 0.4, 0.2],
                   "wall_material": "glass",
                   "open_faces": [False, False, False, False, False, False]},
        "particles": [{"kind": "explicit", "material": "glass", "radius": 0.005,
                       "positions": [[0.1, 0.08, 0.1], [0.1, 0.12, 0.1],
                                     [0.08, 0.06, 0.1], [0.12, 0.06, 0.1]]}],
        "solver": {"duration": 0.3},
    }


class TestAgentFullLoop:
    """AGENT-LOOP: the six-step agent workflow from README."""

    def test_step1_schema_discovery(self):
        schema = srv.get_scene_schema()
        assert isinstance(schema, dict)
        assert schema["title"] == "Scene"
        assert "$defs" in schema
        assert len(json.dumps(schema)) > 1000

    def test_step2_validate_good_scene(self):
        result = srv.validate_scene(json.dumps(_good_scene()))
        assert result["valid"] is True
        assert result["errors"] == []

    def test_step3_run_scene(self):
        report = srv.run_scene(json.dumps(_good_scene()))
        assert "error" not in report
        assert report["final"]["finite"]
        assert report["n_particles"] == 4
        assert report["n_active"] == 4
        assert report["steps"] > 0
        assert report["dt"] > 0

    def test_step4_query_summary(self):
        srv.run_scene(json.dumps(_good_scene()))
        q = srv.query_state("summary")
        assert "error" not in q
        assert q["n_active"] == 4
        assert q["time"] > 0.29
        assert isinstance(q["max_speed"], float)
        assert isinstance(q["mean_speed"], float)
        assert isinstance(q["ke"], float)

    def test_step4_query_energy(self):
        srv.run_scene(json.dumps(_good_scene()))
        e = srv.query_state("energy")
        assert "error" not in e
        assert "ke" in e
        assert "pe_gravity" in e
        assert "total" in e
        assert e["ke"] >= 0

    def test_step4_query_bounds(self):
        srv.run_scene(json.dumps(_good_scene()))
        b = srv.query_state("bounds")
        assert "error" not in b
        assert b["n_active"] == 4
        assert b["min"] is not None
        assert b["max"] is not None
        assert all(lo <= hi for lo, hi in zip(b["min"], b["max"]))
        assert b["min"][1] >= 0.0
        assert b["max"][1] < 0.4

    def test_step6_verdict_inputs(self):
        report = srv.run_scene(json.dumps(_good_scene()))
        q = srv.query_state("summary")
        b = srv.query_state("bounds")
        assert report["final"]["finite"]
        assert q["mean_speed"] < 1.0
        assert b["min"][1] >= 0.0 and b["max"][1] < 0.4

    def test_full_loop_sequential(self):
        schema = srv.get_scene_schema()
        assert "Scene" in schema.get("title", "")
        scene = _good_scene()
        v = srv.validate_scene(json.dumps(scene))
        assert v["valid"]
        report = srv.run_scene(json.dumps(scene))
        assert report["final"]["finite"]
        summary = srv.query_state("summary")
        assert summary["n_active"] == 4
        bounds = srv.query_state("bounds")
        assert bounds["n_active"] == 4
        verdict = {
            "finite": report["final"]["finite"],
            "settled": summary["mean_speed"] < 0.5,
            "contained": bounds["min"][1] >= 0.0 and bounds["max"][1] < 0.4,
        }
        assert all(verdict.values()), verdict


class TestAgentErrorRecovery:
    """AGENT-ERR: agent gets actionable errors and can self-correct."""

    def test_unknown_material_error_and_fix(self):
        scene = _good_scene()
        scene["particles"][0]["material"] = "unobtainium"
        r = srv.validate_scene(json.dumps(scene))
        assert not r["valid"]
        assert any("unobtainium" in e for e in r["errors"])
        scene["particles"][0]["material"] = "glass"
        r2 = srv.validate_scene(json.dumps(scene))
        assert r2["valid"]

    def test_bad_domain_error_and_fix(self):
        scene = _good_scene()
        scene["domain"]["hi"] = [0, 0, 0]
        r = srv.validate_scene(json.dumps(scene))
        assert not r["valid"]
        scene["domain"]["hi"] = [0.2, 0.4, 0.2]
        r2 = srv.validate_scene(json.dumps(scene))
        assert r2["valid"]

    def test_missing_field_error(self):
        scene = _good_scene()
        del scene["materials"][0]["kn"]
        r = srv.validate_scene(json.dumps(scene))
        assert not r["valid"]

    def test_query_before_run_returns_error(self):
        srv._LAST["sim"] = None
        srv._LAST["report"] = None
        q = srv.query_state("summary")
        assert "error" in q


class TestAgentQueryAllModes:
    """Verify all query_state modes return structured, actionable data."""

    @pytest.fixture(autouse=True)
    def _run_scene(self):
        srv.run_scene(json.dumps(_good_scene()))

    def test_summary_has_required_fields(self):
        q = srv.query_state("summary")
        for key in ("time", "n_active", "max_speed", "mean_speed", "ke"):
            assert key in q, f"summary missing '{key}'"

    def test_energy_has_audit_fields(self):
        e = srv.query_state("energy")
        for key in ("ke", "pe_gravity", "total"):
            assert key in e, f"energy missing '{key}'"
        assert isinstance(e["total"], float)

    def test_bounds_envelope_makes_sense(self):
        b = srv.query_state("bounds")
        assert b["n_active"] > 0
        lo, hi = b["min"], b["max"]
        assert all(isinstance(v, float) for v in lo + hi)
        assert all(l <= h for l, h in zip(lo, hi))


class TestMCPVVGate:
    """MCP run_vv_gate returns structured results (fast scope only in gate)."""

    def test_vv_gate_returns_structured_result(self):
        result = srv.run_vv_gate("fast")
        assert isinstance(result, dict)
        assert "green" in result
        assert "exit_code" in result
        assert "summary" in result
        assert isinstance(result["green"], bool)
        assert isinstance(result["summary"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
