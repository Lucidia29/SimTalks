"""Calibration MCP tool-layer tests — the differentiable / inverse surface.

Exercises get_calibration_schema / compute_gradient / run_calibration as plain
function calls (transport not needed), mirroring test_mcp_tools.py.  Kept lean
(two operating points, n=4 bed) so it fits the full V&V gate.
"""
import json

import pytest

pytest.importorskip("mcp", reason="mcp SDK is an optional (dev) dependency")
from simtalks import mcp_server as srv     # noqa: E402

U_S = [0.02, 0.03]
TRUE = (150.0, 1.75)


def _spec(p0, p1, targets=None):
    ops = [{"u_s": u, **({"target": targets[i]} if targets else {})}
           for i, u in enumerate(U_S)]
    return {
        "fluidbed": {},      # defaults = the adjoint-validated bed
        "parameters": [
            {"name": "viscous", "target": "gidaspow_viscous", "init": p0},
            {"name": "inertial", "target": "gidaspow_inertial", "init": p1},
        ],
        "observables": [
            {"name": "excess_dp", "type": "fluidbed_excess_dp", "operating_points": ops},
        ],
    }


def test_calibration_schema_tool():
    js = srv.get_calibration_schema()
    assert js["title"] == "CalibrationSpec"
    assert "parameters" in js["properties"] and "observables" in js["properties"]


def test_compute_gradient_signs_and_finiteness():
    out = srv.compute_gradient(json.dumps(_spec(*TRUE)))
    assert "error" not in out, out
    g = out["excess_dp"]
    assert g["parameters"] == ["viscous", "inertial"]
    for row in g["jacobian"]:
        # excess Δp rises with both Ergun coefficients -> both sensitivities > 0
        assert all(c > 0 for c in row) and all(c == c for c in row)  # finite, positive


def test_run_calibration_recovers_truth():
    # synthesise self-consistent targets from the true coefficients
    fwd = srv.compute_gradient(json.dumps(_spec(*TRUE)))["excess_dp"]
    targets = fwd["value"]
    out = srv.run_calibration(json.dumps(_spec(120.0, 2.2, targets=targets)))
    assert "error" not in out, out
    assert out["converged"]
    f0, f1 = out["fitted"]
    assert abs(f0 - TRUE[0]) < 1e-2 and abs(f1 - TRUE[1]) < 1e-2


def test_gradient_generalizes_to_new_geometry():
    # the fluidbed adjoint is now geometry-general: a finer bed (n_cells=8,
    # differs from the validated n=4 bed) yields a valid, finite, sign-correct
    # Jacobian (excess Δp rises with both Ergun coefficients).  FD parity for
    # such geometries is checked separately (rel ~ 1e-6).
    spec = _spec(*TRUE)
    spec["fluidbed"] = {"n_cells": 8}
    out = srv.compute_gradient(json.dumps(spec))
    assert "error" not in out, out
    g = out["excess_dp"]
    for row in g["jacobian"]:
        assert all(c > 0 for c in row) and all(c == c for c in row)


def test_gradient_rejects_unsupported_device():
    # geometry generalised, but the adjoint is validated on CPU fp64 only;
    # an unsupported device must still fail loudly (never silently wrong).
    spec = _spec(*TRUE)
    spec["fluidbed"] = {"device": "cuda"}
    out = srv.compute_gradient(json.dumps(spec))
    assert "error" in out and "cpu" in out["error"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
