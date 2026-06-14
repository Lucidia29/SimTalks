"""D3 gate — fem_deflection family in the G-line (second physics domain on the
agent-native differentiable calibration surface).

Verifies, through the SAME MCP tool layer an agent uses (simtalks.mcp_server):
  (1) get_calibration_schema exposes both families (fluidbed + solid).
  (2) compute_gradient on a SolidScene returns the exact dL/dE — matches the
      linear-elastic analytic -L/E (rel < 1e-6).
  (3) run_calibration recovers a wrong Young's modulus from a target deflection.
  (4) the fluidbed family still dispatches unchanged (regression: forward excess
      Δp matches the G0 value) — the multi-family refactor didn't disturb Case 4b.

Run:  python loop_dfem/gate/check_D3.py    (exit 0 = PASS)
"""
import json
import os
import sys

import warp as wp

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _MAIN)
wp.init()

from simtalks import mcp_server as srv                                       # noqa: E402
from simtalks.calibration import (CalibrationSpec, SolidScene, FluidbedScene,  # noqa: E402
                                 CalibrationParameter, Observable, OperatingPoint)

E_TRUE = 2.0e7
E_INIT = 1.0e7
LOAD = 10.0


def fem_spec(E, target=None):
    return CalibrationSpec(
        description="FEM column Young's modulus calibration (D3)",
        solid=SolidScene(youngs_modulus=E),
        parameters=[CalibrationParameter(name="Young's E", target="youngs_modulus",
                                         init=E, lower=1e6, upper=1e8)],
        observables=[Observable(name="deflection", type="fem_deflection",
                                operating_points=[OperatingPoint(load=LOAD, target=target)])],
    )


def main():
    # (1) schema exposes both families
    sch = srv.get_calibration_schema()
    props = sch.get("properties", {})
    ok1 = "fluidbed" in props and "solid" in props
    print(f"(1) schema exposes fluidbed + solid families: {'OK' if ok1 else 'FAIL'}")

    # (2) compute_gradient (MCP) dL/dE vs analytic -L/E
    grad = srv.compute_gradient(fem_spec(E_TRUE).model_dump_json())
    d = grad["deflection"]
    L, dLdE = d["value"][0], d["jacobian"][0][0]
    analytic = -L / E_TRUE
    rel2 = abs(dLdE - analytic) / abs(analytic)
    ok2 = rel2 < 1e-6 and dLdE < 0.0
    print(f"(2) compute_gradient dL/dE = {dLdE:.6e}  analytic -L/E = {analytic:.6e}  "
          f"rel = {rel2:.2e}  {'OK' if ok2 else 'FAIL'}")

    # (3) run_calibration recovers E_TRUE from a target deflection
    target = srv.compute_gradient(fem_spec(E_TRUE).model_dump_json())["deflection"]["value"][0]
    out = srv.run_calibration(fem_spec(E_INIT, target=target).model_dump_json())
    fitted = out["fitted"][0]
    rel3 = abs(fitted - E_TRUE) / E_TRUE
    ok3 = out["converged"] and rel3 < 1e-4
    print(f"(3) run_calibration: init {E_INIT:.2e} -> fitted {fitted:.6e}  "
          f"(true {E_TRUE:.2e})  rel {rel3:.2e}  iters {out['iterations']}  "
          f"{'OK' if ok3 else 'FAIL'}")

    # (4) fluidbed family unchanged (regression through the new dispatch)
    fb = CalibrationSpec(
        fluidbed=FluidbedScene(),
        parameters=[CalibrationParameter(name="v", target="gidaspow_viscous", init=150.0)],
        observables=[Observable(name="dp", type="fluidbed_excess_dp",
                                operating_points=[OperatingPoint(u_s=0.025)])])
    from simtalks.calibration import evaluate_observables
    excess = evaluate_observables(fb)["dp"]["value"][0]
    ok4 = abs(excess - 12.836469878083165) / 12.836469878083165 < 1e-9
    print(f"(4) fluidbed family unchanged: excess Δp = {excess:.10f}  {'OK' if ok4 else 'FAIL'}")

    ok = ok1 and ok2 and ok3 and ok4
    print(f"\nD3 GATE {'PASS' if ok else 'FAIL'}  "
          f"(fem_deflection family live on the MCP surface; case4b intact)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
