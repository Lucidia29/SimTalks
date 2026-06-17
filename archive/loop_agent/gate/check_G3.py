"""G3 gate — natural-language end-to-end calibration demo, through the MCP layer.

Thin reproducibility wrapper: runs loop_agent/work/demo_calibration.py (which
drives the real simtalks.mcp_server tools: get_calibration_schema /
compute_gradient / run_calibration) and asserts the closed loop converges to the
true coefficients.  The demo prints the full narrative; this gate is its
pass/fail contract.

Run:  python loop_agent/gate/check_G3.py    (exit 0 = PASS)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "work"))

from demo_calibration import main      # noqa: E402

if __name__ == "__main__":
    rc = main()
    print(f"\nG3 GATE {'PASS' if rc == 0 else 'FAIL'}")
    raise SystemExit(rc)
