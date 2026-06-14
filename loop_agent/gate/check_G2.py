"""G2 gate — run_calibration MCP surface (end-to-end differentiable inversion).

Self-consistent targets are generated from the TRUE Gidaspow coefficients
(150, 1.75) via the forward model.  We then pose a CalibrationSpec starting from
a WRONG init (120, 2.2) and call run_calibration (exactly what the MCP tool
calls).  Gauss-Newton over the adjoint Jacobian must recover the truth.

Run:  python loop_agent/gate/check_G2.py    (exit 0 = PASS)
"""
import os
import sys

import numpy as np
import warp as wp

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _MAIN)

wp.init()

from simtalks.calibration import (CalibrationSpec, FluidbedScene,            # noqa: E402
                                 CalibrationParameter, Observable, OperatingPoint,
                                 evaluate_observables, run_calibration)

U_S_LIST = [0.015, 0.025, 0.035]
TRUE = (150.0, 1.75)
INIT = (120.0, 2.2)


def make_spec(p0, p1, targets=None):
    ops = [OperatingPoint(u_s=u, target=(targets[i] if targets else None))
           for i, u in enumerate(U_S_LIST)]
    return CalibrationSpec(
        description="Case 4b Gidaspow calibration (G2 gate)",
        fluidbed=FluidbedScene(),
        parameters=[
            CalibrationParameter(name="Ergun viscous", target="gidaspow_viscous",
                                 init=p0, lower=50.0, upper=300.0),
            CalibrationParameter(name="Ergun inertial", target="gidaspow_inertial",
                                 init=p1, lower=0.5, upper=5.0),
        ],
        observables=[Observable(name="excess_dp", type="fluidbed_excess_dp",
                                operating_points=ops)],
    )


def main():
    # self-consistent measured targets from the TRUE coefficients
    targets = evaluate_observables(make_spec(*TRUE))["excess_dp"]["value"]
    print("targets (excess Δp at true θ):", "  ".join(f"{t:.4f}" for t in targets))

    spec = make_spec(*INIT, targets=targets)
    print(f"init θ = {INIT}  ->  fitting to targets")
    out = run_calibration(spec, verbose=True)

    fitted = out["fitted"]
    err = (fitted[0] - TRUE[0], fitted[1] - TRUE[1])
    ok = (out["converged"] and abs(err[0]) < 1e-2 and abs(err[1]) < 1e-2)
    print(f"recovered θ = ({fitted[0]:.5f}, {fitted[1]:.5f})  vs true {TRUE}  "
          f"abs_err=({err[0]:.2e}, {err[1]:.2e})")
    print(f"converged={out['converged']}  iterations={out['iterations']}  "
          f"final |r|={out['residual_norm']:.2e}")
    print(f"\nG2 GATE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
