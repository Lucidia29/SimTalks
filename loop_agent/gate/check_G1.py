"""G1 gate — compute_gradient MCP surface (keystone: agent can request gradients).

Drives simtalks.calibration.compute_jacobian (exactly what the compute_gradient
MCP tool calls) and verifies the exact adjoint Jacobian against:
  (A) independent-method central finite differences of the forward observable,
      at ALL three operating points, both parameters (adjoint vs FD: different
      mathematical path);
  (B) the recorded Codex L2b double-blind golden at the anchor u_s=0.025
      (dL/dp0=6.597366e-02, dL/dp1=1.830387e+00 — re-derivable via
      loop/gate/check_L2b.py).
A fresh 3-point Codex golden is deferred until Codex quota resets; (A) is an
independent-method check that already holds the line at every point.

Run:  python loop_agent/gate/check_G1.py    (exit 0 = PASS)
"""
import os
import sys

import numpy as np
import warp as wp

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _MAIN)
sys.path.insert(0, _HERE)            # check_G0.default_spec

wp.init()

from simtalks.calibration import (CalibrationSpec, FluidbedScene,            # noqa: E402
                                 CalibrationParameter, Observable, OperatingPoint,
                                 compute_jacobian, evaluate_observables)
from check_G0 import default_spec, U_S_LIST                                 # noqa: E402

# Codex L2b double-blind golden at u_s=0.025, base (150, 1.75)
CODEX_GOLDEN_025 = (6.597366e-02, 1.830387e+00)
FD_TOL = 1e-3
BASE = (150.0, 1.75)


def forward_excess(t0, t1, u_s):
    """Single-point forward excess Δp through the declarative surface."""
    spec = CalibrationSpec(
        fluidbed=FluidbedScene(),
        parameters=[
            CalibrationParameter(name="v", target="gidaspow_viscous", init=t0),
            CalibrationParameter(name="i", target="gidaspow_inertial", init=t1),
        ],
        observables=[Observable(name="o", type="fluidbed_excess_dp",
                                operating_points=[OperatingPoint(u_s=u_s)])],
    )
    return evaluate_observables(spec)["o"]["value"][0]


def fd_grad(u_s, idx, h_rel=1e-2):
    """Central FD of forward excess w.r.t. param idx (0=viscous,1=inertial)."""
    base = list(BASE)
    h = h_rel * abs(base[idx])
    plus = base.copy(); plus[idx] += h
    minus = base.copy(); minus[idx] -= h
    fp = forward_excess(plus[0], plus[1], u_s)
    fm = forward_excess(minus[0], minus[1], u_s)
    return (fp - fm) / (2.0 * h)


def main():
    spec = default_spec()                       # 3 op points, both params, init (150,1.75)
    res = compute_jacobian(spec)["excess_dp"]
    J = np.array(res["jacobian"])               # (3 op, 2 param) adjoint
    vals = np.array(res["value"])

    # consistency: compute_jacobian's reported values == forward evaluate
    fwd = np.array(evaluate_observables(spec)["excess_dp"]["value"])
    cons = bool(np.all(np.abs(vals - fwd) / (np.abs(fwd) + 1e-300) < 1e-10))
    print(f"value/forward consistency: {'OK' if cons else 'FAIL'}")

    # (A) adjoint vs independent-method central FD, all points, both params
    print("(A) adjoint Jacobian vs independent central-FD:")
    okA = True
    for r, u in enumerate(U_S_LIST):
        for c, pname in enumerate(("viscous", "inertial")):
            a = J[r, c]
            fd = fd_grad(u, c)
            rel = abs(a - fd) / max(abs(fd), 1e-30)
            ok = rel < FD_TOL
            okA = okA and ok
            print(f"    u_s={u:.3f} d/d{pname:<8} adjoint={a:+.8e} fd={fd:+.8e} "
                  f"rel={rel:.2e} {'OK' if ok else 'FAIL'}")

    # (B) recorded Codex double-blind anchor at u_s=0.025
    i025 = U_S_LIST.index(0.025)
    a0, a1 = J[i025, 0], J[i025, 1]
    rel0 = abs(a0 - CODEX_GOLDEN_025[0]) / abs(CODEX_GOLDEN_025[0])
    rel1 = abs(a1 - CODEX_GOLDEN_025[1]) / abs(CODEX_GOLDEN_025[1])
    okB = rel0 < FD_TOL and rel1 < FD_TOL
    print("(B) Codex L2b double-blind golden @ u_s=0.025:")
    print(f"    dp0 adjoint={a0:.8e} codex={CODEX_GOLDEN_025[0]:.8e} rel={rel0:.2e}")
    print(f"    dp1 adjoint={a1:.8e} codex={CODEX_GOLDEN_025[1]:.8e} rel={rel1:.2e}")
    print(f"    -> {'OK' if okB else 'FAIL'}")

    ok = cons and okA and okB
    print(f"\nG1 GATE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
