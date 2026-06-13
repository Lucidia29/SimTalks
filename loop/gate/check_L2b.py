"""L2b gate — method-double-blind cross-check on the STEADY-STATE fixed-point adjoint.

A side (adjoint_steady): run_to_steady → x* → BiCGStab (I-J^T)λ=-∂L/∂x → dL/dθ.
Codex side (fd_reference_steady): full run_to_steady + multi-step central FD.

Unlike L2a, dp1 is NOT ~0 here (steady excess Δp depends on the Ergun inertial
term): both components go through the rel<1e-3 test.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "work"))

from adjoint_steady import steady_adjoint_grad     # A side (fixed-point adjoint)
from fd_reference_steady import gradient           # Codex side (steady FD golden)

TOL = 1e-3
g0, g1, excess, info, hist = steady_adjoint_grad(150.0, 1.75)
fd = gradient()
fd0, fd1 = fd["dL_dp0"], fd["dL_dp1"]

rel0 = abs(g0 - fd0["value"]) / max(abs(fd0["value"]), 1e-30)
rel1 = abs(g1 - fd1["value"]) / max(abs(fd1["value"]), 1e-30)
p0_ok = (rel0 < TOL) and bool(fd0["consistent"])
p1_ok = (rel1 < TOL) and bool(fd1["consistent"])
conv = info["residual"] < 1e-8 and hist[-1] < 1e-7
ok = p0_ok and p1_ok and conv

print(f"[dL/dp0] adjoint={g0:.10e}  fd={fd0['value']:.10e}  rel={rel0:.2e}  -> {'PASS' if p0_ok else 'FAIL'}")
print(f"[dL/dp1] adjoint={g1:.10e}  fd={fd1['value']:.10e}  rel={rel1:.2e}  -> {'PASS' if p1_ok else 'FAIL'}")
print(f"steady res={info['residual']:.2e}  BiCGStab iters={len(hist)} final={hist[-1]:.2e}  excess_dp={excess:.4f}")
print("L2b GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
