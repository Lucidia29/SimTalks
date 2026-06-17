"""L2a gate — method-double-blind cross-check on ONE real TwoPhaseFluid3D.step().

A side (adjoint_step): mixed adjoint — wp.Tape auto-diff of the step kernel chain
(theta -> beta -> {drag, c_proj}) + record_func converged-point GMG bridge.
Codex side (fd_reference_step): black-box step() + multi-step central FD.

PASS iff dL/dp0 agrees to rel < 1e-3 (FD consistent), and dL/dp1 (Ergun inertial
term, negligible at this low u_s) is ~0 on BOTH sides, and the adjoint converged.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "work"))

from adjoint_step import adjoint_grad           # A side (mixed adjoint)
from fd_reference_step import gradient          # Codex side (black-box FD)

TOL = 1e-3
ZERO = 1e-9          # dp1 is ~5e-15 on both sides (inertial term off at low u_s)

g0, g1, Lval, conv = adjoint_grad(150.0, 1.75)
fd = gradient()
fd0, fd1 = fd["dL_dp0"], fd["dL_dp1"]

rel0 = abs(g0 - fd0["value"]) / max(abs(fd0["value"]), 1e-30)
p0_ok = (rel0 < TOL) and bool(fd0["consistent"])
p1_ok = (abs(g1) < ZERO) and (abs(fd1["value"]) < ZERO)
ok = p0_ok and p1_ok and conv

print(f"[dL/dp0] adjoint={g0:.10e}  fd={fd0['value']:.10e}  rel={rel0:.2e}  "
      f"fd_consistent={fd0['consistent']}  -> {'PASS' if p0_ok else 'FAIL'}")
print(f"[dL/dp1] adjoint={g1:.3e}  fd={fd1['value']:.3e}  (both ~0, |.|<{ZERO:.0e})  "
      f"-> {'PASS' if p1_ok else 'FAIL'}")
print(f"adjoint_converged={conv}")
print("L2a GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
