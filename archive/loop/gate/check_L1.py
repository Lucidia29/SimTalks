"""L1 gate — method-double-blind cross-check on the REAL simtalks GMG.

Both sides drive the same PoissonGMGVar3D (so we validate the real operator);
dL/dtheta is obtained independently — A by converged-point adjoint, Codex by
black-box solve + multi-step FD. PASS iff they agree to rel < 1e-3 AND the FD
reference found a stable plateau AND the adjoint solves converged.

Criterion: relaxed from L0's 1e-4 to 1e-3 because L1 uses an iterative GMG
(residual floor) in 3D; the blueprint spike measured the true margin at ~8.5e-8,
so 1e-3 carries ~5 orders of headroom.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "work"))

from adjoint_gmg import adjoint_grad          # A side (forward + converged-point adjoint)
from fd_reference_gmg import gradient          # Codex side (black-box solve + multi-step FD)

THETA = 0.3
TOL = 1e-3

g_adj, info = adjoint_grad(THETA)
fd = gradient(THETA)["dL_dtheta"]
rel = abs(g_adj - fd["value"]) / max(abs(fd["value"]), 1e-30)

cons = bool(fd["consistent"])
conv = bool(info["converged"])
ok = (rel < TOL) and cons and conv

print(f"[dL/dtheta] adjoint={g_adj:.10e}  fd={fd['value']:.10e}  rel={rel:.2e}")
print(f"           fd_consistent={cons}  adjoint_converged={conv}  "
      f"fd_uncertainty={fd['uncertainty']:.2e}")
print("L1 GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
