"""L0 gate — double-blind cross-check: adjoint-at-convergence (A) vs FD golden (Codex).

PASS iff, at theta=[1.0,0.5], both dL/dtheta components agree to rel < 1e-4 AND
the FD reference found a stable plateau (consistent=True). Re-runnable truth.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "work"))

from adjoint_poisson1d import adjoint_grad          # A side (iterative + adjoint)
from fd_reference_poisson1d import gradient          # Codex side (direct + FD)

THETA = [1.0, 0.5]
TOL = 1e-4

g_adj, _ = adjoint_grad(THETA)
fd = gradient(THETA)

ok = True
for idx, (key, name) in enumerate([("dL_dtheta0", "theta0"), ("dL_dtheta1", "theta1")]):
    a = float(g_adj[idx])
    rep = fd[key]
    f = float(rep["value"])
    cons = bool(rep["consistent"])
    rel = abs(a - f) / max(abs(f), 1e-30)
    status = "PASS" if (rel < TOL and cons) else "FAIL"
    if status == "FAIL":
        ok = False
    print(f"[{name}] adjoint={a:.10e}  fd={f:.10e}  rel={rel:.2e}  "
          f"fd_consistent={cons}  -> {status}")

print("L0 GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
