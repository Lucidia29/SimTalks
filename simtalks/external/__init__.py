"""External-solver adapters — mature 3rd-party/commercial solvers behind the SimTalks
Solver ABI (simtalks.core.solver).

Strategy (2026-06-19): matching a commercial solver's numerics bit-for-bit is partly
impossible (valid model-convention differences, e.g. Rocky "Type A" rolling vs our
reduced-radius CDT differ ~2x) and is not where SimTalks adds value. So the framework is
validated/demoed on a TRUSTED backend, and SimTalks contributes the layer commercial
tools lack: agent-native orchestration + (via a GradientProvider) surrogate/FD
calibration & optimization. The own differentiable solver stays a parallel long-game
(native adjoints), decoupled from the framework's critical path. See docs/EXTERNAL_SOLVER.md.

Light module (subprocess + numpy only — no Warp), so ``import simtalks.external`` is cheap.
"""
from .rocky import RockyDEM

__all__ = ["RockyDEM"]
