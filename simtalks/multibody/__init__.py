"""MBD domain: rigid bodies + joint constraints + drivers (D stream, M0).

Standalone physics domain — no imports from the particle domain; the bridge
lives in simtalks/coupling/particle_mbd.py (see docs/ARCHITECTURE.md).

Repack R4 (2026-06-16): mbd → multibody; class MbdSystem → MBDSolver
(``MbdSystem`` alias kept for back-compat, removed at Repack R5).
"""
from .system import MBDSolver

MbdSystem = MBDSolver

__all__ = ["MBDSolver", "MbdSystem"]
