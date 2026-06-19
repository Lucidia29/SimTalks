"""MBD domain: rigid bodies + joint constraints + drivers (D stream, M0).

Standalone physics domain — no imports from the particle domain; the bridge
lives in simtalks/coupling/particle_mbd.py (see docs/ARCHITECTURE.md).

Repack R4 (2026-06-16): mbd → multibody domain; solver class ``MBDSolver``.
"""
from .system import MBDSolver

__all__ = ["MBDSolver"]
