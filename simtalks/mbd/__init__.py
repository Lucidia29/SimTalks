"""MBD domain: rigid bodies + joint constraints + drivers (D stream, M0).

Standalone physics domain — no imports from the particle domain; the bridge
lives in simtalks/coupling/particle_mbd.py (see docs/ARCHITECTURE.md).
"""
from .system import MbdSystem

__all__ = ["MbdSystem"]
