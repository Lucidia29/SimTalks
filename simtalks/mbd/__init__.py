"""DEPRECATED shim → simtalks.multibody (Repack R4, 2026-06-16).
Prefer ``from simtalks.multibody import MBDSolver``. Removed at Repack R5.
"""
from simtalks import multibody as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
__all__ = list(getattr(_m, "__all__", ()))
