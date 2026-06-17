"""DEPRECATED shim → simtalks.multibody.diff (Repack R4b, 2026-06-16).
Prefer ``from simtalks.multibody.diff import ...``. Removed at Repack R5.
"""
from simtalks.multibody import diff as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
__all__ = list(getattr(_m, "__all__", ()))
