"""DEPRECATED shim → simtalks.multibody.system (Repack R4, 2026-06-16).
Prefer ``from simtalks.multibody.system import ...``. Removed at Repack R5.
"""
from simtalks.multibody import system as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
