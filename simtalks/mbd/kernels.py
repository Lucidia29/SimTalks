"""DEPRECATED shim → simtalks.multibody.kernels (Repack R4, 2026-06-16).
Prefer ``from simtalks.multibody.kernels import ...``. Removed at Repack R5.
"""
from simtalks.multibody import kernels as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
