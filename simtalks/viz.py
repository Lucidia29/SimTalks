"""DEPRECATED shim → simtalks.io.viz (Repack R3, 2026-06-16).
Prefer ``from simtalks.io.viz import ...``. Removed at Repack R5.
"""
from simtalks.io import viz as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
