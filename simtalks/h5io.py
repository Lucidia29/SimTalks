"""DEPRECATED shim → simtalks.io.h5io (Repack R3, 2026-06-16).
Prefer ``from simtalks.io.h5io import ...``. Removed at Repack R5.
"""
from simtalks.io import h5io as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
