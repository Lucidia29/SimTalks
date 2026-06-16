"""DEPRECATED shim → simtalks.particle.diff (Repack R1, 2026-06-16).
Prefer ``from simtalks.particle.diff import ...``. Removed at Repack R5.
"""
from simtalks.particle import diff as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
