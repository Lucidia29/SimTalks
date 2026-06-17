"""DEPRECATED shim → simtalks.io.meshio (Repack R3, 2026-06-16).
Prefer ``from simtalks.io.meshio import ...``. Removed at Repack R5.
"""
from simtalks.io import meshio as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
