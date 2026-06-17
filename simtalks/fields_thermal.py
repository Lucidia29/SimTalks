"""DEPRECATED shim → simtalks.fields.thermal (Repack R3, 2026-06-16).
Prefer ``from simtalks.fields.thermal import ...``. Removed at Repack R5.
"""
from simtalks.fields import thermal as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
