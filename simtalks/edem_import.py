"""DEPRECATED shim → simtalks.particle.edem_import (Repack R1, 2026-06-16).
Prefer ``from simtalks.particle.edem_import import ...``. Removed at Repack R5.
"""
from simtalks.particle import edem_import as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
