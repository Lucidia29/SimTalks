"""DEPRECATED shim → simtalks.forward (Repack R2, 2026-06-16).

Kept so existing ``from simtalks.runner import ...`` imports keep working.
Prefer ``from simtalks.forward import run, run_json``. Removed at Repack R5.
"""
from simtalks import forward as _m

# Re-export every public + single-underscore name (skip only dunders) so old
# `from simtalks.runner import run, build, _auto_dt` keeps working.
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
