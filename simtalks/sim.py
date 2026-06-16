"""DEPRECATED shim → simtalks.particle.engine (Repack R1, 2026-06-16).

Kept so existing ``from simtalks.sim import ...`` imports keep working.
Prefer ``from simtalks.particle import DEMSolver``. Removed at Repack R5.
"""
from simtalks.particle import engine as _engine

# Re-export every public name so old `from simtalks.sim import X` keeps working,
# independent of whether engine defines __all__.
# copy single-underscore internals too (e.g. _pair_tables, _TAB_KEYS) that
# existing code imports; only skip dunders to keep this shim's own identity.
globals().update({k: v for k, v in vars(_engine).items() if not k.startswith("__")})
