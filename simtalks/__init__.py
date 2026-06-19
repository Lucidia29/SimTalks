"""SimTalks — agent-native multi-physics CAE framework.

Top-level import is intentionally light: it does **not** eager-import any physics
domain, so ``import simtalks`` pulls in no solver runtime at all (no Warp). A
*domain* import loads that domain's own runtime — ``import simtalks.solid`` /
``simtalks.fluid`` may initialise Warp — but importing one domain does **not**
drag in another; in particular nothing here forces the DEM particle engine.
Only ``simtalks.particle`` (or the lazy DEM aliases below) loads it.

The public DEM convenience symbols below are resolved **lazily** on first
attribute access (PEP 562 module ``__getattr__``): ``simtalks.DEMSolver`` or
``from simtalks import DEMSolver`` imports ``simtalks.particle`` only at that
point. Import a domain package directly (e.g. ``from simtalks.particle import
DEMSolver``) to be explicit about which runtime you pull in.
"""
from __future__ import annotations

__version__ = "0.1.0"

# DEM-domain convenience aliases, resolved lazily (keeps `import simtalks` free of
# the Warp runtime). DemSim is a legacy alias of DEMSolver (removed in R5b-7).
_LAZY_FROM_PARTICLE = (
    "DEMSolver", "DemSim", "stable_timestep",
    "MODEL_LINEAR", "MODEL_HERTZ", "FIX_TRANSLATION", "FIX_ROTATION",
)
__all__ = ["__version__", *_LAZY_FROM_PARTICLE]


def __getattr__(name):
    if name in _LAZY_FROM_PARTICLE:
        from . import particle
        return getattr(particle, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_FROM_PARTICLE))
