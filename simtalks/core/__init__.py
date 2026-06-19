"""Core shared infrastructure: Solver ABI, field plugins, couplers, domain semantics.

The Solver ABI types (``solver``) are pure-pydantic and import Warp-free, so
``from simtalks.core.solver import Capabilities`` (and importing these names from
``simtalks.core``) does **not** pull in the DEM/Warp runtime — ABI-only consumers
(agents, CI, lightweight tooling) stay runtime-free. ``FieldPlugin`` / ``Coupler``
/ ``MeshReactionProbe`` touch the particle engine, so they are resolved lazily
(PEP 562); accessing them triggers Warp only then, or import them explicitly from
``simtalks.core.plugins`` / ``simtalks.core.couplers``.
"""
from .solver import (
    ABI_VERSION, Capabilities, FieldSpec, ObservableSpec,
    Solver, SteppableSolver, RestartableSolver, FieldSolver,
    ExternalSolver, GradientProvider,
)

# Warp-touching helpers — lazy so ABI-only imports stay runtime-free.
_LAZY = {
    "FieldPlugin": ".plugins",
    "Coupler": ".couplers",
    "MeshReactionProbe": ".couplers",
}

__all__ = [
    "ABI_VERSION", "Capabilities", "FieldSpec", "ObservableSpec",
    "Solver", "SteppableSolver", "RestartableSolver", "FieldSolver",
    "ExternalSolver", "GradientProvider",
    "FieldPlugin", "Coupler", "MeshReactionProbe",
]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
