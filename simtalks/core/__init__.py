"""Core shared infrastructure: Solver ABI, field plugins, couplers, domain semantics."""

from .plugins import FieldPlugin
from .couplers import Coupler, MeshReactionProbe
from .solver import (
    ABI_VERSION, Capabilities, FieldSpec, ObservableSpec,
    Solver, SteppableSolver, RestartableSolver, FieldSolver,
    ExternalSolver, GradientProvider,
)

__all__ = [
    "FieldPlugin", "Coupler", "MeshReactionProbe",
    "ABI_VERSION", "Capabilities", "FieldSpec", "ObservableSpec",
    "Solver", "SteppableSolver", "RestartableSolver", "FieldSolver",
    "ExternalSolver", "GradientProvider",
]
