"""Core shared infrastructure: field plugins, couplers, domain semantics."""

from .plugins import FieldPlugin
from .couplers import Coupler, MeshReactionProbe

__all__ = ["FieldPlugin", "Coupler", "MeshReactionProbe"]
