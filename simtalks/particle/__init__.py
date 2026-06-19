"""Particle physics domain (DEM) on NVIDIA Warp.

Repack R1 (2026-06-16): consolidated from the former top-level modules
sim / generate / psd / dem_diff / edem_import into this domain package.
Public solver class: ``DEMSolver``.

Canonical import:  ``from simtalks.particle import DEMSolver``
"""
from .engine import (
    DEMSolver, stable_timestep,
    MODEL_LINEAR, MODEL_HERTZ, FIX_TRANSLATION, FIX_ROTATION,
)

__all__ = [
    "DEMSolver", "stable_timestep",
    "MODEL_LINEAR", "MODEL_HERTZ", "FIX_TRANSLATION", "FIX_ROTATION",
]
