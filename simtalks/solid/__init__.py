"""solid: explicit-dynamics FEM domain (Tet4 linear elasticity).

Stream D / milestone F0. A standalone explicit-dynamics finite-element
solver — independent of DEMSolver — for small-strain linear elasticity on
4-node linear tetrahedra (Tet4), lumped mass, central-difference time
integration. The DEM->FEM one-way coupling (FemCoupler, F1) wraps this
solver; F0 itself touches neither DEM nor sim.py.
"""

from .fem_explicit import FemSolid
from .topopt import (
    SimpTopOpt, cantilever_scene, mbb_beam_scene, lbracket_scene,
    save_density_png, unit_element_stiffness, direct_static_solve,
    cg_static_solve, DensityFilter, heaviside_project, heaviside_deriv)

__all__ = [
    "FemSolid",
    # SIMP topology-optimisation MVP (compliance minimisation on Tet4)
    "SimpTopOpt", "cantilever_scene", "mbb_beam_scene", "lbracket_scene",
    "save_density_png", "unit_element_stiffness", "direct_static_solve",
    "cg_static_solve", "DensityFilter", "heaviside_project", "heaviside_deriv",
]
