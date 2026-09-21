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

# Restricted research backends; Tet4 remains the default.
from .fem_explicit import (COROTATIONAL_JACOBIAN_MIN, COROTATIONAL_POLAR_TOLERANCE,
    CorotationalJacobianError, CorotationalPolarError)
from .fem_consistent import ConsistentTetSolid, ConsistentSolveError, straight_tet10
from .hex27_explicit import CartesianHex27PlaneDrop, hex27_memory_plan
from .hex27_history import iter_hex27_history
__all__ += [
    "COROTATIONAL_JACOBIAN_MIN", "COROTATIONAL_POLAR_TOLERANCE",
    "CorotationalJacobianError", "CorotationalPolarError",
    "ConsistentTetSolid", "ConsistentSolveError", "straight_tet10",
    "CartesianHex27PlaneDrop", "hex27_memory_plan", "iter_hex27_history",
]
