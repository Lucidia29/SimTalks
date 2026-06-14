"""solid: explicit-dynamics FEM domain (Tet4 linear elasticity).

Stream D / milestone F0. A standalone explicit-dynamics finite-element
solver — independent of DemSim — for small-strain linear elasticity on
4-node linear tetrahedra (Tet4), lumped mass, central-difference time
integration. The DEM->FEM one-way coupling (FemCoupler, F1) wraps this
solver; F0 itself touches neither DEM nor sim.py.
"""

from .fem_explicit import FemSolid

__all__ = ["FemSolid"]
