"""solid: structural FEM domain (Tet4 linear elasticity).

Stream D / milestone F0. A standalone explicit-dynamics finite-element
solver — independent of DEMSolver — for small-strain linear elasticity on
4-node linear tetrahedra (Tet4), lumped mass, central-difference time
integration. The DEM->FEM one-way coupling (FemCoupler, F1) wraps this
solver; F0 itself touches neither DEM nor sim.py.
"""

from .fem_explicit import FemSolid
from .fem_modal import ModalResult, ModalTet4Solver
from .drop_study import (
    ContactState, DropCase, DropStudyResult, LenovoDropCaseSpec,
    RigidPlaneTarget, WeightDropContactCase, WeightDropEquivalentCase,
    concrete_vinyl_target,
    impact_velocity_from_height, lauan_wood_target,
    lenovo_h112_contact_cases, lenovo_h112_equivalent_cases,
    lenovo_h112_weight_drop_spec, lenovo_h117_bare_system_cases,
    rigid_plane_contact, run_equivalent_weight_drop, run_fem_drop_study,
    run_weight_drop_contact, steel_plate_target,
    von_mises_stress,
)
from .topopt import (
    SimpTopOpt, cantilever_scene, mbb_beam_scene, lbracket_scene,
    save_density_png, unit_element_stiffness, direct_static_solve,
    cg_static_solve, DensityFilter, heaviside_project, heaviside_deriv)

__all__ = [
    "FemSolid",
    "ModalResult", "ModalTet4Solver",
    "ContactState", "DropCase", "DropStudyResult", "LenovoDropCaseSpec",
    "RigidPlaneTarget", "WeightDropContactCase", "WeightDropEquivalentCase",
    "concrete_vinyl_target",
    "impact_velocity_from_height", "lauan_wood_target",
    "lenovo_h112_contact_cases", "lenovo_h112_equivalent_cases",
    "lenovo_h112_weight_drop_spec", "lenovo_h117_bare_system_cases",
    "rigid_plane_contact", "run_equivalent_weight_drop",
    "run_fem_drop_study", "run_weight_drop_contact", "steel_plate_target",
    "von_mises_stress",
    # SIMP topology-optimisation MVP (compliance minimisation on Tet4)
    "SimpTopOpt", "cantilever_scene", "mbb_beam_scene", "lbracket_scene",
    "save_density_png", "unit_element_stiffness", "direct_static_solve",
    "cg_static_solve", "DensityFilter", "heaviside_project", "heaviside_deriv",
]
