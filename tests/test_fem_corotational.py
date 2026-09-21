from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.fem_corotational_ref import (
    corotational_tet4_response,
    rotation_matrix,
)
from scripts.fem_ref import distorted_cube, lame_parameters, tet4_geometry
from simtalks.solid.fem_explicit import FemSolid


def _solid(nodes, elements, *, E=1.0e6, nu=0.27, rho=1000.0, kinematics="corotational"):
    return FemSolid(
        nodes,
        elements,
        E=E,
        nu=nu,
        rho=rho,
        device="cpu",
        global_damping=0.0,
        kinematics=kinematics,
    )


def _scales(nodes, elements, E, nu):
    _, volumes = tet4_geometry(nodes, elements)
    volume = float(np.sum(volumes))
    mu, _ = lame_parameters(E, nu)
    return {
        "stress": mu,
        "force": mu * volume ** (2.0 / 3.0),
        "energy": mu * volume,
        "moment": mu * volume,
    }


def test_corotational_mode_is_opt_in_and_validated():
    mesh = distorted_cube()
    default = _solid(mesh.nodes, mesh.elements, kinematics="small_strain")
    corotated = _solid(mesh.nodes, mesh.elements)

    assert default.kinematics == "small_strain"
    assert corotated.kinematics == "corotational"
    with pytest.raises(ValueError, match="kinematics"):
        _solid(mesh.nodes, mesh.elements, kinematics="finite_strain")


@pytest.mark.parametrize("angle_deg", [30.0, 90.0, 150.0, 180.0])
def test_corotational_rigid_rotation_is_objective(angle_deg):
    mesh = distorted_cube()
    E = 2.3e6
    nu = 0.27
    solid = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    rotation = rotation_matrix((1.0, 2.0, -0.5), math.radians(angle_deg))
    current = mesh.nodes @ rotation.T + np.array([4.0, -3.0, 2.0])

    solid.set_state(x=current)
    force = solid.internal_force().astype(np.float64)
    stress = solid.element_stresses().astype(np.float64)
    energy = float(solid.strain_energy())
    scales = _scales(mesh.nodes, mesh.elements, E, nu)
    resultant = np.sum(force, axis=0)
    moment = np.sum(np.cross(current, force), axis=0)

    assert np.linalg.norm(force) / scales["force"] <= 1.0e-4
    assert np.max(np.linalg.norm(stress, axis=(1, 2))) / scales["stress"] <= 1.0e-5
    assert abs(energy) / scales["energy"] <= 1.0e-5
    assert np.linalg.norm(resultant) / scales["force"] <= 1.0e-5
    assert np.linalg.norm(moment) / scales["moment"] <= 1.0e-5
    assert abs(solid.minimum_deformation_jacobian() - 1.0) <= 2.0e-6


def test_rotated_small_strain_matches_fp64_oracle_and_covariance():
    mesh = distorted_cube()
    E = 1.7e7
    nu = 0.21
    gradient = np.array([
        [1.2e-3, 2.0e-4, -1.0e-4],
        [2.0e-4, -7.0e-4, 1.5e-4],
        [-1.0e-4, 1.5e-4, 5.0e-4],
    ])
    unrotated = mesh.nodes + mesh.nodes @ gradient.T
    rotation = rotation_matrix((0.3, -0.7, 1.2), math.radians(123.0))
    rotated = unrotated @ rotation.T + np.array([-2.0, 1.5, 0.7])

    base = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    base.set_state(x=unrotated)
    rotated_solid = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    rotated_solid.set_state(x=rotated)
    oracle = corotational_tet4_response(
        mesh.nodes, mesh.elements, rotated, E=E, nu=nu)

    force = rotated_solid.internal_force().astype(np.float64)
    stress = rotated_solid.element_stresses().astype(np.float64)
    energy = float(rotated_solid.strain_energy())
    force_ref = np.asarray(oracle["nodal_force"])
    stress_ref = np.asarray(oracle["cauchy_stress"])
    energy_ref = float(oracle["strain_energy"])

    # The stretch is nearly isotropic, so the blind golden permits the relaxed
    # fp32 clustered-singular-value limit of 5e-4.
    assert np.linalg.norm(force - force_ref) / np.linalg.norm(force_ref) <= 5.0e-4
    assert np.linalg.norm(stress - stress_ref) / np.linalg.norm(stress_ref) <= 5.0e-4
    assert abs(energy - energy_ref) / abs(energy_ref) <= 1.0e-5

    force_expected = base.internal_force().astype(np.float64) @ rotation.T
    stress_expected = np.einsum(
        "ij,ejk,lk->eil",
        rotation,
        base.element_stresses().astype(np.float64),
        rotation,
    )
    assert np.linalg.norm(force - force_expected) / np.linalg.norm(force_expected) <= 5.0e-4
    assert np.linalg.norm(stress - stress_expected) / np.linalg.norm(stress_expected) <= 5.0e-4
    # This compares two separately quantized fp32 states.  Keep the stricter
    # 1e-5 gate above for the implementation against the independent fp64
    # oracle, and allow one extra fp32 rounding unit for covariance.
    assert math.isclose(energy, base.strain_energy(), rel_tol=2.0e-5)


def test_corotational_recovers_infinitesimal_response_for_tiny_strain():
    mesh = distorted_cube()
    E = 3.0e6
    nu = 0.19
    gradient = np.array([
        [8.0e-6, 2.0e-6, 0.0],
        [2.0e-6, -4.0e-6, 1.0e-6],
        [0.0, 1.0e-6, 3.0e-6],
    ])
    current = mesh.nodes + mesh.nodes @ gradient.T
    small = _solid(mesh.nodes, mesh.elements, E=E, nu=nu, kinematics="small_strain")
    corotated = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    small.set_state(x=current)
    corotated.set_state(x=current)

    small_force = small.internal_force().astype(np.float64)
    corotated_force = corotated.internal_force().astype(np.float64)
    scales = _scales(mesh.nodes, mesh.elements, E, nu)
    assert np.linalg.norm(corotated_force - small_force) / scales["force"] <= 1.0e-4
    assert np.linalg.norm(corotated_force - small_force) / np.linalg.norm(small_force) <= 1.0e-2
    assert math.isclose(corotated.strain_energy(), small.strain_energy(), rel_tol=5.0e-3)


def test_corotational_rejects_manually_inverted_state():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    solid = _solid(nodes, elements)
    inverted = nodes.copy()
    inverted[[1, 2]] = inverted[[2, 1]]

    with pytest.raises(ValueError, match="positive deformation Jacobians"):
        solid.set_state(x=inverted)


def test_corotational_set_state_does_not_mutate_input_when_clamping_fixed_node():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    solid = FemSolid(
        nodes,
        elements,
        E=1.0e6,
        nu=0.25,
        rho=1000.0,
        device="cpu",
        fixed_nodes=[0],
        kinematics="corotational",
    )
    supplied = nodes.copy()
    supplied[0] = [0.1, 0.1, 0.1]
    original = supplied.copy()

    solid.set_state(x=supplied)

    np.testing.assert_array_equal(supplied, original)
    np.testing.assert_allclose(solid.positions()[0], nodes[0], atol=1.0e-7)


def test_corotational_elementwise_material_stress_scales():
    nodes = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0], [2.0, 0.0, 1.0],
    ])
    elements = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    solid = _solid(
        nodes,
        elements,
        E=np.array([1.0e6, 1.0e9]),
        nu=np.array([0.0, 0.0]),
        rho=np.array([1000.0, 1000.0]),
    )
    gradient = np.diag([1.0e-3, 0.0, 0.0])
    solid.set_state(x=nodes + nodes @ gradient.T)
    stress = solid.element_stresses().astype(np.float64)

    assert math.isclose(stress[1, 0, 0] / stress[0, 0, 0], 1000.0, rel_tol=2.0e-4)
