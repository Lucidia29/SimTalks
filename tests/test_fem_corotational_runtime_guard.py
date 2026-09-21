from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from simtalks.solid import (
    COROTATIONAL_JACOBIAN_MIN as PUBLIC_COROTATIONAL_JACOBIAN_MIN,
    CorotationalJacobianError as PublicCorotationalJacobianError,
)
from simtalks.solid.fem_explicit import (
    COROTATIONAL_JACOBIAN_MIN,
    CorotationalJacobianError,
    FemSolid,
)


def _unit_tet(*, kinematics="corotational", fixed_nodes=None):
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
        fixed_nodes=fixed_nodes,
        kinematics=kinematics,
    )
    return solid, nodes


def test_small_strain_path_does_not_allocate_runtime_monitor():
    solid, _ = _unit_tet(kinematics="small_strain")

    assert solid._corotational_failed_element is None
    assert solid._corotational_jacobian is None
    solid.step(0.01)


def test_runtime_guard_contract_is_public_from_solid_package():
    assert PublicCorotationalJacobianError is CorotationalJacobianError
    assert PUBLIC_COROTATIONAL_JACOBIAN_MIN == COROTATIONAL_JACOBIAN_MIN


@pytest.mark.parametrize(
    ("dt", "expected_jacobian"),
    [(0.5, 0.0), (0.6, -0.2)],
)
def test_post_integrate_guard_rejects_trial_state_without_committing(
    dt, expected_jacobian,
):
    solid, nodes = _unit_tet(fixed_nodes=[0, 1, 2])
    solid.set_driven_velocity([3], [0.0, 0.0, -2.0])
    accepted_positions = solid.positions().copy()

    with pytest.raises(CorotationalJacobianError) as caught:
        solid.step(dt)

    error = caught.value
    assert error.stage == "post_integrate"
    assert error.element_id == 0
    assert error.threshold == COROTATIONAL_JACOBIAN_MIN
    assert error.jacobian == pytest.approx(expected_jacobian, abs=2.0e-7)
    np.testing.assert_allclose(solid.positions(), accepted_positions, atol=0.0)
    np.testing.assert_allclose(solid.positions(), nodes, atol=0.0)


def test_pre_force_guard_rejects_directly_corrupted_state_deterministically():
    solid, nodes = _unit_tet()
    corrupted = nodes.copy()
    corrupted[3, 2] = -0.5
    displacement = corrupted - nodes
    solid.u = wp.array(displacement, dtype=wp.vec3d, device=solid.device)

    for _ in range(2):
        with pytest.raises(CorotationalJacobianError) as caught:
            solid.step(0.01)
        assert caught.value.stage == "pre_force"
        assert caught.value.element_id == 0
        assert caught.value.jacobian == pytest.approx(-0.5, abs=2.0e-7)


def test_multiple_failures_report_lowest_element_id_and_its_jacobian():
    first = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    second = first + np.array([2.0, 0.0, 0.0])
    nodes = np.vstack([first, second])
    elements = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    solid = FemSolid(
        nodes,
        elements,
        E=1.0e6,
        nu=0.25,
        rho=1000.0,
        device="cpu",
        kinematics="corotational",
    )
    corrupted = nodes.copy()
    corrupted[3, 2] = -0.25
    corrupted[7, 2] = -0.75
    solid.u = wp.array(
        corrupted - nodes,
        dtype=wp.vec3d,
        device=solid.device,
    )

    with pytest.raises(CorotationalJacobianError) as caught:
        solid.step(0.01)

    assert caught.value.element_id == 0
    assert caught.value.jacobian == pytest.approx(-0.25, abs=2.0e-7)


def test_post_integrate_guard_rejects_nonfinite_trial_state():
    solid, _ = _unit_tet()
    force = np.zeros((4, 3), dtype=np.float32)
    force[3, 2] = -np.finfo(np.float32).max
    accepted_positions = solid.positions().copy()

    with pytest.raises(CorotationalJacobianError) as caught:
        solid.step(100.0, f_ext=force)

    assert caught.value.stage == "post_integrate"
    assert caught.value.element_id == 0
    assert not np.isfinite(caught.value.jacobian)
    np.testing.assert_allclose(solid.positions(), accepted_positions, atol=0.0)


def test_valid_rigid_translation_steps_without_false_positive():
    solid, nodes = _unit_tet()
    velocity = np.array([0.2, -0.1, 0.05], dtype=np.float32)
    solid.set_velocity(np.broadcast_to(velocity, (4, 3)).copy())

    for _ in range(5):
        solid.step(0.02)

    expected = nodes + 5.0 * 0.02 * velocity
    np.testing.assert_allclose(solid.positions(), expected, atol=1.0e-6)
    assert solid.minimum_deformation_jacobian() == pytest.approx(1.0, abs=5.0e-6)
    assert solid.minimum_runtime_deformation_jacobian() == pytest.approx(
        1.0, abs=5.0e-6)


def test_positive_but_unsafe_manual_jacobian_is_rejected():
    solid, nodes = _unit_tet()
    nearly_flat = nodes.copy()
    nearly_flat[3, 2] = 0.5 * COROTATIONAL_JACOBIAN_MIN

    with pytest.raises(ValueError, match="positive deformation Jacobians"):
        solid.set_state(x=nearly_flat)


def test_small_elastic_step_remains_close_to_small_strain_path():
    corotated, nodes = _unit_tet(fixed_nodes=[0, 1, 2])
    small, _ = _unit_tet(kinematics="small_strain", fixed_nodes=[0, 1, 2])
    displacement = np.zeros_like(nodes)
    displacement[3] = [2.0e-6, -1.0e-6, 4.0e-6]
    corotated.set_displacement(displacement)
    small.set_displacement(displacement)
    dt = 0.05 * min(corotated.stable_dt(), small.stable_dt())

    corotated.step(dt)
    small.step(dt)

    np.testing.assert_allclose(
        corotated.positions(), small.positions(), rtol=0.0, atol=2.0e-7)
    np.testing.assert_allclose(
        corotated.velocities(), small.velocities(), rtol=2.0e-3, atol=2.0e-7)
