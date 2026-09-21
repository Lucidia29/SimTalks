"""Regression for the CUDA large-rotation/small-strain precision failure.

The R33 thresholds are reused unchanged. The single-Tet oracle is algebraic,
independent of the Newton polar implementation and of the SVD reference.
"""
import math

import numpy as np
import pytest
import warp as wp

import scripts.fem_corotational_objectivity as r33
from simtalks.solid.fem_explicit import (
    FemSolid, CorotationalJacobianError, _proper_polar_rotation64,
)


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable; CPU passing does not qualify CUDA")
    return request.param


def _solid(nodes, elements, device, **kw):
    return FemSolid(nodes, elements, device=device, global_damping=0.,
                    kinematics="corotational", **kw)


def test_existing_r33_contract_on_both_backends(device, monkeypatch):
    def make(nodes, elements, E, nu, rho=1000., kinematics="corotational"):
        return FemSolid(nodes, elements, E=E, nu=nu, rho=rho, device=device,
                        global_damping=0., kinematics=kinematics)
    monkeypatch.setattr(r33, "_solid", make)
    payload = r33.build_payload()
    assert payload["gate"]["passed"], payload["gate"]["failure_reasons"]


def test_exact_rotated_tet_oracle_and_resisting_force_sign(device):
    X = np.vstack([np.zeros(3), np.eye(3)])
    conn = np.array([[0, 1, 2, 3]])
    c, s = .5, math.sqrt(3.)/2.
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    stretches = np.array([1.001, .9995, 1.0002])
    F = rotation @ np.diag(stretches)
    material_stress = np.diag([10800., -1200., 4400.])
    P = rotation @ material_stress
    gradients = np.vstack([-np.ones(3), np.eye(3)])
    expected_force = (P @ gradients.T).T/6.
    expected_stress = P @ F.T/1.0006995999
    expected_energy = 6.14/6.
    solid = _solid(X, conn, device, E=1e7, nu=.25, rho=1000.)
    # Operator-level test: provide exact fp64 u, avoiding the separate documented
    # set_state position encoding. Public R33 test above covers that encoding.
    solid.u = wp.array(X @ F.T-X, dtype=wp.vec3d, device=device)
    force = solid.internal_force().astype(float)
    stress = solid.element_stresses()[0].astype(float)
    assert np.linalg.norm(force-expected_force)/np.linalg.norm(expected_force) <= 5e-4
    assert np.linalg.norm(stress-expected_stress)/np.linalg.norm(expected_stress) <= 5e-4
    assert abs(solid.strain_energy()/expected_energy-1.) <= 1e-5
    # Positive energy gradient is subtracted by the integrator.
    assert np.dot(force[1], rotation[:, 0]) > 0.
    assert np.linalg.norm(force.sum(axis=0))/np.linalg.norm(expected_force) < 1e-6


@pytest.mark.parametrize("dt,expected_J", [(.5, 0.), (.6, -.2)])
def test_post_guard_retains_accepted_state_on_both_backends(device, dt, expected_J):
    X = np.vstack([np.zeros(3), np.eye(3)])
    solid = _solid(X, [[0, 1, 2, 3]], device, E=1e6, nu=.25, rho=1000.,
                   fixed_nodes=[0, 1, 2], mass_precision="float64")
    solid.set_driven_velocity([3], [0., 0., -2.])
    before = [a.numpy().copy() for a in (solid.x, solid.u, solid.v)]
    with pytest.raises(CorotationalJacobianError) as caught:
        solid.step(dt)
    assert caught.value.stage == "post_integrate"
    assert caught.value.element_id == 0
    assert caught.value.jacobian == pytest.approx(expected_J, abs=1e-6)
    for array, expected in zip((solid.x, solid.u, solid.v), before):
        np.testing.assert_array_equal(array.numpy(), expected)


def test_pre_guard_detects_directly_corrupted_device_state(device):
    X = np.vstack([np.zeros(3), np.eye(3)])
    solid = _solid(X, [[0, 1, 2, 3]], device, E=1e6, nu=.25, rho=1000.)
    displacement = np.zeros_like(X)
    displacement[3, 2] = -1.5
    solid.u = wp.array(displacement, dtype=wp.vec3d, device=device)
    with pytest.raises(CorotationalJacobianError) as caught:
        solid.step(.001)
    assert caught.value.stage == "pre_force"
    assert caught.value.element_id == 0
    assert caught.value.jacobian == pytest.approx(-.5)

@wp.kernel
def _polar_probe(F: wp.array(dtype=wp.mat33d), R: wp.array(dtype=wp.mat33d)):
    i = wp.tid()
    R[i] = _proper_polar_rotation64(F[i])


def test_six_newton_iterations_reach_double_precision_for_small_stretch(device):
    from scripts.fem_corotational_ref import rotation_matrix
    expected = np.array([
        rotation_matrix([1., 2., -.5], math.radians(a))
        for a in [30., 90., 150., 180.]
    ])
    # SPD stretch is known analytically, so this is an independent polar oracle.
    F = expected @ np.diag([1.005, .997, 1.002])
    fd = wp.array(F, dtype=wp.mat33d, device=device)
    rd = wp.empty(len(F), dtype=wp.mat33d, device=device)
    wp.launch(_polar_probe, len(F), inputs=[fd, rd], device=device)
    actual = rd.numpy()
    assert np.max(np.linalg.norm(actual.transpose(0, 2, 1) @ actual-np.eye(3), axis=(1, 2))) < 1e-14
    assert np.max(np.linalg.norm(actual-expected, axis=(1, 2))) < 1e-14
