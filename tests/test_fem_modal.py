from __future__ import annotations

import numpy as np
import pytest

from scripts.fem_ref import slender_bar
from simtalks.solid.fem_modal import ModalTet4Solver


def _single_tet():
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    return nodes, elements


def _axial_fixed_dofs(mesh) -> list[int]:
    fixed: list[int] = []
    for node in range(mesh.nodes.shape[0]):
        fixed.extend([3 * node + 1, 3 * node + 2])  # suppress bending/transverse modes
    for node in mesh.left_nodes:
        fixed.append(3 * int(node))                 # fixed-free axial bar
    return fixed


@pytest.mark.parametrize("mass_model", ["lumped", "consistent"])
def test_free_free_tet_has_six_rigid_modes_and_mass_orthogonality(mass_model):
    nodes, elements = _single_tet()
    solver = ModalTet4Solver(
        nodes,
        elements,
        E=3.0,
        nu=0.2,
        rho=2.0,
        mass_model=mass_model,
    )
    modes = solver.solve_modes(n_modes=8, include_rigid=True)

    scale = max(float(np.max(modes.eigenvalues)), 1.0)
    assert np.max(np.abs(modes.eigenvalues[:6])) < 1.0e-10 * scale
    assert np.all(modes.eigenvalues[6:] > 1.0e-8 * scale)

    mass_gram = solver.modal_mass_matrix(modes)
    stiff_gram = solver.modal_stiffness_matrix(modes)
    assert np.max(np.abs(mass_gram - np.eye(modes.n_modes))) < 1.0e-12
    assert np.max(np.abs(stiff_gram - np.diag(modes.eigenvalues))) < 1.0e-10 * scale


@pytest.mark.parametrize("mass_model", ["lumped", "consistent"])
def test_fixed_free_axial_bar_frequency_matches_closed_form(mass_model):
    L = 1.0
    E = 1.0
    rho = 1.0
    mesh = slender_bar(L=L, n_axial=12)
    solver = ModalTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=0.0,
        rho=rho,
        fixed_dofs=_axial_fixed_dofs(mesh),
        mass_model=mass_model,
    )

    modes = solver.solve_modes(n_modes=4)
    exact = np.sqrt(E / rho) / (4.0 * L)
    rel = abs(float(modes.frequencies_hz[0]) - exact) / exact
    assert rel < 0.01
    assert np.all(np.diff(modes.frequencies_hz) > 0.0)
    assert np.allclose(modes.mode_matrix[:, solver.fixed_dofs], 0.0)


def test_free_vibration_reconstructs_single_modal_coordinate():
    mesh = slender_bar(L=1.0, n_axial=10)
    solver = ModalTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=1.0,
        nu=0.0,
        rho=1.0,
        fixed_dofs=_axial_fixed_dofs(mesh),
    )
    modes = solver.solve_modes(n_modes=1)
    u0 = 2.0e-4 * modes.modes[0]
    period = float(modes.periods[0])
    response = solver.free_vibration_response(
        np.array([0.0, 0.25 * period, 0.5 * period]),
        u0,
        modes=modes,
    )

    norm0 = np.linalg.norm(u0)
    assert np.linalg.norm(response[0] - u0) / norm0 < 1.0e-12
    assert np.linalg.norm(response[1]) / norm0 < 1.0e-12
    assert np.linalg.norm(response[2] + u0) / norm0 < 1.0e-12


def test_damped_free_vibration_matches_modal_envelope():
    mesh = slender_bar(L=1.0, n_axial=10)
    solver = ModalTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=1.0,
        nu=0.0,
        rho=1.0,
        fixed_dofs=_axial_fixed_dofs(mesh),
    )
    modes = solver.solve_modes(n_modes=1)
    zeta = 0.05
    omega = float(modes.angular_frequencies[0])
    wd = omega * np.sqrt(1.0 - zeta * zeta)
    damped_period = 2.0 * np.pi / wd
    u0 = 3.0e-4 * modes.modes[0]
    response = solver.free_vibration_response(
        np.array([0.0, damped_period]),
        u0,
        modes=modes,
        damping_ratios=zeta,
    )

    expected = np.exp(-zeta * omega * damped_period) * u0
    assert np.linalg.norm(response[0] - u0) / np.linalg.norm(u0) < 1.0e-12
    assert np.linalg.norm(response[1] - expected) / np.linalg.norm(u0) < 1.0e-12


def test_harmonic_response_peaks_near_first_axial_mode():
    mesh = slender_bar(L=1.0, n_axial=12)
    solver = ModalTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=1.0,
        nu=0.0,
        rho=1.0,
        fixed_dofs=_axial_fixed_dofs(mesh),
    )
    modes = solver.solve_modes(n_modes=6)
    load = np.zeros_like(mesh.nodes)
    load[mesh.right_nodes, 0] = 1.0 / len(mesh.right_nodes)
    f1 = float(modes.frequencies_hz[0])
    response = solver.frequency_response(
        load,
        np.array([0.5 * f1, f1, 1.5 * f1]),
        modes=modes,
        damping_ratios=0.02,
    )
    amp = np.linalg.norm(response[:, mesh.right_nodes, 0], axis=1)

    assert amp[1] > 5.0 * amp[0]
    assert amp[1] > 5.0 * amp[2]


def test_frequency_response_fails_loud_at_undamped_resonance():
    mesh = slender_bar(L=1.0, n_axial=8)
    solver = ModalTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=1.0,
        nu=0.0,
        rho=1.0,
        fixed_dofs=_axial_fixed_dofs(mesh),
    )
    modes = solver.solve_modes(n_modes=1)
    load = np.zeros_like(mesh.nodes)
    load[mesh.right_nodes, 0] = 1.0 / len(mesh.right_nodes)

    with pytest.raises(ValueError, match="singular harmonic response"):
        solver.frequency_response(load, np.array([modes.frequencies_hz[0]]), modes=modes)


@pytest.mark.parametrize("mass_model", ["lumped", "consistent"])
def test_project_initial_state_rejects_nonzero_constrained_dofs(mass_model):
    nodes, elements = _single_tet()
    solver = ModalTet4Solver(
        nodes,
        elements,
        E=1.0,
        nu=0.25,
        rho=1.0,
        fixed_nodes=[0],
        mass_model=mass_model,
    )
    modes = solver.solve_modes(n_modes=1)
    displacement = np.zeros_like(nodes)
    displacement[0, 0] = 1.0e-3
    velocity = np.zeros_like(nodes)
    velocity[0, 1] = 1.0e-3

    with pytest.raises(ValueError, match="displacement must be zero"):
        solver.project_initial_state(displacement, modes=modes)
    with pytest.raises(ValueError, match="velocity must be zero"):
        solver.project_initial_state(np.zeros_like(nodes), velocity, modes=modes)


def test_modal_solver_exposes_abi_capabilities_and_observables():
    nodes, elements = _single_tet()
    solver = ModalTet4Solver(nodes, elements, E=1.0, nu=0.25, rho=1.0, fixed_nodes=[0])
    caps = solver.capabilities()

    assert caps.domain == "solid"
    assert caps.method == "fem_modal"
    assert caps.steppable is False
    assert caps.deterministic is True
    assert solver.observe("frequencies_hz").ndim == 1
    assert solver.observe("stiffness_matrix").shape == (12, 12)
    assert solver.observe("nodal_mass").shape == (4,)
