from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.fem_ref import NumpyTet4Solver, distorted_cube, slender_bar


_fem_mod = pytest.importorskip("simtalks.solid.fem_explicit")
FemSolid = _fem_mod.FemSolid


def _make_solid(mesh, *, E=1.0, nu=0.0, rho=1.0, fixed_nodes=None):
    return FemSolid(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        device="cpu",
        fixed_nodes=fixed_nodes,
        global_damping=0.0,
    )


def _two_tet_mesh():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 1.0],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    return nodes, elems


def _assign_state_array(obj, names, value, label: str) -> None:
    value = np.asarray(value, dtype=np.float64)
    for name in names:
        if not hasattr(obj, name):
            continue
        target = getattr(obj, name)
        try:
            if np.shape(target) == value.shape:
                target[...] = value
                return
        except Exception:
            pass
    raise AssertionError(
        f"FemSolid must expose mutable {label} state or a test setter for algebraic V&V"
    )


def _set_positions(solid, positions) -> None:
    if hasattr(solid, "set_state"):
        solid.set_state(x=np.asarray(positions, dtype=np.float64))
        return
    if hasattr(solid, "set_displacement"):
        base = getattr(solid, "reference", None)
        if base is None:
            base = getattr(solid, "X", None)
        if base is not None:
            solid.set_displacement(np.asarray(positions, dtype=np.float64) - np.asarray(base))
            return
    _assign_state_array(
        solid,
        ("current", "x", "positions", "node_positions", "nodes_current"),
        positions,
        "current-position",
    )


def _set_velocity(solid, velocity) -> None:
    vel = np.asarray(velocity, dtype=np.float64)
    if hasattr(solid, "set_state"):
        solid.set_state(v=vel)
        return
    if hasattr(solid, "set_velocity"):
        nodes = np.arange(vel.shape[0], dtype=np.int64)
        try:
            solid.set_velocity(nodes, vel)
        except TypeError:
            solid.set_velocity(vel)
        return
    _assign_state_array(
        solid,
        ("velocity", "v", "velocities", "node_velocities"),
        vel,
        "velocity",
    )


def _all_displacements(solid, n_nodes: int) -> np.ndarray:
    return np.asarray([solid.node_disp(i) for i in range(n_nodes)], dtype=np.float64)


def _public_force_wave(SolverClass) -> dict[str, float]:
    L = 1.0
    E = 1.0
    rho = 1.0
    mesh = slender_bar(L=L, n_axial=80)
    solid = SolverClass(mesh.nodes, mesh.elements, E=E, nu=0.0, rho=rho)
    dt = float(solid.stable_dt()) * 0.5
    steps = int(math.ceil(1.35 * L / math.sqrt(E / rho) / dt))
    pulse_steps = 4
    force = np.zeros_like(mesh.nodes)
    force[mesh.left_nodes, 0] = 1.0e-6 / len(mesh.left_nodes)
    signal = np.empty(steps + 1, dtype=np.float64)
    signal[0] = float(np.mean([solid.node_disp(i)[0] for i in mesh.right_nodes]))
    for i in range(1, steps + 1):
        solid.step(dt, f_ext=force if i <= pulse_steps else None)
        signal[i] = float(np.mean([solid.node_disp(j)[0] for j in mesh.right_nodes]))
    signal = np.abs(signal)
    threshold = 0.20 * float(np.max(signal))
    hit = np.flatnonzero(signal >= threshold)
    assert hit.size, "far-end signal never crossed wavefront threshold"
    idx = int(hit[0])
    assert idx > 0, "wavefront threshold crossed at t=0"
    y0 = signal[idx - 1]
    y1 = signal[idx]
    alpha = (threshold - y0) / (y1 - y0) if y1 > y0 else 1.0
    arrival = (idx - 1 + float(np.clip(alpha, 0.0, 1.0))) * dt
    measured = L / arrival
    exact = math.sqrt(E / rho)
    return {"c_measured": measured, "c_exact": exact, "rel_error": abs(measured - exact) / exact}


def test_patch_constant_strain_energy_and_internal_balance():
    mesh = distorted_cube()
    E = 17.0
    nu = 0.21
    rho = 2.5
    gradient = np.array(
        [
            [0.013, -0.007, 0.004],
            [0.005, -0.011, 0.006],
            [-0.003, 0.008, 0.009],
        ],
        dtype=np.float64,
    )
    displacement = mesh.nodes @ gradient.T
    target_positions = mesh.nodes + displacement

    ref = NumpyTet4Solver(mesh.nodes, mesh.elements, E=E, nu=nu, rho=rho)
    ref.set_displacement(displacement)
    solid = _make_solid(mesh, E=E, nu=nu, rho=rho)
    _set_positions(solid, target_positions)
    _set_velocity(solid, np.zeros_like(mesh.nodes))

    expected_energy = ref.strain_energy()
    got_energy = float(solid.strain_energy())
    assert abs(got_energy - expected_energy) / max(abs(expected_energy), 1.0e-30) < 1.0e-5

    interior_before = np.asarray([solid.node_disp(i) for i in mesh.interior_nodes])
    dt = float(solid.stable_dt()) * 1.0e-4
    solid.step(dt, f_ext=np.zeros_like(mesh.nodes))
    interior_after = np.asarray([solid.node_disp(i) for i in mesh.interior_nodes])
    assert np.linalg.norm(interior_after - interior_before) < 1.0e-10


def test_wave_speed_anchor_against_closed_form():
    measured = _public_force_wave(FemSolid)
    assert measured["rel_error"] < 0.03


def test_energy_drift_and_rigid_translation_sanity():
    L = 1.0
    E = 1.0
    rho = 1.0
    mesh = slender_bar(L=L, n_axial=50)
    solid = _make_solid(mesh, E=E, nu=0.0, rho=rho, fixed_nodes=mesh.left_nodes)
    dt = float(solid.stable_dt()) * 0.08
    disp = np.zeros_like(mesh.nodes)
    disp[:, 0] = 1.0e-3 * np.sin(0.5 * math.pi * mesh.nodes[:, 0] / L)
    _set_positions(solid, mesh.nodes + disp)
    _set_velocity(solid, np.zeros_like(mesh.nodes))
    e0 = float(solid.kinetic_energy()) + float(solid.strain_energy())
    steps = int(math.ceil(5.0 * (4.0 * L / math.sqrt(E / rho)) / dt))
    for _ in range(steps):
        solid.step(dt)
    e1 = float(solid.kinetic_energy()) + float(solid.strain_energy())
    assert abs(e1 - e0) / max(abs(e0), 1.0e-30) < 0.01

    cube = distorted_cube()
    rigid = _make_solid(cube, E=3.0, nu=0.19, rho=2.0)
    v0 = np.array([0.17, -0.04, 0.09], dtype=np.float64)
    _set_velocity(rigid, np.broadcast_to(v0, cube.nodes.shape).copy())
    ke0 = float(rigid.kinetic_energy())
    dt_rigid = float(rigid.stable_dt()) * 0.25
    for _ in range(25):
        rigid.step(dt_rigid)
    ke1 = float(rigid.kinetic_energy())
    assert abs(ke1 - ke0) / max(abs(ke0), 1.0e-30) < 1.0e-6
    assert float(rigid.strain_energy()) < 1.0e-8


def test_short_transient_matches_numpy_reference():
    mesh = slender_bar(L=1.0, n_axial=24)
    E = 2.0
    nu = 0.0
    rho = 1.5
    solid = _make_solid(mesh, E=E, nu=nu, rho=rho, fixed_nodes=mesh.left_nodes)
    ref = NumpyTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        fixed_nodes=mesh.left_nodes,
    )
    dt = min(float(solid.stable_dt()), ref.stable_dt()) * 0.2
    force = np.zeros_like(mesh.nodes)
    force[mesh.right_nodes, 0] = 2.0e-5 / len(mesh.right_nodes)
    for i in range(80):
        f_ext = force if i < 20 else None
        solid.step(dt, f_ext=f_ext)
        ref.step(dt, f_ext=f_ext)
    got = _all_displacements(solid, mesh.nodes.shape[0])
    expected = ref.displacement
    rel = np.linalg.norm(got - expected) / max(np.linalg.norm(expected), 1.0e-30)
    assert rel < 1.0e-3


def test_elementwise_material_recovers_element_stress_and_mass():
    nodes, elems = _two_tet_mesh()
    solid = FemSolid(
        nodes,
        elems,
        E=np.asarray([2.0, 8.0]),
        nu=np.asarray([0.0, 0.0]),
        rho=np.asarray([1.0, 4.0]),
        device="cpu",
    )
    assert solid.material_mode == "elementwise_isotropic"
    np.testing.assert_allclose(solid.m_node.numpy()[:4], np.full(4, 1.0 / 24.0))
    np.testing.assert_allclose(solid.m_node.numpy()[4:], np.full(4, 4.0 / 24.0))

    gradient = np.diag([1.0e-3, 0.0, 0.0])
    _set_positions(solid, nodes + nodes @ gradient.T)
    stress = solid.element_stresses().astype(np.float64)
    assert math.isclose(stress[0, 0, 0], 2.0e-3, rel_tol=1.0e-4)
    assert math.isclose(stress[1, 0, 0], 8.0e-3, rel_tol=1.0e-4)
    assert math.isclose(stress[1, 0, 0] / stress[0, 0, 0], 4.0, rel_tol=1.0e-4)


def test_elementwise_material_stable_dt_uses_stiffest_element():
    nodes, elems = _two_tet_mesh()
    multi = FemSolid(
        nodes,
        elems,
        E=np.asarray([2.0, 18.0]),
        nu=np.asarray([0.0, 0.0]),
        rho=np.asarray([1.0, 1.0]),
        device="cpu",
    )
    tet0 = FemSolid(nodes[:4], np.asarray([[0, 1, 2, 3]]),
                    E=2.0, nu=0.0, rho=1.0, device="cpu")
    tet1 = FemSolid(nodes[4:], np.asarray([[0, 1, 2, 3]]),
                    E=18.0, nu=0.0, rho=1.0, device="cpu")
    assert math.isclose(
        multi.stable_dt(safety=1.0),
        min(tet0.stable_dt(safety=1.0), tet1.stable_dt(safety=1.0)),
        rel_tol=1.0e-12,
    )
    assert multi.stable_dt(safety=1.0) == tet1.stable_dt(safety=1.0)


def test_elementwise_material_validation_rejects_bad_arrays():
    nodes, elems = _two_tet_mesh()
    with pytest.raises(ValueError, match="E must be a scalar"):
        FemSolid(nodes, elems, E=[1.0, 2.0, 3.0], nu=0.0, rho=1.0, device="cpu")
    with pytest.raises(ValueError, match="rho must be positive"):
        FemSolid(nodes, elems, E=[1.0, 2.0], nu=0.0, rho=[1.0, -1.0],
                 device="cpu")
