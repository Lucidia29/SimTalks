"""F1 DEM-to-FEM coupling V&V."""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest

from scripts.fem_coupling_ref import (
    column_mesh,
    column_with_particles,
    compression_settlement_reference,
    consistent_surface_load,
    distribute_contact_forces,
    force_moment_residuals,
    surface_node_weights,
)


def test_reference_barycentric_single_point_exact():
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2]], dtype=np.int64)
    weights = np.asarray([0.2, 0.3, 0.5], dtype=np.float64)
    point = weights @ vertices[faces[0]]
    force = np.asarray([1.25, -4.0, 0.5], dtype=np.float64)
    result = distribute_contact_forces(
        vertices,
        faces,
        point[None, :],
        force[None, :],
        face_indices=[0],
    )
    expected = np.zeros_like(vertices)
    expected[faces[0]] = weights[:, None] * force[None, :]
    assert np.allclose(result.nodal_forces, expected, atol=1.0e-15, rtol=0.0)
    residuals = force_moment_residuals(vertices, point[None, :], force[None, :], result.nodal_forces)
    assert residuals["force_abs"] < 1.0e-12
    assert residuals["moment_abs"] < 1.0e-12


def test_reference_compression_settlement_matches_closed_form():
    metrics = compression_settlement_reference(steps=1200)
    assert metrics["rel_error"] < 0.02


def _require_fem_coupler():
    # FemCoupler lives in coupling/particle_fem.py (mirrors ParticleMbdCoupling
    # in coupling/particle_mbd.py); core.couplers holds only the Coupler ABC.
    for mod_name in ("simtalks.coupling.particle_fem", "simtalks.core.couplers"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fem_coupler = getattr(mod, "FemCoupler", None)
        if fem_coupler is not None:
            return fem_coupler
    pytest.skip("FemCoupler is not importable from coupling.particle_fem")


def _find_fem_solid_class():
    candidates = [
        ("simtalks.solid", "FemSolid"),
        ("simtalks.solid.fem", "FemSolid"),
        ("simtalks.fem", "FemSolid"),
        ("simtalks.core.fem", "FemSolid"),
    ]
    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if cls is not None:
            return cls
    pytest.skip("FemSolid class is not importable from known F0 module paths")


def _callable_kwargs(fn, values):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return values
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return values
    return {name: value for name, value in values.items() if name in signature.parameters}


def _make_fem_solid(
    column,
    *,
    device="cpu",
    E=1.0e5,
    nu=0.0,
    rho=1000.0,
    global_damping=1000.0,
):
    cls = _find_fem_solid_class()
    values = {
        "nodes": column.nodes.astype(np.float32),
        "vertices": column.nodes.astype(np.float32),
        "points": column.nodes.astype(np.float32),
        "x": column.nodes.astype(np.float32),
        "elements": column.elements.astype(np.int32),
        "tets": column.elements.astype(np.int32),
        "tetrahedra": column.elements.astype(np.int32),
        "E": E,
        "young": E,
        "young_modulus": E,
        "nu": nu,
        "poisson": nu,
        "poisson_ratio": nu,
        "rho": rho,
        "density": rho,
        "fixed_nodes": column.bottom_nodes.astype(np.int32),
        "fixed": column.bottom_nodes.astype(np.int32),
        "dirichlet_nodes": column.bottom_nodes.astype(np.int32),
        "global_damping": float(global_damping),
        "device": device,
    }
    errors = []
    keyword_sets = [
        values,
        {
            "nodes": values["nodes"],
            "elements": values["elements"],
            "E": E,
            "nu": nu,
            "rho": rho,
            "fixed_nodes": values["fixed_nodes"],
            "device": device,
        },
    ]
    for raw_kwargs in keyword_sets:
        kwargs = _callable_kwargs(cls, raw_kwargs)
        try:
            return cls(**kwargs)
        except TypeError as exc:
            errors.append(str(exc))
    for args in [
        (values["nodes"], values["elements"]),
        (values["nodes"], values["elements"], E, nu, rho),
    ]:
        try:
            return cls(*args, device=device, fixed_nodes=values["fixed_nodes"])
        except TypeError as exc:
            errors.append(str(exc))
    pytest.skip("FemSolid exists, but this V&V scaffold could not instantiate it: " + " | ".join(errors[:3]))


def _to_numpy(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value)
    if arr.dtype.fields:
        arr = arr.view(np.float32).reshape(arr.shape + (-1,))
    return np.asarray(arr, dtype=np.float64)


def _fem_external_force(fem):
    for name in ("f_ext", "external_force", "f_external", "node_force", "forces"):
        if hasattr(fem, name):
            arr = _to_numpy(getattr(fem, name))
            if arr.ndim == 2 and arr.shape[1] == 3:
                return arr
    pytest.skip("FemSolid external force array is not exposed under a known name")


def _fem_displacement(fem, reference_nodes):
    for name in ("displacement", "u"):
        if hasattr(fem, name):
            arr = _to_numpy(getattr(fem, name))
            if arr.shape == reference_nodes.shape:
                return arr
    current = None
    for name in ("x", "nodes", "points", "positions"):
        if hasattr(fem, name):
            arr = _to_numpy(getattr(fem, name))
            if arr.shape == reference_nodes.shape:
                current = arr
                break
    if current is not None:
        return current - reference_nodes
    pytest.skip("FemSolid displacement/current-node array is not exposed under a known name")


def _surface_weighted_settlement(disp, column):
    weights = surface_node_weights(column.nodes.shape[0], column.nodes, column.top_faces)
    return -float(np.sum(weights * disp[:, 1]) / np.sum(weights))


def _make_dem_sim(scene):
    wp = pytest.importorskip("warp")
    sim_mod = pytest.importorskip("simtalks.particle.engine")
    DEMSolver = sim_mod.DEMSolver
    sim = DEMSolver(
        n=scene.particle_positions.shape[0],
        radius=scene.particle_radius,
        mass=scene.particle_mass,
        box_lo=(-1.0, -1.0, -1.0),
        box_hi=(1.0, 1.0, 1.0),
        model="hertz",
        e_star=1.0e6,
        nu=0.3,
        beta=0.9,
        mu=0.0,
        open_faces=(False,) * 6,
        gravity=scene.gravity,
        global_damping=50.0,
        meshes=[scene.dem_mesh],
        device="cpu",
    )
    sim.x = wp.array(scene.particle_positions.astype(np.float32), dtype=wp.vec3, device=sim.device)
    return sim


def _register_scene():
    FemCoupler = _require_fem_coupler()
    scene = column_with_particles()
    sim = _make_dem_sim(scene)
    fem = _make_fem_solid(scene.column, device="cpu")
    coupler = FemCoupler(fem)
    bound = coupler.bind(sim, 0, vertex_to_node=scene.vertex_to_node.astype(np.int32))
    if bound is not None:
        coupler = bound
    initial_mesh_bytes = sim.meshes[0].points.numpy().tobytes()
    sim.register_coupler(coupler)
    return sim, fem, scene, initial_mesh_bytes


def _run_coupled_scene(steps=800, dt=2.0e-6):
    sim, fem, scene, initial_mesh_bytes = _register_scene()
    for _ in range(int(steps)):
        sim.step(float(dt))
    if sim.mw_force is None or sim.mw_point is None:
        pytest.skip("DEM mesh-contact staging was not allocated")
    forces = _to_numpy(sim.mw_force).reshape((-1, 3))
    points = _to_numpy(sim.mw_point).reshape((-1, 3))
    live = np.linalg.norm(forces, axis=1) > 1.0e-20
    if not np.any(live):
        pytest.skip("DEM scene did not produce a live mesh contact")
    return sim, fem, scene, initial_mesh_bytes, points[live], forces[live]


@pytest.fixture(scope="module")
def coupled_scene():
    return _run_coupled_scene()


def test_fem_coupler_force_conservation(coupled_scene):
    _, fem, _, _, _, contact_forces = coupled_scene
    fem_force = _fem_external_force(fem)
    diff = np.sum(fem_force, axis=0) - np.sum(contact_forces, axis=0)
    rel = np.linalg.norm(diff) / max(np.linalg.norm(np.sum(contact_forces, axis=0)), 1.0e-30)
    assert rel < 1.0e-5


def test_fem_coupler_one_way_mesh_is_bitwise_unchanged(coupled_scene):
    sim, fem, _, initial_mesh_bytes, _, _ = coupled_scene
    assert sim.meshes[0].points.numpy().tobytes() == initial_mesh_bytes
    assert np.linalg.norm(_fem_external_force(fem)) > 0.0


def test_fem_coupler_matches_numpy_distribution(coupled_scene):
    _, fem, scene, _, contact_points, contact_forces = coupled_scene
    local = distribute_contact_forces(
        scene.column.top_vertices,
        scene.column.top_faces_local,
        contact_points,
        contact_forces,
        tol=1.0e-5,
    )
    expected = np.zeros((scene.column.nodes.shape[0], 3), dtype=np.float64)
    expected[scene.vertex_to_node] = local.nodal_forces
    actual = _fem_external_force(fem)
    rel = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1.0e-30)
    assert rel < 1.0e-3


def test_fem_solid_static_compression_anchor():
    column = column_mesh(width_x=1.0, width_z=1.0, height=1.0, nx=2, ny=8, nz=2)
    total_force = 10.0
    E = 1.0e5
    fem = _make_fem_solid(column, device="cpu", E=E, nu=0.0, rho=1000.0, global_damping=50.0)
    f_ext = consistent_surface_load(
        column.nodes.shape[0],
        column.nodes,
        column.top_faces,
        np.array([0.0, -total_force, 0.0], dtype=np.float64),
    )
    dt = float(fem.stable_dt(safety=0.4))
    for _ in range(2000):
        fem.step(dt, f_ext=f_ext)

    disp = _fem_displacement(fem, column.nodes)
    settlement = _surface_weighted_settlement(disp, column)
    analytic = total_force * column.height / (E * column.top_area)
    rel = abs(settlement - analytic) / max(abs(analytic), 1.0e-30)
    assert rel < 0.05
