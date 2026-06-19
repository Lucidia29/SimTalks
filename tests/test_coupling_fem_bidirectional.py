"""F2 bidirectional DEM<->FEM coupling V&V."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simtalks.coupling.particle_fem import FemCoupler
from simtalks.particle.engine import DEMSolver
from simtalks.solid import FemSolid
from scripts.fem_coupling_ref import column_mesh, hertz_normal_force, hertz_overlap_for_force


DEV = "cpu"
GRAVITY = 9.81
RADIUS = 8.0e-3
PARTICLE_DENSITY = 2500.0
PARTICLE_MASS = PARTICLE_DENSITY * 4.0 / 3.0 * math.pi * RADIUS**3
WEIGHT = PARTICLE_MASS * GRAVITY
E_STAR = 1.0e6
YOUNG = 2.0e4
STEPS = 40_000   # settle to true static equilibrium. After the auto/10 Hertz-damping
#                  fix (standard Tsuji form, ~2.24x stronger), the contact is more
#                  damped and creeps to the equilibrium overlap more slowly: at 10k
#                  steps the geometric overlap->force cross-check read 0.82*WEIGHT
#                  (under-settled); it converges to the plateau 0.97*WEIGHT by 40k
#                  (== 80k). The direct contact_load==WEIGHT check passed throughout.
DT = 2.0e-6


@dataclass(frozen=True)
class CoupledRun:
    sim: DEMSolver
    fem: FemSolid
    column: object
    coupler: FemCoupler
    initial_particle_y: float
    final_particle_y: float
    initial_mesh_points: np.ndarray
    final_mesh_points: np.ndarray
    contact_forces: np.ndarray


def _to_numpy(value) -> np.ndarray:
    if callable(value):
        value = value()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value)
    if arr.dtype.fields:
        arr = arr.view(np.float32).reshape(arr.shape + (-1,))
    return np.asarray(arr, dtype=np.float64)


def _fem_positions(fem: FemSolid, reference_shape: tuple[int, int]) -> np.ndarray:
    for name in ("positions", "x", "nodes", "points"):
        if not hasattr(fem, name):
            continue
        try:
            arr = _to_numpy(getattr(fem, name))
        except (TypeError, ValueError):
            continue
        if arr.shape == reference_shape:
            return arr
    pytest.fail("FemSolid current absolute positions are not exposed under a known name")


def _fem_external_force(fem: FemSolid) -> np.ndarray:
    for name in ("f_ext", "external_force", "f_external", "node_force", "forces"):
        if not hasattr(fem, name):
            continue
        try:
            arr = _to_numpy(getattr(fem, name))
        except (TypeError, ValueError):
            continue
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr
    pytest.fail("FemSolid external force array is not exposed under a known name")


def _make_column_scene():
    column = column_mesh(width_x=0.04, width_z=0.04, height=0.08, nx=2, ny=8, nz=2, top_y=0.0)
    mesh = {
        "vertices": column.top_vertices.astype(float).tolist(),
        "faces": column.top_faces_local.reshape(-1).astype(int).tolist(),
    }
    return column, mesh


def _run_scene(*, bidirectional: bool) -> CoupledRun:
    column, mesh = _make_column_scene()
    initial_overlap = 1.02 * hertz_overlap_for_force(WEIGHT, radius=RADIUS, e_star=E_STAR)
    initial_y = RADIUS - initial_overlap
    sim = DEMSolver(
        n=1,
        radius=RADIUS,
        mass=PARTICLE_MASS,
        box_lo=(-1.0, -1.0, -1.0),
        box_hi=(1.0, 1.0, 1.0),
        model="hertz",
        e_star=E_STAR,
        nu=0.3,
        beta=0.9,
        mu=0.0,
        open_faces=(False,) * 6,
        gravity=(0.0, -GRAVITY, 0.0),
        global_damping=100.0,
        meshes=[mesh],
        device=DEV,
    )
    sim.x = wp.array(np.array([[0.0, initial_y, 0.0]], dtype=np.float32), dtype=wp.vec3, device=sim.device)

    fem = FemSolid(
        column.nodes.astype(np.float32),
        column.elements.astype(np.int32),
        E=YOUNG,
        nu=0.0,
        rho=1000.0,
        fixed_nodes=column.bottom_nodes.astype(np.int32),
        global_damping=2.0,
        device=DEV,
    )
    coupler = FemCoupler(fem, bidirectional=bidirectional)
    bound = coupler.bind(sim, 0, vertex_to_node=column.vertex_to_node.astype(np.int32))
    if bound is not None:
        coupler = bound
    initial_mesh = sim.meshes[0].points.numpy().copy()
    sim.register_coupler(coupler)

    for _ in range(STEPS):
        sim.step(DT)

    if sim.mw_force is None:
        pytest.fail("DEM mesh-contact staging was not allocated")
    all_forces = _to_numpy(sim.mw_force).reshape((-1, 3))
    live = np.linalg.norm(all_forces, axis=1) > 1.0e-20
    if not np.any(live):
        pytest.fail("bidirectional DEM/FEM scene did not produce a live mesh contact")

    return CoupledRun(
        sim=sim,
        fem=fem,
        column=column,
        coupler=coupler,
        initial_particle_y=float(initial_y),
        final_particle_y=float(sim.x.numpy()[0, 1]),
        initial_mesh_points=initial_mesh,
        final_mesh_points=sim.meshes[0].points.numpy().copy(),
        contact_forces=all_forces[live],
    )


@pytest.fixture(scope="module")
def f1_run() -> CoupledRun:
    return _run_scene(bidirectional=False)


@pytest.fixture(scope="module")
def f2_run() -> CoupledRun:
    return _run_scene(bidirectional=True)


def _center_surface_settlement(run: CoupledRun) -> float:
    particle_xz = run.sim.x.numpy()[0, [0, 2]].astype(np.float64)
    center = int(np.argmin(np.linalg.norm(run.initial_mesh_points[:, [0, 2]] - particle_xz[None, :], axis=1)))
    return float(run.initial_mesh_points[center, 1] - run.final_mesh_points[center, 1])


def test_bidirectional_particle_follows_deformed_skin(f1_run: CoupledRun, f2_run: CoupledRun):
    extra_particle_settlement = f1_run.final_particle_y - f2_run.final_particle_y
    surface_settlement = _center_surface_settlement(f2_run)

    assert f2_run.coupler.owned_meshes == (0,)
    assert surface_settlement > 5.0e-5
    assert extra_particle_settlement == pytest.approx(surface_settlement, rel=0.10)

    surface_y = -surface_settlement
    overlap = surface_y - (f2_run.final_particle_y - RADIUS)
    assert overlap > 0.0
    hertz_force = hertz_normal_force(overlap, radius=RADIUS, e_star=E_STAR)
    assert hertz_force == pytest.approx(WEIGHT, rel=0.15)

    contact_load = -float(np.sum(f2_run.contact_forces, axis=0)[1])
    assert contact_load == pytest.approx(WEIGHT, rel=0.08)


def test_bidirectional_mesh_writeback_matches_fem_nodes(f2_run: CoupledRun):
    positions = _fem_positions(f2_run.fem, f2_run.column.nodes.shape)
    expected = positions[f2_run.column.vertex_to_node]
    max_abs = float(np.max(np.abs(f2_run.final_mesh_points - expected)))
    assert max_abs < 1.0e-5


def test_f1_vs_f2_mesh_motion_difference(f1_run: CoupledRun, f2_run: CoupledRun):
    assert f1_run.final_mesh_points.tobytes() == f1_run.initial_mesh_points.tobytes()
    assert np.max(np.abs(f2_run.final_mesh_points - f2_run.initial_mesh_points)) > 5.0e-5
    assert f2_run.final_particle_y < f1_run.final_particle_y - 5.0e-5


def test_bidirectional_force_conservation(f2_run: CoupledRun):
    fem_force = _fem_external_force(f2_run.fem)
    diff = np.sum(fem_force, axis=0) - np.sum(f2_run.contact_forces, axis=0)
    rel = np.linalg.norm(diff) / max(np.linalg.norm(np.sum(f2_run.contact_forces, axis=0)), 1.0e-30)
    assert rel < 1.0e-5


def test_bidirectional_false_falls_back_to_f1_one_way(f1_run: CoupledRun):
    assert f1_run.coupler.owned_meshes == ()
    assert f1_run.final_mesh_points.tobytes() == f1_run.initial_mesh_points.tobytes()
    assert np.linalg.norm(_fem_external_force(f1_run.fem)) > 0.0
    contact_load = -float(np.sum(f1_run.contact_forces, axis=0)[1])
    assert contact_load == pytest.approx(WEIGHT, rel=0.08)
