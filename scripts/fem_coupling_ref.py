"""Independent fp64 reference for F1 DEM-to-FEM one-way coupling.

The reference intentionally stays NumPy-only.  It covers two textbook anchors:
consistent nodal distribution of point forces on triangular faces, and axial
compression settlement of a Tet4 column against ``delta = F H / (E A)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Iterable

import numpy as np

try:  # script execution: python scripts/fem_coupling_ref.py
    from .fem_ref import NumpyTet4Solver
except ImportError:  # pragma: no cover
    from fem_ref import NumpyTet4Solver


@dataclass(frozen=True)
class SurfaceForceResult:
    nodal_forces: np.ndarray
    face_indices: np.ndarray
    barycentric: np.ndarray


@dataclass(frozen=True)
class ColumnMesh:
    nodes: np.ndarray
    elements: np.ndarray
    bottom_nodes: np.ndarray
    top_nodes: np.ndarray
    top_faces: np.ndarray
    top_vertices: np.ndarray
    top_faces_local: np.ndarray
    vertex_to_node: np.ndarray
    top_area: float
    height: float


@dataclass(frozen=True)
class ParticleColumnScene:
    column: ColumnMesh
    dem_mesh: dict[str, list]
    vertex_to_node: np.ndarray
    particle_positions: np.ndarray
    particle_radius: float
    particle_mass: float
    gravity: tuple[float, float, float]


@dataclass(frozen=True)
class BidirectionalColumnEquilibrium:
    contact_force: float
    total_force: float
    particle_mass: float
    particle_count: int
    hertz_overlap: float
    surface_settlement: float
    linear_settlement: float
    analytic_settlement: float
    effective_stiffness: float
    f1_particle_settlement: float
    f2_particle_settlement: float
    f2_minus_f1_settlement: float
    particle_center_y: float
    hertz_force_residual_rel: float
    linear_vs_static_rel: float
    static_vs_analytic_rel: float


def _as_vec3_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3)")
    return np.ascontiguousarray(arr)


def _as_faces(values, name: str = "faces") -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim == 1:
        if arr.size % 3 != 0:
            raise ValueError(f"{name} flat array length must be a multiple of 3")
        arr = arr.reshape((-1, 3))
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (m, 3)")
    return np.ascontiguousarray(arr)


def triangle_area(vertices: np.ndarray) -> float:
    tri = _as_vec3_array(vertices, "vertices")
    if tri.shape[0] != 3:
        raise ValueError("triangle must have exactly 3 vertices")
    return float(0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))


def barycentric_coordinates(point, triangle) -> np.ndarray:
    """Return barycentric coordinates of ``point`` in a 3D triangle plane."""

    p = np.asarray(point, dtype=np.float64)
    tri = _as_vec3_array(triangle, "triangle")
    if p.shape != (3,) or tri.shape[0] != 3:
        raise ValueError("point must be vec3 and triangle must be (3, 3)")

    e0 = tri[1] - tri[0]
    e1 = tri[2] - tri[0]
    vp = p - tri[0]
    d00 = float(np.dot(e0, e0))
    d01 = float(np.dot(e0, e1))
    d11 = float(np.dot(e1, e1))
    d20 = float(np.dot(vp, e0))
    d21 = float(np.dot(vp, e1))
    denom = d00 * d11 - d01 * d01
    if abs(denom) <= 1.0e-30:
        raise ValueError("degenerate triangle")
    w1 = (d11 * d20 - d01 * d21) / denom
    w2 = (d00 * d21 - d01 * d20) / denom
    w0 = 1.0 - w1 - w2
    return np.array([w0, w1, w2], dtype=np.float64)


def locate_point_faces(vertices, faces, points, *, tol: float = 1.0e-10) -> tuple[np.ndarray, np.ndarray]:
    """Locate points on a triangular surface and return face ids + barycentrics.

    Points are expected to lie on the surface.  If a point is slightly outside
    because it came from fp32 contact staging, the nearest triangle projection
    is selected so the reference remains usable for V&V diagnostics.
    """

    verts = _as_vec3_array(vertices, "vertices")
    tri_ids = _as_faces(faces)
    pts = _as_vec3_array(points, "points")
    out_faces = np.empty(pts.shape[0], dtype=np.int64)
    out_bary = np.empty((pts.shape[0], 3), dtype=np.float64)

    for i, point in enumerate(pts):
        best_score = math.inf
        best_face = -1
        best_bary: np.ndarray | None = None
        for face_id, face in enumerate(tri_ids):
            tri = verts[face]
            bary = barycentric_coordinates(point, tri)
            reconstructed = bary @ tri
            distance = float(np.linalg.norm(reconstructed - point))
            outside = float(max(0.0, -np.min(bary), np.max(bary) - 1.0))
            score = distance + 1000.0 * outside
            if score < best_score:
                best_score = score
                best_face = face_id
                best_bary = bary
            if distance <= tol and np.all(bary >= -tol) and np.all(bary <= 1.0 + tol):
                best_face = face_id
                best_bary = bary
                break
        if best_bary is None:
            raise ValueError("surface has no faces")
        out_faces[i] = best_face
        out_bary[i] = best_bary
    return out_faces, out_bary


def distribute_contact_forces(
    vertices,
    faces,
    points,
    forces,
    *,
    face_indices: Iterable[int] | None = None,
    tol: float = 1.0e-10,
) -> SurfaceForceResult:
    """Distribute point forces to triangle vertices by barycentric weights."""

    verts = _as_vec3_array(vertices, "vertices")
    tri_ids = _as_faces(faces)
    pts = _as_vec3_array(points, "points")
    frc = _as_vec3_array(forces, "forces")
    if pts.shape[0] != frc.shape[0]:
        raise ValueError("points and forces must have the same length")

    if face_indices is None:
        used_faces, bary = locate_point_faces(verts, tri_ids, pts, tol=tol)
    else:
        used_faces = np.asarray(list(face_indices), dtype=np.int64)
        if used_faces.shape != (pts.shape[0],):
            raise ValueError("face_indices must have one entry per point")
        if np.any(used_faces < 0) or np.any(used_faces >= tri_ids.shape[0]):
            raise ValueError("face_indices out of range")
        bary = np.vstack(
            [
                barycentric_coordinates(point, verts[tri_ids[face_id]])
                for point, face_id in zip(pts, used_faces)
            ]
        )

    nodal = np.zeros_like(verts)
    for face_id, weights, force in zip(used_faces, bary, frc):
        face = tri_ids[int(face_id)]
        nodal[face] += weights[:, None] * force[None, :]
    return SurfaceForceResult(
        nodal_forces=nodal,
        face_indices=np.ascontiguousarray(used_faces),
        barycentric=np.ascontiguousarray(bary),
    )


def resultant_moment(points, forces, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    pts = _as_vec3_array(points, "points")
    frc = _as_vec3_array(forces, "forces")
    if pts.shape[0] != frc.shape[0]:
        raise ValueError("points and forces must have the same length")
    return np.sum(np.cross(pts - np.asarray(origin, dtype=np.float64), frc), axis=0)


def force_moment_residuals(vertices, points, forces, nodal_forces, origin=(0.0, 0.0, 0.0)) -> dict[str, float]:
    verts = _as_vec3_array(vertices, "vertices")
    pts = _as_vec3_array(points, "points")
    frc = _as_vec3_array(forces, "forces")
    nodal = _as_vec3_array(nodal_forces, "nodal_forces")
    if nodal.shape[0] != verts.shape[0]:
        raise ValueError("nodal force count must match vertex count")
    force_error = np.sum(nodal, axis=0) - np.sum(frc, axis=0)
    moment_error = resultant_moment(verts, nodal, origin) - resultant_moment(pts, frc, origin)
    return {
        "force_abs": float(np.linalg.norm(force_error)),
        "moment_abs": float(np.linalg.norm(moment_error)),
    }


def _tet_signed_volume(nodes: np.ndarray, elem: np.ndarray) -> float:
    edge_matrix = np.column_stack(
        (nodes[elem[1]] - nodes[elem[0]], nodes[elem[2]] - nodes[elem[0]], nodes[elem[3]] - nodes[elem[0]])
    )
    return float(np.linalg.det(edge_matrix) / 6.0)


def _orient_tets_positive(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    oriented = np.array(elements, dtype=np.int64, copy=True)
    for i, elem in enumerate(oriented):
        if _tet_signed_volume(nodes, elem) < 0.0:
            oriented[i, [0, 1]] = oriented[i, [1, 0]]
        if _tet_signed_volume(nodes, oriented[i]) <= 0.0:
            raise ValueError("encountered a degenerate or inverted Tet4")
    return np.ascontiguousarray(oriented)


def surface_area(nodes, faces) -> float:
    pts = _as_vec3_array(nodes, "nodes")
    tri_ids = _as_faces(faces)
    return float(sum(triangle_area(pts[face]) for face in tri_ids))


def surface_node_weights(n_nodes: int, nodes, faces) -> np.ndarray:
    pts = _as_vec3_array(nodes, "nodes")
    tri_ids = _as_faces(faces)
    weights = np.zeros(int(n_nodes), dtype=np.float64)
    for face in tri_ids:
        weights[face] += triangle_area(pts[face]) / 3.0
    return weights


def consistent_surface_load(n_nodes: int, nodes, faces, total_force) -> np.ndarray:
    """Consistent nodal load for uniform vector traction on a triangulated face."""

    pts = _as_vec3_array(nodes, "nodes")
    tri_ids = _as_faces(faces)
    total = np.asarray(total_force, dtype=np.float64)
    if total.shape != (3,):
        raise ValueError("total_force must be a vec3")
    area = surface_area(pts, tri_ids)
    if area <= 0.0:
        raise ValueError("surface area must be positive")
    traction_integral = total / area
    loads = np.zeros((int(n_nodes), 3), dtype=np.float64)
    for face in tri_ids:
        face_load = traction_integral * triangle_area(pts[face]) / 3.0
        loads[face] += face_load
    return loads


def column_mesh(
    *,
    width_x: float = 1.0,
    width_z: float = 1.0,
    height: float = 1.0,
    nx: int = 2,
    ny: int = 8,
    nz: int = 2,
    top_y: float = 0.0,
) -> ColumnMesh:
    """Create a Tet4 column with a triangulated top surface."""

    width_x = float(width_x)
    width_z = float(width_z)
    height = float(height)
    nx = int(nx)
    ny = int(ny)
    nz = int(nz)
    if min(width_x, width_z, height) <= 0.0:
        raise ValueError("column dimensions must be positive")
    if min(nx, ny, nz) < 1:
        raise ValueError("nx, ny, nz must be positive")

    nodes: list[list[float]] = []

    def node_id(i: int, j: int, k: int) -> int:
        return (j * (nz + 1) + k) * (nx + 1) + i

    bottom_y = top_y - height
    for j in range(ny + 1):
        y = bottom_y + height * j / ny
        for k in range(nz + 1):
            z = -0.5 * width_z + width_z * k / nz
            for i in range(nx + 1):
                x = -0.5 * width_x + width_x * i / nx
                nodes.append([x, y, z])
    nodes_arr = np.asarray(nodes, dtype=np.float64)

    elements: list[list[int]] = []
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                v000 = node_id(i, j, k)
                v100 = node_id(i + 1, j, k)
                v010 = node_id(i, j + 1, k)
                v110 = node_id(i + 1, j + 1, k)
                v001 = node_id(i, j, k + 1)
                v101 = node_id(i + 1, j, k + 1)
                v011 = node_id(i, j + 1, k + 1)
                v111 = node_id(i + 1, j + 1, k + 1)
                elements.extend(
                    [
                        [v000, v100, v110, v111],
                        [v000, v110, v010, v111],
                        [v000, v010, v011, v111],
                        [v000, v011, v001, v111],
                        [v000, v001, v101, v111],
                        [v000, v101, v100, v111],
                    ]
                )
    elements_arr = _orient_tets_positive(nodes_arr, np.asarray(elements, dtype=np.int64))

    top_faces: list[list[int]] = []
    j = ny
    for k in range(nz):
        for i in range(nx):
            a = node_id(i, j, k)
            b = node_id(i + 1, j, k)
            c = node_id(i + 1, j, k + 1)
            d = node_id(i, j, k + 1)
            top_faces.extend([[a, b, c], [a, c, d]])

    top_faces_arr = np.asarray(top_faces, dtype=np.int64)
    bottom_nodes = np.asarray([node_id(i, 0, k) for k in range(nz + 1) for i in range(nx + 1)], dtype=np.int64)
    top_nodes = np.asarray([node_id(i, ny, k) for k in range(nz + 1) for i in range(nx + 1)], dtype=np.int64)
    global_to_local = {int(node): i for i, node in enumerate(top_nodes)}
    top_faces_local = np.asarray(
        [[global_to_local[int(node)] for node in face] for face in top_faces_arr],
        dtype=np.int64,
    )
    area = surface_area(nodes_arr, top_faces_arr)
    return ColumnMesh(
        nodes=np.ascontiguousarray(nodes_arr),
        elements=elements_arr,
        bottom_nodes=np.ascontiguousarray(bottom_nodes),
        top_nodes=np.ascontiguousarray(top_nodes),
        top_faces=np.ascontiguousarray(top_faces_arr),
        top_vertices=np.ascontiguousarray(nodes_arr[top_nodes]),
        top_faces_local=np.ascontiguousarray(top_faces_local),
        vertex_to_node=np.ascontiguousarray(top_nodes),
        top_area=area,
        height=height,
    )


def compression_settlement_reference(
    *,
    total_force: float = 10.0,
    E: float = 1.0e5,
    nu: float = 0.0,
    rho: float = 1000.0,
    damping: float = 1000.0,
    steps: int = 2000,
    cfl: float = 0.20,
    mesh: ColumnMesh | None = None,
) -> dict[str, float]:
    """Relax a compressed Tet4 column and compare to ``F H / (E A)``."""

    if mesh is None:
        mesh = column_mesh()
    solver = NumpyTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=float(E),
        nu=float(nu),
        rho=float(rho),
        fixed_nodes=mesh.bottom_nodes,
        global_damping=float(damping),
    )
    f_ext = consistent_surface_load(
        mesh.nodes.shape[0],
        mesh.nodes,
        mesh.top_faces,
        np.array([0.0, -float(total_force), 0.0], dtype=np.float64),
    )
    dt = solver.stable_dt(cfl)
    solver.initialize_half_step(dt, f_ext=f_ext)
    for _ in range(int(steps)):
        solver.step(dt, f_ext=f_ext)

    weights = surface_node_weights(mesh.nodes.shape[0], mesh.nodes, mesh.top_faces)
    weighted_disp_y = float(np.sum(weights * solver.displacement[:, 1]) / np.sum(weights))
    settlement = -weighted_disp_y
    analytic = float(total_force) * mesh.height / (float(E) * mesh.top_area)
    rel_error = abs(settlement - analytic) / max(abs(analytic), 1.0e-300)
    vmax = float(np.max(np.linalg.norm(solver.velocity, axis=1)))
    return {
        "settlement": settlement,
        "analytic": analytic,
        "rel_error": float(rel_error),
        "dt": float(dt),
        "steps": float(steps),
        "top_area": float(mesh.top_area),
        "vmax": vmax,
    }


def column_with_particles(
    *,
    width_x: float = 0.04,
    width_z: float = 0.04,
    height: float = 0.08,
    nx: int = 2,
    ny: int = 8,
    nz: int = 2,
    particle_radius: float = 1.0e-3,
    particle_density: float = 2500.0,
    overlap: float = 2.0e-6,
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
) -> ParticleColumnScene:
    """Build a DEM mesh/FEM column scene with particles pressing the top face."""

    column = column_mesh(
        width_x=width_x,
        width_z=width_z,
        height=height,
        nx=nx,
        ny=ny,
        nz=nz,
        top_y=0.0,
    )
    half_x = 0.25 * float(width_x)
    half_z = 0.25 * float(width_z)
    y = float(particle_radius) - float(overlap)
    positions = np.asarray(
        [
            [-half_x, y, -half_z],
            [half_x, y, -half_z],
            [half_x, y, half_z],
            [-half_x, y, half_z],
        ],
        dtype=np.float64,
    )
    mass = float(particle_density) * 4.0 / 3.0 * math.pi * float(particle_radius) ** 3
    dem_mesh = {
        "vertices": column.top_vertices.astype(float).tolist(),
        "faces": column.top_faces_local.reshape(-1).astype(int).tolist(),
    }
    return ParticleColumnScene(
        column=column,
        dem_mesh=dem_mesh,
        vertex_to_node=column.vertex_to_node.copy(),
        particle_positions=positions,
        particle_radius=float(particle_radius),
        particle_mass=mass,
        gravity=tuple(float(v) for v in gravity),
    )


def hertz_normal_force(overlap: float, *, radius: float, e_star: float) -> float:
    """Textbook sphere-rigid-plane Hertz normal force for positive overlap."""

    overlap = float(overlap)
    radius = float(radius)
    e_star = float(e_star)
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if e_star <= 0.0:
        raise ValueError("e_star must be positive")
    if overlap <= 0.0:
        return 0.0
    return float(4.0 / 3.0 * e_star * math.sqrt(radius) * overlap ** 1.5)


def hertz_overlap_for_force(force: float, *, radius: float, e_star: float) -> float:
    """Invert ``F = 4/3 E* sqrt(R) overlap^(3/2)`` by bisection."""

    force = float(force)
    radius = float(radius)
    e_star = float(e_star)
    if force < 0.0:
        raise ValueError("force must be non-negative")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if e_star <= 0.0:
        raise ValueError("e_star must be positive")
    if force == 0.0:
        return 0.0

    lo = 0.0
    hi = max(radius * 1.0e-9, 1.0e-15)
    while hertz_normal_force(hi, radius=radius, e_star=e_star) < force:
        hi *= 2.0
        if hi > radius:
            raise RuntimeError("Hertz overlap solve exceeded particle radius")

    for _ in range(96):
        mid = 0.5 * (lo + hi)
        if hertz_normal_force(mid, radius=radius, e_star=e_star) < force:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def bidirectional_column_equilibrium(
    *,
    mesh: ColumnMesh | None = None,
    E: float = 5.0e4,
    nu: float = 0.0,
    rho: float = 1000.0,
    damping: float = 0.5,
    steps: int = 1600,
    cfl: float = 0.20,
    particle_radius: float = 5.0e-3,
    particle_density: float = 2500.0,
    particle_count: int = 1,
    gravity: float = 9.81,
    contact_e_star: float = 1.0e7,
    calibration_force: float | None = None,
) -> BidirectionalColumnEquilibrium:
    """Independent fp64 F2 quasi-static fixed point for a loaded FEM column.

    The static balance is solved from first principles:
    contact force per particle equals ``mg``; the FEM surface settlement under
    the total contact load is computed by the NumPy Tet4 solver; and the Hertz
    overlap is the inverse contact law at ``mg``.  F2 then differs from F1 by
    exactly the FEM surface settlement because the DEM collision mesh follows
    the deformed FEM skin.
    """

    if mesh is None:
        mesh = column_mesh(width_x=0.04, width_z=0.04, height=0.08, nx=2, ny=8, nz=2)
    particle_count = int(particle_count)
    if particle_count <= 0:
        raise ValueError("particle_count must be positive")

    particle_mass = float(particle_density) * 4.0 / 3.0 * math.pi * float(particle_radius) ** 3
    contact_force = particle_mass * abs(float(gravity))
    total_force = contact_force * particle_count
    if calibration_force is None:
        calibration_force = max(2.0 * total_force, total_force + 1.0e-12)

    static = compression_settlement_reference(
        total_force=total_force,
        E=E,
        nu=nu,
        rho=rho,
        damping=damping,
        steps=steps,
        cfl=cfl,
        mesh=mesh,
    )
    calibration = compression_settlement_reference(
        total_force=float(calibration_force),
        E=E,
        nu=nu,
        rho=rho,
        damping=damping,
        steps=steps,
        cfl=cfl,
        mesh=mesh,
    )
    surface_settlement = float(static["settlement"])
    effective_stiffness = float(calibration_force) / max(float(calibration["settlement"]), 1.0e-300)
    linear_settlement = total_force / effective_stiffness
    analytic_settlement = total_force * mesh.height / (float(E) * mesh.top_area)

    overlap = hertz_overlap_for_force(contact_force, radius=particle_radius, e_star=contact_e_star)
    hertz_force = hertz_normal_force(overlap, radius=particle_radius, e_star=contact_e_star)
    hertz_residual = abs(hertz_force - contact_force) / max(abs(contact_force), 1.0e-300)

    f1_particle_settlement = overlap
    f2_particle_settlement = surface_settlement + overlap
    f2_minus_f1_settlement = f2_particle_settlement - f1_particle_settlement
    particle_center_y = float(particle_radius) - f2_particle_settlement
    linear_vs_static = abs(linear_settlement - surface_settlement) / max(abs(surface_settlement), 1.0e-300)
    static_vs_analytic = abs(surface_settlement - analytic_settlement) / max(abs(analytic_settlement), 1.0e-300)

    return BidirectionalColumnEquilibrium(
        contact_force=contact_force,
        total_force=total_force,
        particle_mass=particle_mass,
        particle_count=particle_count,
        hertz_overlap=overlap,
        surface_settlement=surface_settlement,
        linear_settlement=float(linear_settlement),
        analytic_settlement=float(analytic_settlement),
        effective_stiffness=effective_stiffness,
        f1_particle_settlement=f1_particle_settlement,
        f2_particle_settlement=f2_particle_settlement,
        f2_minus_f1_settlement=f2_minus_f1_settlement,
        particle_center_y=particle_center_y,
        hertz_force_residual_rel=float(hertz_residual),
        linear_vs_static_rel=float(linear_vs_static),
        static_vs_analytic_rel=float(static_vs_analytic),
    )


def barycentric_self_check() -> dict[str, float]:
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [2.0, 1.5, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    bary = np.asarray([[0.2, 0.3, 0.5], [0.1, 0.65, 0.25]], dtype=np.float64)
    face_indices = np.asarray([0, 1], dtype=np.int64)
    points = np.vstack([bary[i] @ vertices[faces[face_indices[i]]] for i in range(2)])
    forces = np.asarray([[1.25, -2.0, 0.7], [-0.4, -3.2, 1.1]], dtype=np.float64)
    result = distribute_contact_forces(
        vertices,
        faces,
        points,
        forces,
        face_indices=face_indices,
    )
    origin = np.asarray([0.31, -0.27, 0.44], dtype=np.float64)
    residuals = force_moment_residuals(vertices, points, forces, result.nodal_forces, origin)
    expected = np.zeros_like(vertices)
    for face_id, weights, force in zip(face_indices, bary, forces):
        expected[faces[face_id]] += weights[:, None] * force[None, :]
    residuals["distribution_abs"] = float(np.linalg.norm(expected - result.nodal_forces))
    return residuals


def run_self_checks() -> tuple[bool, list[tuple[str, float, float, str]]]:
    rows: list[tuple[str, float, float, str]] = []
    ok = True

    bary = barycentric_self_check()
    for name, value, limit in [
        ("barycentric force balance abs", bary["force_abs"], 1.0e-12),
        ("barycentric moment balance abs", bary["moment_abs"], 1.0e-12),
        ("barycentric expected nodal abs", bary["distribution_abs"], 1.0e-12),
    ]:
        passed = value < limit
        ok = ok and passed
        rows.append((name, value, limit, "PASS" if passed else "FAIL"))

    compression = compression_settlement_reference()
    passed = compression["rel_error"] < 0.02
    ok = ok and passed
    rows.append(
        (
            "compression settlement rel",
            compression["rel_error"],
            0.02,
            "PASS" if passed else "FAIL",
        )
    )

    f2 = bidirectional_column_equilibrium()
    for name, value, limit in [
        ("F2 Hertz force residual rel", f2.hertz_force_residual_rel, 1.0e-12),
        ("F2 delta mg/k vs static rel", f2.linear_vs_static_rel, 0.02),
        ("F2 static delta vs EA/H rel", f2.static_vs_analytic_rel, 0.02),
    ]:
        passed = value < limit
        ok = ok and passed
        rows.append((name, value, limit, "PASS" if passed else "FAIL"))

    follow_rel = abs(f2.f2_minus_f1_settlement - f2.surface_settlement) / max(
        abs(f2.surface_settlement), 1.0e-300
    )
    passed = follow_rel < 1.0e-12
    ok = ok and passed
    rows.append(("F2 minus F1 settlement follows delta rel", follow_rel, 1.0e-12, "PASS" if passed else "FAIL"))

    return ok, rows


def format_check_rows(rows: list[tuple[str, float, float, str]]) -> str:
    lines = ["anchor | measured | limit | status", "--- | ---: | ---: | ---"]
    for name, value, limit, status in rows:
        lines.append(f"{name} | {value:.6e} | {limit:.6e} | {status}")
    return "\n".join(lines)


def main() -> int:
    ok, rows = run_self_checks()
    print(format_check_rows(rows))
    return 0 if ok else 1


__all__ = [
    "ColumnMesh",
    "BidirectionalColumnEquilibrium",
    "ParticleColumnScene",
    "SurfaceForceResult",
    "barycentric_coordinates",
    "barycentric_self_check",
    "bidirectional_column_equilibrium",
    "column_mesh",
    "column_with_particles",
    "compression_settlement_reference",
    "consistent_surface_load",
    "distribute_contact_forces",
    "force_moment_residuals",
    "format_check_rows",
    "hertz_normal_force",
    "hertz_overlap_for_force",
    "locate_point_faces",
    "resultant_moment",
    "run_self_checks",
    "surface_area",
    "surface_node_weights",
    "triangle_area",
]


if __name__ == "__main__":
    sys.exit(main())
