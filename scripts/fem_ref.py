"""Independent NumPy reference for F0 Tet4 explicit dynamics.

This module intentionally depends only on NumPy plus the Python standard
library.  It implements the textbook constant-strain Tet4, isotropic linear
elasticity, lumped mass, and central-difference explicit integration used as
the fp64 gold reference for F0 verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TetMesh:
    """Small mesh bundle shared by the reference, gate, and V&V tests."""

    nodes: np.ndarray
    elements: np.ndarray
    interior_nodes: np.ndarray
    boundary_nodes: np.ndarray
    left_nodes: np.ndarray | None = None
    right_nodes: np.ndarray | None = None
    length: float | None = None


def _as_nodes(nodes) -> np.ndarray:
    arr = np.asarray(nodes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("nodes must have shape (n, 3)")
    return np.ascontiguousarray(arr)


def _as_elements(elements) -> np.ndarray:
    arr = np.asarray(elements, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("elements must have shape (m, 4)")
    return np.ascontiguousarray(arr)


def _tet_signed_volume(points: np.ndarray) -> float:
    edge_matrix = np.column_stack(
        (points[1] - points[0], points[2] - points[0], points[3] - points[0])
    )
    return float(np.linalg.det(edge_matrix) / 6.0)


def _orient_positive(nodes: np.ndarray, elements: np.ndarray) -> np.ndarray:
    oriented = np.array(elements, dtype=np.int64, copy=True)
    for i, conn in enumerate(oriented):
        if _tet_signed_volume(nodes[conn]) < 0.0:
            oriented[i, [0, 1]] = oriented[i, [1, 0]]
        if _tet_signed_volume(nodes[oriented[i]]) <= 0.0:
            raise ValueError("encountered a degenerate or inverted Tet4")
    return oriented


def tet4_geometry(nodes, elements) -> tuple[np.ndarray, np.ndarray]:
    """Return constant shape-function gradients and positive Tet4 volumes.

    provenance: see register #33
    """

    pts = _as_nodes(nodes)
    conn = _as_elements(elements)
    grads = np.empty((conn.shape[0], 4, 3), dtype=np.float64)
    volumes = np.empty(conn.shape[0], dtype=np.float64)

    for e, elem in enumerate(conn):
        xe = pts[elem]
        volume = _tet_signed_volume(xe)
        if volume <= 0.0:
            raise ValueError(f"element {e} has non-positive volume {volume}")

        interpolation = np.ones((4, 4), dtype=np.float64)
        interpolation[:, 1:] = xe
        coeff = np.linalg.solve(interpolation, np.eye(4, dtype=np.float64))
        grads[e] = coeff[1:, :].T
        volumes[e] = volume

    return grads, volumes


def lame_parameters(E: float, nu: float) -> tuple[float, float]:
    """Return Lamé parameters ``mu`` and ``lambda`` for isotropic elasticity.

    provenance: see register #34
    """

    E = float(E)
    nu = float(nu)
    if E <= 0.0:
        raise ValueError("E must be positive")
    if not -1.0 < nu < 0.5:
        raise ValueError("nu must satisfy -1 < nu < 0.5")
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def elastic_stress(strain: np.ndarray, E: float, nu: float) -> np.ndarray:
    """Tensor Hooke law ``sigma=lambda*tr(eps)*I + 2*mu*eps``."""

    eps = np.asarray(strain, dtype=np.float64)
    mu, lam = lame_parameters(E, nu)
    eye = np.eye(3, dtype=np.float64)
    if eps.ndim == 2:
        return lam * float(np.trace(eps)) * eye + 2.0 * mu * eps
    trace = np.trace(eps, axis1=-2, axis2=-1)
    return lam * trace[..., None, None] * eye + 2.0 * mu * eps


def lumped_node_mass(
    n_nodes: int,
    elements: np.ndarray,
    volumes: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Assemble diagonal lumped nodal masses from element volumes.

    provenance: see register #35
    """

    rho = float(rho)
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    masses = np.zeros(int(n_nodes), dtype=np.float64)
    for elem, volume in zip(elements, volumes):
        masses[elem] += rho * float(volume) / 4.0
    if np.any(masses <= 0.0):
        raise ValueError("every node must receive positive mass")
    return masses


def _minimum_altitudes(nodes: np.ndarray, elements: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    heights = np.empty((elements.shape[0], 4), dtype=np.float64)
    for e, elem in enumerate(elements):
        xe = nodes[elem]
        for local in range(4):
            face = np.delete(xe, local, axis=0)
            area = 0.5 * np.linalg.norm(np.cross(face[1] - face[0], face[2] - face[0]))
            heights[e, local] = 3.0 * volumes[e] / area
    return np.min(heights, axis=1)


class NumpyTet4Solver:
    """fp64 constant-strain Tet4 explicit dynamics reference."""

    def __init__(
        self,
        nodes,
        elements,
        *,
        E: float,
        nu: float,
        rho: float,
        fixed_nodes: Iterable[int] | None = None,
        global_damping: float = 0.0,
    ):
        self.reference = _as_nodes(nodes)
        self.connectivity = _orient_positive(self.reference, _as_elements(elements))
        self.E = float(E)
        self.nu = float(nu)
        self.rho = float(rho)
        self.global_damping = float(global_damping)
        self.gradient, self.volume = tet4_geometry(self.reference, self.connectivity)
        self.mass = lumped_node_mass(
            self.reference.shape[0], self.connectivity, self.volume, self.rho
        )
        self.inverse_mass = 1.0 / self.mass
        self.fixed = np.zeros(self.reference.shape[0], dtype=bool)
        if fixed_nodes is not None:
            self.fixed[np.asarray(list(fixed_nodes), dtype=np.int64)] = True
            self.inverse_mass[self.fixed] = 0.0
        self.current = self.reference.copy()
        self.velocity = np.zeros_like(self.reference)

    @property
    def displacement(self) -> np.ndarray:
        return self.current - self.reference

    def set_displacement(self, displacement) -> None:
        disp = np.asarray(displacement, dtype=np.float64)
        if disp.shape != self.reference.shape:
            raise ValueError("displacement shape mismatch")
        self.current = self.reference + disp
        self.current[self.fixed] = self.reference[self.fixed]

    def set_velocity(self, velocity) -> None:
        vel = np.asarray(velocity, dtype=np.float64)
        if vel.shape == (3,):
            vel = np.broadcast_to(vel, self.reference.shape).copy()
        if vel.shape != self.reference.shape:
            raise ValueError("velocity shape mismatch")
        self.velocity = np.array(vel, dtype=np.float64, copy=True)
        self.velocity[self.fixed] = 0.0

    def element_strain(self, positions: np.ndarray | None = None) -> np.ndarray:
        pos = self.current if positions is None else _as_nodes(positions)
        u_elem = pos[self.connectivity] - self.reference[self.connectivity]
        grad_u = np.einsum("eai,eaj->eij", u_elem, self.gradient)
        return 0.5 * (grad_u + np.swapaxes(grad_u, 1, 2))

    def element_stress(self, positions: np.ndarray | None = None) -> np.ndarray:
        return elastic_stress(self.element_strain(positions), self.E, self.nu)

    def element_internal_forces(self, positions: np.ndarray | None = None) -> np.ndarray:
        stress = self.element_stress(positions)
        nodal = np.einsum("eij,eaj->eai", stress, self.gradient)
        return self.volume[:, None, None] * nodal

    def internal_forces(self, positions: np.ndarray | None = None) -> np.ndarray:
        assembled = np.zeros_like(self.reference)
        elem_forces = self.element_internal_forces(positions)
        np.add.at(assembled, self.connectivity, elem_forces)
        return assembled

    def strain_energy(self) -> float:
        strain = self.element_strain()
        stress = elastic_stress(strain, self.E, self.nu)
        density = 0.5 * np.einsum("eij,eij->e", strain, stress)
        return float(np.sum(self.volume * density))

    def kinetic_energy(self) -> float:
        speed2 = np.einsum("ni,ni->n", self.velocity, self.velocity)
        return float(0.5 * np.sum(self.mass * speed2))

    def kinetic_energy_centered(self, dt: float, f_ext=None) -> float:
        v_mid = self.velocity + 0.5 * float(dt) * self.acceleration(f_ext)
        speed2 = np.einsum("ni,ni->n", v_mid, v_mid)
        return float(0.5 * np.sum(self.mass * speed2))

    def total_energy(self, dt: float | None = None) -> float:
        kinetic = self.kinetic_energy() if dt is None else self.kinetic_energy_centered(dt)
        return kinetic + self.strain_energy()

    def node_disp(self, i: int) -> np.ndarray:
        return np.array(self.current[int(i)] - self.reference[int(i)], dtype=np.float64)

    def acceleration(self, f_ext=None) -> np.ndarray:
        if f_ext is None:
            external = np.zeros_like(self.reference)
        else:
            external = np.asarray(f_ext, dtype=np.float64)
            if external.shape != self.reference.shape:
                raise ValueError("f_ext shape mismatch")
        force = external - self.internal_forces() - self.global_damping * self.velocity
        acc = self.inverse_mass[:, None] * force
        acc[self.fixed] = 0.0
        return acc

    def initialize_half_step(self, dt: float, physical_velocity=None, f_ext=None) -> None:
        if physical_velocity is None:
            v_phys = np.zeros_like(self.reference)
        else:
            v_phys = np.asarray(physical_velocity, dtype=np.float64)
            if v_phys.shape == (3,):
                v_phys = np.broadcast_to(v_phys, self.reference.shape).copy()
            if v_phys.shape != self.reference.shape:
                raise ValueError("physical_velocity shape mismatch")
        self.velocity = v_phys - 0.5 * float(dt) * self.acceleration(f_ext)
        self.velocity[self.fixed] = 0.0

    def stable_dt(self, safety: float = 0.5) -> float:
        """Conservative CFL estimate based on minimum Tet4 altitude.

        provenance: see register #36
        """

        mu, lam = lame_parameters(self.E, self.nu)
        wave_speed = math.sqrt((lam + 2.0 * mu) / self.rho)
        altitude = float(np.min(_minimum_altitudes(self.reference, self.connectivity, self.volume)))
        return float(safety) * altitude / wave_speed

    def step(self, dt: float, f_ext=None, velocity_bc=None) -> None:
        """Advance one central-difference step.

        ``velocity_bc`` is a reference-harness extension for prescribed velocity
        nodes and is not required by the F0 public runtime API.
        """

        dt = float(dt)
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        constrained_nodes: np.ndarray | None = None
        constrained_velocity: np.ndarray | None = None
        if velocity_bc is not None:
            constrained_nodes, constrained_velocity = _normalize_velocity_bc(
                velocity_bc, self.reference.shape[0]
            )
            self.velocity[constrained_nodes] = constrained_velocity

        self.current[self.fixed] = self.reference[self.fixed]
        self.velocity[self.fixed] = 0.0

        acc = self.acceleration(f_ext)
        if constrained_nodes is not None:
            acc[constrained_nodes] = 0.0

        self.velocity += dt * acc
        self.current += dt * self.velocity

        if constrained_nodes is not None and constrained_velocity is not None:
            self.velocity[constrained_nodes] = constrained_velocity
        self.current[self.fixed] = self.reference[self.fixed]
        self.velocity[self.fixed] = 0.0


def _normalize_velocity_bc(velocity_bc, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, velocity = velocity_bc
    node_ids = np.asarray(nodes, dtype=np.int64)
    if np.any(node_ids < 0) or np.any(node_ids >= n_nodes):
        raise ValueError("velocity_bc node index out of range")
    vel = np.asarray(velocity, dtype=np.float64)
    if vel.shape == (3,):
        vel = np.broadcast_to(vel, (node_ids.size, 3)).copy()
    if vel.shape != (node_ids.size, 3):
        raise ValueError("velocity_bc velocity must be vec3 or (n, 3)")
    return node_ids, vel


def distorted_cube() -> TetMesh:
    """Return a small distorted cube mesh with one strictly internal node.

    The internal node is inserted into one Tet4 of a six-tet cube split.  That
    gives a closed four-tet star for the patch self-equilibrium check.
    """

    nodes = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.00, 0.03, 0.01],
            [0.98, 1.00, -0.02],
            [-0.02, 0.96, 0.04],
            [0.04, -0.02, 1.00],
            [1.03, 0.02, 0.96],
            [0.97, 1.02, 1.04],
            [0.02, 0.98, 0.97],
        ],
        dtype=np.float64,
    )
    base = np.array(
        [
            [0, 1, 2, 6],
            [0, 2, 3, 6],
            [0, 3, 7, 6],
            [0, 7, 4, 6],
            [0, 4, 5, 6],
            [0, 5, 1, 6],
        ],
        dtype=np.int64,
    )
    bary = np.array([0.27, 0.19, 0.31, 0.23], dtype=np.float64)
    internal = bary @ nodes[base[0]]
    nodes = np.vstack([nodes, internal])
    elements = np.array(
        [
            [8, 1, 2, 6],
            [0, 8, 2, 6],
            [0, 1, 8, 6],
            [0, 1, 2, 8],
            [0, 2, 3, 6],
            [0, 3, 7, 6],
            [0, 7, 4, 6],
            [0, 4, 5, 6],
            [0, 5, 1, 6],
        ],
        dtype=np.int64,
    )
    elements = _orient_positive(nodes, elements)
    return TetMesh(
        nodes=nodes,
        elements=elements,
        interior_nodes=np.array([8], dtype=np.int64),
        boundary_nodes=np.arange(8, dtype=np.int64),
    )


def slender_bar(
    L: float = 1.0,
    n_axial: int = 40,
    width: float | None = None,
) -> TetMesh:
    """Create a one-cell-thick Tet4 bar with six irregular tets per layer."""

    L = float(L)
    n_axial = int(n_axial)
    if L <= 0.0:
        raise ValueError("L must be positive")
    if n_axial < 1:
        raise ValueError("n_axial must be positive")
    if width is None:
        width = L / 20.0
    width = float(width)
    if width <= 0.0:
        raise ValueError("width must be positive")

    section = np.array(
        [
            [-0.5 * width, -0.5 * width],
            [0.5 * width, -0.45 * width],
            [0.45 * width, 0.55 * width],
            [-0.55 * width, 0.48 * width],
        ],
        dtype=np.float64,
    )
    nodes = []
    for i in range(n_axial + 1):
        x = L * i / n_axial
        for y, z in section:
            nodes.append([x, y, z])
    nodes_arr = np.asarray(nodes, dtype=np.float64)

    def node_id(layer: int, corner: int) -> int:
        return 4 * layer + corner

    elements: list[list[int]] = []
    for i in range(n_axial):
        v000 = node_id(i, 0)
        v010 = node_id(i, 1)
        v011 = node_id(i, 2)
        v001 = node_id(i, 3)
        v100 = node_id(i + 1, 0)
        v110 = node_id(i + 1, 1)
        v111 = node_id(i + 1, 2)
        v101 = node_id(i + 1, 3)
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

    elems = _orient_positive(nodes_arr, np.asarray(elements, dtype=np.int64))
    left = np.arange(0, 4, dtype=np.int64)
    right = np.arange(4 * n_axial, 4 * (n_axial + 1), dtype=np.int64)
    all_nodes = np.arange(nodes_arr.shape[0], dtype=np.int64)
    boundary = all_nodes
    return TetMesh(
        nodes=nodes_arr,
        elements=elems,
        interior_nodes=np.array([], dtype=np.int64),
        boundary_nodes=boundary,
        left_nodes=left,
        right_nodes=right,
        length=L,
    )


def patch_test_metrics(E: float = 17.0, nu: float = 0.21, rho: float = 2.5) -> dict[str, float]:
    mesh = distorted_cube()
    solver = NumpyTet4Solver(mesh.nodes, mesh.elements, E=E, nu=nu, rho=rho)
    gradient = np.array(
        [
            [0.013, -0.007, 0.004],
            [0.005, -0.011, 0.006],
            [-0.003, 0.008, 0.009],
        ],
        dtype=np.float64,
    )
    displacement = mesh.nodes @ gradient.T
    solver.set_displacement(displacement)
    exact_strain = 0.5 * (gradient + gradient.T)
    exact_stress = elastic_stress(exact_strain, E, nu)
    stress = solver.element_stress()
    stress_scale = max(float(np.linalg.norm(exact_stress)), 1.0)
    p1 = float(np.max(np.linalg.norm(stress - exact_stress, axis=(1, 2))) / stress_scale)

    elem_force = solver.element_internal_forces()
    f_char = max(float(np.max(np.linalg.norm(elem_force, axis=2))), 1.0)
    assembled = solver.internal_forces()
    p2 = float(np.linalg.norm(assembled[mesh.interior_nodes]) / f_char)
    grad_sum = float(np.max(np.linalg.norm(np.sum(solver.gradient, axis=1), axis=1)))
    return {"p1_stress_rel": p1, "p2_internal_rel": p2, "grad_sum_abs": grad_sum}


def wavefront_arrival(
    *,
    L: float = 1.0,
    n_axial: int = 80,
    E: float = 1.0,
    rho: float = 1.0,
    nu: float = 0.0,
    width: float | None = None,
    drive_velocity: float = 1.0e-4,
    cfl: float = 0.25,
    threshold_fraction: float = 0.50,
    max_time_factor: float = 1.35,
) -> dict[str, float]:
    """Measure longitudinal wave arrival at the far end of a slender bar."""

    mesh = slender_bar(L=L, n_axial=n_axial, width=width)
    solver = NumpyTet4Solver(mesh.nodes, mesh.elements, E=E, nu=nu, rho=rho)
    dt = solver.stable_dt(cfl)
    c_exact = math.sqrt(float(E) / float(rho))
    t_end = max_time_factor * float(L) / c_exact
    n_steps = int(math.ceil(t_end / dt))
    threshold = abs(float(drive_velocity)) * float(threshold_fraction)
    times = np.empty(n_steps + 1, dtype=np.float64)
    signal = np.empty(n_steps + 1, dtype=np.float64)
    times[0] = 0.0
    signal[0] = float(np.mean(solver.velocity[mesh.right_nodes, 0]))
    bc = (mesh.left_nodes, np.array([drive_velocity, 0.0, 0.0], dtype=np.float64))
    arrival: float | None = None

    for step in range(1, n_steps + 1):
        solver.step(dt, velocity_bc=bc)
        times[step] = step * dt
        signal[step] = float(np.mean(solver.velocity[mesh.right_nodes, 0]))
        if arrival is None and abs(signal[step]) >= threshold:
            y0 = abs(signal[step - 1])
            y1 = abs(signal[step])
            if y1 > y0:
                alpha = (threshold - y0) / (y1 - y0)
                arrival = float(times[step - 1] + np.clip(alpha, 0.0, 1.0) * dt)
            else:
                arrival = float(times[step])
            break

    if arrival is None:
        raise RuntimeError("wavefront did not reach detection threshold")
    measured = float(L) / arrival
    return {
        "n_axial": float(n_axial),
        "dt": dt,
        "arrival": arrival,
        "c_measured": measured,
        "c_exact": c_exact,
        "rel_error": abs(measured - c_exact) / c_exact,
    }


def wave_speed_convergence(levels=(40, 80, 120), **kwargs) -> list[dict[str, float]]:
    return [wavefront_arrival(n_axial=int(n), **kwargs) for n in levels]


def axial_fundamental(
    *,
    L: float = 1.0,
    n_axial: int = 80,
    E: float = 1.0,
    rho: float = 1.0,
    nu: float = 0.0,
    periods: float = 10.0,
    cfl: float = 0.20,
) -> dict[str, float]:
    """Estimate the fixed-free axial fundamental from far-end displacement."""

    mesh = slender_bar(L=L, n_axial=n_axial)
    solver = NumpyTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        fixed_nodes=mesh.left_nodes,
    )
    c_exact = math.sqrt(float(E) / float(rho))
    f_exact = c_exact / (4.0 * float(L))
    dt = solver.stable_dt(cfl)
    t_end = float(periods) / f_exact
    n_steps = int(math.ceil(t_end / dt))
    amp = 1.0e-5
    disp = np.zeros_like(mesh.nodes)
    x = mesh.nodes[:, 0]
    disp[:, 0] = amp * np.sin(0.5 * math.pi * x / float(L))
    solver.set_displacement(disp)
    solver.initialize_half_step(dt)

    signal = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        solver.step(dt)
        signal[i] = float(np.mean([solver.node_disp(j)[0] for j in mesh.right_nodes]))
    signal -= float(np.mean(signal))
    window = np.hanning(signal.size)
    spectrum = np.abs(np.fft.rfft(signal * window))
    freqs = np.fft.rfftfreq(signal.size, d=dt)
    if spectrum.size <= 2:
        raise RuntimeError("not enough samples for FFT")
    peak = int(np.argmax(spectrum[1:]) + 1)
    f_measured = float(freqs[peak])
    if 1 <= peak < spectrum.size - 1:
        y0, y1, y2 = np.log(np.maximum(spectrum[peak - 1 : peak + 2], 1.0e-300))
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1.0e-30:
            f_measured = float(freqs[peak] + 0.5 * (y0 - y2) / denom * (freqs[1] - freqs[0]))
    return {
        "f_measured": f_measured,
        "f_exact": f_exact,
        "rel_error": abs(f_measured - f_exact) / f_exact,
        "dt": dt,
    }


def energy_drift(
    *,
    L: float = 1.0,
    n_axial: int = 60,
    E: float = 1.0,
    rho: float = 1.0,
    nu: float = 0.0,
    periods: float = 5.0,
    cfl: float = 0.08,
) -> dict[str, float]:
    """Return total-energy drift for undamped free vibration."""

    mesh = slender_bar(L=L, n_axial=n_axial)
    solver = NumpyTet4Solver(
        mesh.nodes,
        mesh.elements,
        E=E,
        nu=nu,
        rho=rho,
        fixed_nodes=mesh.left_nodes,
    )
    c_exact = math.sqrt(float(E) / float(rho))
    period = 4.0 * float(L) / c_exact
    dt = solver.stable_dt(cfl)
    n_steps = int(math.ceil(float(periods) * period / dt))
    amp = 1.0e-5
    disp = np.zeros_like(mesh.nodes)
    disp[:, 0] = amp * np.sin(0.5 * math.pi * mesh.nodes[:, 0] / float(L))
    solver.set_displacement(disp)
    solver.initialize_half_step(dt)

    e0 = solver.total_energy(dt)
    energies = np.empty(n_steps + 1, dtype=np.float64)
    energies[0] = e0
    for i in range(1, n_steps + 1):
        solver.step(dt)
        energies[i] = solver.total_energy(dt)
    drift = abs(float(energies[-1]) - e0) / max(abs(e0), 1.0e-300)
    span = (float(np.max(energies)) - float(np.min(energies))) / max(abs(e0), 1.0e-300)
    return {"drift": drift, "span": span, "dt": dt, "steps": float(n_steps)}


def rigid_translation_check(
    *,
    E: float = 3.0,
    nu: float = 0.19,
    rho: float = 2.0,
    cfl: float = 0.25,
    steps: int = 25,
) -> dict[str, float]:
    mesh = distorted_cube()
    solver = NumpyTet4Solver(mesh.nodes, mesh.elements, E=E, nu=nu, rho=rho)
    uniform_v = np.array([0.17, -0.04, 0.09], dtype=np.float64)
    solver.set_velocity(uniform_v)
    force0 = solver.internal_forces()
    p0 = np.sum(solver.mass[:, None] * solver.velocity, axis=0)
    e0 = solver.kinetic_energy()
    dt = solver.stable_dt(cfl)
    for _ in range(int(steps)):
        solver.step(dt)
    p1 = np.sum(solver.mass[:, None] * solver.velocity, axis=0)
    e1 = solver.kinetic_energy()
    f_norm = float(np.linalg.norm(force0))
    p_rel = float(np.linalg.norm(p1 - p0) / max(np.linalg.norm(p0), 1.0))
    e_rel = float(abs(e1 - e0) / max(abs(e0), 1.0))
    strain = solver.strain_energy()
    return {
        "force_norm": f_norm,
        "momentum_rel": p_rel,
        "energy_rel": e_rel,
        "strain_energy": strain,
    }


def run_self_checks() -> tuple[bool, list[tuple[str, float, float, str]]]:
    rows: list[tuple[str, float, float, str]] = []
    ok = True

    patch = patch_test_metrics()
    checks = [
        ("patch P1 stress rel", patch["p1_stress_rel"], 1.0e-12),
        ("patch P2 interior rel", patch["p2_internal_rel"], 1.0e-12),
        ("patch grad sum abs", patch["grad_sum_abs"], 1.0e-12),
    ]
    for name, value, tol in checks:
        passed = value < tol
        ok = ok and passed
        rows.append((name, value, tol, "PASS" if passed else "FAIL"))

    wave = wavefront_arrival(n_axial=80)
    passed = wave["rel_error"] < 0.02
    ok = ok and passed
    rows.append(("wave c rel error n=80", wave["rel_error"], 0.02, "PASS" if passed else "FAIL"))

    conv = wave_speed_convergence(levels=(40, 80, 120))
    trend = conv[-1]["rel_error"] <= conv[0]["rel_error"]
    ok = ok and trend
    rows.append(
        (
            "wave convergence e120<=e40",
            conv[-1]["rel_error"],
            conv[0]["rel_error"],
            "PASS" if trend else "FAIL",
        )
    )

    drift = energy_drift()
    passed = drift["drift"] < 0.01
    ok = ok and passed
    rows.append(("energy end drift", drift["drift"], 0.01, "PASS" if passed else "FAIL"))

    rigid = rigid_translation_check()
    for name, value, tol in [
        ("rigid internal force", rigid["force_norm"], 1.0e-12),
        ("rigid momentum rel", rigid["momentum_rel"], 1.0e-12),
        ("rigid energy rel", rigid["energy_rel"], 1.0e-12),
        ("rigid strain energy", rigid["strain_energy"], 1.0e-12),
    ]:
        passed = value < tol
        ok = ok and passed
        rows.append((name, value, tol, "PASS" if passed else "FAIL"))

    return ok, rows


def _format_self_check(rows: list[tuple[str, float, float, str]]) -> str:
    lines = ["anchor | measured | limit | status", "--- | ---: | ---: | ---"]
    for name, value, limit, status in rows:
        lines.append(f"{name} | {value:.6e} | {limit:.6e} | {status}")
    return "\n".join(lines)


def main() -> int:
    ok, rows = run_self_checks()
    print(_format_self_check(rows))
    return 0 if ok else 1


__all__ = [
    "TetMesh",
    "NumpyTet4Solver",
    "axial_fundamental",
    "distorted_cube",
    "elastic_stress",
    "energy_drift",
    "lame_parameters",
    "lumped_node_mass",
    "patch_test_metrics",
    "rigid_translation_check",
    "slender_bar",
    "tet4_geometry",
    "wave_speed_convergence",
    "wavefront_arrival",
]


if __name__ == "__main__":
    sys.exit(main())
