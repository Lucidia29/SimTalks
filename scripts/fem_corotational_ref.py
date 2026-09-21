"""Independent fp64 NumPy oracle for corotational Tet4 response."""

from __future__ import annotations

import math

import numpy as np

from scripts.fem_ref import lame_parameters, tet4_geometry


def rotation_matrix(axis, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:
        raise ValueError("axis must be nonzero")
    x, y, z = axis / norm
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    one_c = 1.0 - c
    return np.array([
        [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
        [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
        [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
    ], dtype=np.float64)


def proper_polar_decomposition(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F = np.asarray(F, dtype=np.float64)
    if F.shape != (3, 3) or not np.all(np.isfinite(F)):
        raise ValueError("F must be a finite 3x3 matrix")
    if float(np.linalg.det(F)) <= 0.0:
        raise ValueError("corotational oracle requires det(F) > 0")
    left, singular, right_t = np.linalg.svd(F)
    correction = np.eye(3, dtype=np.float64)
    correction[-1, -1] = np.linalg.det(left @ right_t)
    rotation = left @ correction @ right_t
    stretch = right_t.T @ correction @ np.diag(singular) @ right_t
    return rotation, 0.5 * (stretch + stretch.T)


def _element_field(value, count: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(count, float(arr), dtype=np.float64)
    if arr.shape != (count,):
        raise ValueError(f"{name} must be scalar or (n_elem,)")
    return arr.copy()


def corotational_tet4_response(
    reference,
    elements,
    current,
    *,
    E,
    nu,
) -> dict[str, np.ndarray | float]:
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    elements = np.asarray(elements, dtype=np.int64)
    if reference.shape != current.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("reference/current must both be (n_node, 3)")
    if not np.all(np.isfinite(current)):
        raise ValueError("current positions must be finite")
    gradients, volumes = tet4_geometry(reference, elements)
    E_elem = _element_field(E, elements.shape[0], "E")
    nu_elem = _element_field(nu, elements.shape[0], "nu")

    nodal_force = np.zeros_like(reference)
    local_strain = np.zeros((elements.shape[0], 3, 3), dtype=np.float64)
    local_stress = np.zeros_like(local_strain)
    cauchy_stress = np.zeros_like(local_strain)
    rotations = np.zeros_like(local_strain)
    stretches = np.zeros_like(local_strain)
    jacobians = np.zeros(elements.shape[0], dtype=np.float64)
    element_energy = np.zeros(elements.shape[0], dtype=np.float64)

    eye = np.eye(3, dtype=np.float64)
    for e, conn in enumerate(elements):
        F = current[conn].T @ gradients[e]
        jacobian = float(np.linalg.det(F))
        if jacobian <= 0.0:
            raise ValueError(f"element {e} has non-positive det(F)={jacobian}")
        rotation, stretch = proper_polar_decomposition(F)
        strain = stretch - eye
        mu, lam = lame_parameters(E_elem[e], nu_elem[e])
        stress = lam * float(np.trace(strain)) * eye + 2.0 * mu * strain
        first_piola = rotation @ stress
        for a, node in enumerate(conn):
            nodal_force[node] += volumes[e] * (first_piola @ gradients[e, a])
        cauchy = first_piola @ F.T / jacobian
        cauchy = 0.5 * (cauchy + cauchy.T)
        energy = 0.5 * float(np.sum(stress * strain)) * volumes[e]

        local_strain[e] = strain
        local_stress[e] = stress
        cauchy_stress[e] = cauchy
        rotations[e] = rotation
        stretches[e] = stretch
        jacobians[e] = jacobian
        element_energy[e] = energy

    return {
        "nodal_force": nodal_force,
        "local_strain": local_strain,
        "local_stress": local_stress,
        "cauchy_stress": cauchy_stress,
        "rotation": rotations,
        "stretch": stretches,
        "jacobian": jacobians,
        "element_energy": element_energy,
        "strain_energy": float(np.sum(element_energy)),
        "volume": volumes,
    }


__all__ = [
    "corotational_tet4_response",
    "proper_polar_decomposition",
    "rotation_matrix",
]
