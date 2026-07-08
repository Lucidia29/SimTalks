"""Small-scale Tet4 structural modal and vibration analysis.

This module is intentionally CPU/numpy only.  It complements
``fem_explicit.FemSolid``: explicit dynamics remains the production transient
path, while this solver assembles dense linear-elastic FEM matrices for modal
analysis, modal superposition, and harmonic response checks.

Scope:
  - linear Tet4, small-strain isotropic elasticity;
  - homogeneous material;
  - dense matrices and ``numpy.linalg.eigh`` only;
  - fixed-node / fixed-DOF constraints by elimination;
  - lumped or consistent mass.

It is an MVP for agent-native V&V and design exploration, not a production
large-scale eigensolver.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from simtalks.core.solver import Capabilities, ObservableSpec

MassModel = Literal["lumped", "consistent"]


@dataclass(frozen=True)
class ModalResult:
    """Mass-normalized modal analysis result.

    ``modes`` has shape ``(n_modes, n_nodes, 3)`` and includes constrained DOFs
    as zeros.  Modes are normalized so ``phi_i.T @ M @ phi_j = delta_ij``.
    """

    eigenvalues: np.ndarray
    angular_frequencies: np.ndarray
    frequencies_hz: np.ndarray
    periods: np.ndarray
    modes: np.ndarray
    free_dofs: np.ndarray
    mass_model: str

    @property
    def n_modes(self) -> int:
        return int(self.eigenvalues.size)

    @property
    def mode_matrix(self) -> np.ndarray:
        return self.modes.reshape(self.n_modes, -1)


def _as_nodes(nodes) -> np.ndarray:
    arr = np.asarray(nodes, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("nodes must have shape (n_node, 3)")
    if arr.shape[0] == 0:
        raise ValueError("nodes must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("nodes must be finite")
    return np.ascontiguousarray(arr)


def _as_elements(elements, n_node: int) -> np.ndarray:
    conn = np.asarray(elements, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != 4:
        raise ValueError("elements must have shape (n_elem, 4)")
    if conn.shape[0] == 0:
        raise ValueError("elements must not be empty")
    if conn.min() < 0 or conn.max() >= n_node:
        raise ValueError("element node index out of range")
    return np.ascontiguousarray(conn)


def _validate_material(E: float, nu: float, rho: float) -> tuple[float, float, float]:
    E = float(E)
    nu = float(nu)
    rho = float(rho)
    if not (E > 0.0):
        raise ValueError(f"E must be positive (got {E})")
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"nu must satisfy -1 < nu < 0.5 (got {nu})")
    if not (rho > 0.0):
        raise ValueError(f"rho must be positive (got {rho})")
    return E, nu, rho


def _lame(E: float, nu: float) -> tuple[float, float]:
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return lam, mu


def _tet4_grad_volume(xe: np.ndarray) -> tuple[np.ndarray, float]:
    """Return physical gradients of Tet4 shape functions and positive volume."""

    jac = np.column_stack((xe[1] - xe[0], xe[2] - xe[0], xe[3] - xe[0]))
    det = float(np.linalg.det(jac))
    scale = float(np.max(np.abs(jac))) or 1.0
    if not np.isfinite(det) or abs(det) <= 1.0e-12 * scale**3:
        raise ValueError("degenerate Tet4 (duplicate / coplanar nodes)")
    inv = np.linalg.inv(jac)
    grad = np.empty((4, 3), dtype=np.float64)
    grad[1] = inv[0]
    grad[2] = inv[1]
    grad[3] = inv[2]
    grad[0] = -(grad[1] + grad[2] + grad[3])
    return grad, abs(det) / 6.0


def _tet4_stiffness(grad: np.ndarray, volume: float, lam: float, mu: float) -> np.ndarray:
    """Element stiffness for tensor Hooke law and f_a = V sigma grad_N_a."""

    ke = np.zeros((12, 12), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(4):
        ga = grad[a]
        for b in range(4):
            gb = grad[b]
            block = volume * (
                lam * np.outer(ga, gb)
                + mu * np.outer(gb, ga)
                + mu * float(np.dot(ga, gb)) * eye
            )
            ke[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = block
    return ke


def _tet4_consistent_mass(volume: float, rho: float) -> np.ndarray:
    me = np.zeros((12, 12), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    factor = rho * volume / 20.0
    for a in range(4):
        for b in range(4):
            coeff = 2.0 * factor if a == b else factor
            me[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = coeff * eye
    return me


def _dof_ids(conn: np.ndarray) -> np.ndarray:
    ids = np.empty(12, dtype=np.int64)
    for local, node in enumerate(conn):
        ids[3 * local : 3 * local + 3] = (3 * node, 3 * node + 1, 3 * node + 2)
    return ids


def _flatten_field(field, n_node: int, label: str) -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    if arr.shape == (n_node, 3):
        return np.ascontiguousarray(arr.reshape(3 * n_node))
    if arr.shape == (3 * n_node,):
        return np.ascontiguousarray(arr)
    raise ValueError(f"{label} must have shape (n_node, 3) or (3*n_node,)")


def _modal_vector(value, n_modes: int, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == ():
        arr = np.full(n_modes, float(arr), dtype=np.float64)
    if arr.shape != (n_modes,):
        raise ValueError(f"{label} must be scalar or shape (n_modes,)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be finite")
    return arr


def _assert_fixed_dofs_zero(vector: np.ndarray, fixed_dofs: np.ndarray, label: str) -> None:
    if not np.any(fixed_dofs):
        return
    vals = vector[fixed_dofs]
    scale = max(float(np.max(np.abs(vector))) if vector.size else 0.0, 1.0)
    if np.max(np.abs(vals)) > 1.0e-12 * scale:
        raise ValueError(f"{label} must be zero at constrained DOFs")


class ModalTet4Solver:
    """Dense Tet4 modal/vibration solver for linear structural analysis.

    Parameters
    ----------
    nodes, elements:
        Reference mesh coordinates and Tet4 connectivity.
    E, nu, rho:
        Homogeneous isotropic material.
    fixed_nodes:
        Node indices whose three translational DOFs are eliminated.
    fixed_dofs:
        Optional global DOF indices to eliminate.  DOF order is
        ``[node0.x, node0.y, node0.z, node1.x, ...]``.
    mass_model:
        ``"lumped"`` for diagonal mass or ``"consistent"`` for the standard
        Tet4 consistent mass matrix.
    """

    def __init__(
        self,
        nodes,
        elements,
        *,
        E: float,
        nu: float,
        rho: float,
        fixed_nodes=None,
        fixed_dofs=None,
        mass_model: MassModel = "lumped",
        rigid_mode_tol: float = 1.0e-8,
    ):
        self.nodes = _as_nodes(nodes)
        self.elements = _as_elements(elements, self.nodes.shape[0])
        self.E, self.nu, self.rho = _validate_material(E, nu, rho)
        if mass_model not in ("lumped", "consistent"):
            raise ValueError("mass_model must be 'lumped' or 'consistent'")
        self.mass_model = mass_model
        self.rigid_mode_tol = float(rigid_mode_tol)
        if not (self.rigid_mode_tol >= 0.0):
            raise ValueError("rigid_mode_tol must be non-negative")

        self.n_node = int(self.nodes.shape[0])
        self.n_elem = int(self.elements.shape[0])
        self.n_dof = 3 * self.n_node
        self.lam, self.mu = _lame(self.E, self.nu)

        self.fixed_dofs = self._normalize_fixed_dofs(fixed_nodes, fixed_dofs)
        self.free_dofs = np.flatnonzero(~self.fixed_dofs)
        if self.free_dofs.size == 0:
            raise ValueError("all DOFs are constrained")

        self._K, self._M, self._M_diag, self.nodal_mass = self._assemble()

    @classmethod
    def from_spec(cls, spec, *, device=None) -> "ModalTet4Solver":
        """Build from a small dict spec. ``device`` is accepted for ABI shape."""

        if device not in (None, "cpu"):
            raise ValueError("ModalTet4Solver is CPU/numpy only")
        material = dict(spec.get("material", {}))
        E = spec.get("E", material.get("E"))
        nu = spec.get("nu", material.get("nu"))
        rho = spec.get("rho", material.get("rho"))
        if E is None or nu is None or rho is None:
            raise ValueError("spec must provide E, nu, rho or material.{E,nu,rho}")
        return cls(
            spec["nodes"],
            spec["elements"],
            E=E,
            nu=nu,
            rho=rho,
            fixed_nodes=spec.get("fixed_nodes"),
            fixed_dofs=spec.get("fixed_dofs"),
            mass_model=spec.get("mass_model", "lumped"),
        )

    @classmethod
    def spec_schema(cls) -> dict:
        return {
            "type": "object",
            "required": ["nodes", "elements", "E", "nu", "rho"],
            "properties": {
                "nodes": {"type": "array", "items": {"type": "array", "minItems": 3, "maxItems": 3}},
                "elements": {"type": "array", "items": {"type": "array", "minItems": 4, "maxItems": 4}},
                "E": {"type": "number", "exclusiveMinimum": 0},
                "nu": {"type": "number", "exclusiveMinimum": -1, "exclusiveMaximum": 0.5},
                "rho": {"type": "number", "exclusiveMinimum": 0},
                "fixed_nodes": {"type": "array", "items": {"type": "integer"}},
                "fixed_dofs": {"type": "array", "items": {"type": "integer"}},
                "mass_model": {"enum": ["lumped", "consistent"]},
            },
        }

    @property
    def time(self) -> float:
        return 0.0

    def capabilities(self) -> Capabilities:
        return Capabilities(
            domain="solid",
            method="fem_modal",
            steppable=False,
            state_access="full",
            differentiable="none",
            device="cpu",
            precision="fp64",
            deterministic=True,
            observables=[
                ObservableSpec(name="frequencies_hz", unit="Hz", host_readback=True),
                ObservableSpec(name="modes", unit="m/sqrt(kg)", host_readback=True),
                ObservableSpec(name="stiffness_matrix", unit="N/m", host_readback=True),
                ObservableSpec(name="mass_matrix", unit="kg", host_readback=True),
                ObservableSpec(name="nodal_mass", unit="kg", host_readback=True),
            ],
            supported_bc=["fixed_nodes", "fixed_dofs"],
            supported_loads=["initial_displacement", "initial_velocity", "harmonic_nodal_force"],
            cost_hint="dense O(ndof^3) eigensolve; intended for small meshes",
            failure_modes=[
                "dense memory/time blow-up on large meshes",
                "linear Tet4 locking in bending-dominated cases",
                "no nonlinear material, contact, or geometric stiffness",
            ],
        )

    def observe(self, name: str):
        if name in ("frequencies", "frequencies_hz"):
            return self.solve_modes().frequencies_hz.copy()
        if name == "angular_frequencies":
            return self.solve_modes().angular_frequencies.copy()
        if name == "modes":
            return self.solve_modes().modes.copy()
        if name in ("K", "stiffness", "stiffness_matrix"):
            return self.stiffness_matrix()
        if name in ("M", "mass", "mass_matrix"):
            return self.mass_matrix()
        if name == "nodal_mass":
            return self.nodal_mass.copy()
        raise KeyError(f"unknown observable {name!r}")

    def stiffness_matrix(self) -> np.ndarray:
        return self._K.copy()

    def mass_matrix(self) -> np.ndarray:
        if self.mass_model == "lumped":
            return np.diag(self._M_diag)
        return self._M.copy()

    def reduced_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        fd = self.free_dofs
        kff = self._K[np.ix_(fd, fd)].copy()
        if self.mass_model == "lumped":
            mff = np.diag(self._M_diag[fd])
        else:
            mff = self._M[np.ix_(fd, fd)].copy()
        return kff, mff

    def solve_modes(
        self,
        n_modes: int | None = None,
        *,
        include_rigid: bool = False,
        rigid_mode_tol: float | None = None,
    ) -> ModalResult:
        """Solve the constrained generalized eigenproblem.

        By default near-zero rigid modes are filtered out.  Set
        ``include_rigid=True`` for free-free diagnostics.
        """

        if n_modes is not None and int(n_modes) <= 0:
            raise ValueError("n_modes must be positive when provided")
        fd = self.free_dofs
        kff = self._K[np.ix_(fd, fd)]

        if self.mass_model == "lumped":
            m = self._M_diag[fd]
            inv_sqrt_m = 1.0 / np.sqrt(m)
            a = inv_sqrt_m[:, None] * kff * inv_sqrt_m[None, :]
            evals, y = np.linalg.eigh(0.5 * (a + a.T))
            phi_free = inv_sqrt_m[:, None] * y
        else:
            mff = self._M[np.ix_(fd, fd)]
            chol = np.linalg.cholesky(mff)
            tmp = np.linalg.solve(chol, kff)
            a = np.linalg.solve(chol, tmp.T).T
            evals, y = np.linalg.eigh(0.5 * (a + a.T))
            phi_free = np.linalg.solve(chol.T, y)

        evals = np.asarray(evals, dtype=np.float64)
        scale = max(float(np.max(np.abs(evals))) if evals.size else 0.0, 1.0)
        negative_tol = 1.0e-10 * scale
        if evals.size and float(np.min(evals)) < -negative_tol:
            raise ValueError("stiffness/mass pair produced a negative eigenvalue")
        evals = np.where(np.abs(evals) <= negative_tol, 0.0, np.maximum(evals, 0.0))

        tol = self.rigid_mode_tol if rigid_mode_tol is None else float(rigid_mode_tol)
        cutoff = tol * scale
        keep = np.ones(evals.shape, dtype=bool) if include_rigid else (evals > cutoff)
        idx = np.flatnonzero(keep)
        if n_modes is not None:
            idx = idx[: int(n_modes)]

        selected = evals[idx]
        phi = np.zeros((idx.size, self.n_dof), dtype=np.float64)
        if idx.size:
            phi[:, fd] = phi_free[:, idx].T
            phi = self._renormalize_modes(phi)

        omega = np.sqrt(np.maximum(selected, 0.0))
        freq = omega / (2.0 * math.pi)
        periods = np.full_like(freq, np.inf)
        nz = omega > 0.0
        periods[nz] = 2.0 * math.pi / omega[nz]
        result = ModalResult(
            eigenvalues=selected,
            angular_frequencies=omega,
            frequencies_hz=freq,
            periods=periods,
            modes=phi.reshape(idx.size, self.n_node, 3),
            free_dofs=fd.copy(),
            mass_model=self.mass_model,
        )
        return result

    def modal_mass_matrix(self, modes: ModalResult | None = None) -> np.ndarray:
        result = self._result_or_solve(modes)
        phi = result.mode_matrix
        return self._mass_weighted_product(phi, phi)

    def modal_stiffness_matrix(self, modes: ModalResult | None = None) -> np.ndarray:
        result = self._result_or_solve(modes)
        phi = result.mode_matrix
        return phi @ (self._K @ phi.T)

    def project_initial_state(
        self,
        displacement,
        velocity=None,
        *,
        modes: ModalResult | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project initial fields to modal coordinates ``q0, qdot0``."""

        result = self._result_or_solve(modes)
        phi = result.mode_matrix
        u0 = _flatten_field(displacement, self.n_node, "displacement")
        if velocity is None:
            v0 = np.zeros_like(u0)
        else:
            v0 = _flatten_field(velocity, self.n_node, "velocity")
        _assert_fixed_dofs_zero(u0, self.fixed_dofs, "displacement")
        _assert_fixed_dofs_zero(v0, self.fixed_dofs, "velocity")
        return self._mass_inner(phi, u0), self._mass_inner(phi, v0)

    def free_vibration_response(
        self,
        times,
        displacement0,
        velocity0=None,
        *,
        modes: ModalResult | None = None,
        damping_ratios=0.0,
    ) -> np.ndarray:
        """Return displacement response ``u(t)`` by modal superposition."""

        result = self._result_or_solve(modes)
        times = np.asarray(times, dtype=np.float64)
        if times.ndim != 1:
            raise ValueError("times must be a 1D array")
        q0, qd0 = self.project_initial_state(displacement0, velocity0, modes=result)
        zeta = _modal_vector(damping_ratios, result.n_modes, "damping_ratios")
        if np.any((zeta < 0.0) | (zeta >= 1.0)):
            raise ValueError("free_vibration_response supports 0 <= damping < 1")

        q = np.empty((result.n_modes, times.size), dtype=np.float64)
        for i, (omega, zi) in enumerate(zip(result.angular_frequencies, zeta)):
            if omega == 0.0:
                q[i] = q0[i] + qd0[i] * times
            elif zi == 0.0:
                q[i] = q0[i] * np.cos(omega * times) + (qd0[i] / omega) * np.sin(omega * times)
            else:
                wd = omega * math.sqrt(max(1.0 - zi * zi, 0.0))
                coeff = (qd0[i] + zi * omega * q0[i]) / wd
                q[i] = np.exp(-zi * omega * times) * (
                    q0[i] * np.cos(wd * times) + coeff * np.sin(wd * times)
                )

        response = q.T @ result.mode_matrix
        return response.reshape(times.size, self.n_node, 3)

    def frequency_response(
        self,
        load,
        frequencies_hz,
        *,
        modes: ModalResult | None = None,
        damping_ratios=0.0,
    ) -> np.ndarray:
        """Complex steady-state harmonic displacement under nodal force load."""

        result = self._result_or_solve(modes)
        load_vec = _flatten_field(load, self.n_node, "load")
        freq = np.asarray(frequencies_hz, dtype=np.float64)
        if freq.ndim != 1:
            raise ValueError("frequencies_hz must be a 1D array")
        zeta = _modal_vector(damping_ratios, result.n_modes, "damping_ratios")
        if np.any(zeta < 0.0):
            raise ValueError("damping_ratios must be non-negative")

        omega_exc = 2.0 * math.pi * freq
        omega_n = result.angular_frequencies
        gamma = result.mode_matrix @ load_vec
        denom = (
            omega_n[:, None] ** 2
            - omega_exc[None, :] ** 2
            + 2.0j * zeta[:, None] * omega_n[:, None] * omega_exc[None, :]
        )
        scale = max(
            float(np.max(omega_n**2)) if omega_n.size else 0.0,
            float(np.max(omega_exc**2)) if omega_exc.size else 0.0,
            1.0,
        )
        if np.any(np.abs(denom) <= 1.0e-14 * scale):
            raise ValueError(
                "singular harmonic response: excitation hits an undamped resonance "
                "or a zero-frequency rigid mode; add damping or avoid that frequency"
            )
        q = gamma[:, None] / denom
        response = q.T @ result.mode_matrix.astype(np.complex128)
        return response.reshape(freq.size, self.n_node, 3)

    def _normalize_fixed_dofs(self, fixed_nodes, fixed_dofs) -> np.ndarray:
        fixed = np.zeros(self.n_dof, dtype=bool)
        if fixed_nodes is not None:
            nodes = np.asarray(list(fixed_nodes), dtype=np.int64)
            if nodes.size and (nodes.min() < 0 or nodes.max() >= self.n_node):
                raise ValueError("fixed_nodes index out of range")
            for n in nodes:
                fixed[3 * n : 3 * n + 3] = True
        if fixed_dofs is not None:
            dofs = np.asarray(fixed_dofs)
            if dofs.dtype.kind == "b":
                if dofs.shape != (self.n_dof,):
                    raise ValueError("fixed_dofs boolean mask must have shape (3*n_node,)")
                fixed |= dofs
            else:
                dofs = dofs.astype(np.int64)
                if dofs.size and (dofs.min() < 0 or dofs.max() >= self.n_dof):
                    raise ValueError("fixed_dofs index out of range")
                fixed[dofs] = True
        return fixed

    def _assemble(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        k = np.zeros((self.n_dof, self.n_dof), dtype=np.float64)
        m = None if self.mass_model == "lumped" else np.zeros_like(k)
        m_diag = np.zeros(self.n_dof, dtype=np.float64)
        nodal_mass = np.zeros(self.n_node, dtype=np.float64)

        for conn in self.elements:
            grad, volume = _tet4_grad_volume(self.nodes[conn])
            ke = _tet4_stiffness(grad, volume, self.lam, self.mu)
            dofs = _dof_ids(conn)
            k[np.ix_(dofs, dofs)] += ke

            if self.mass_model == "lumped":
                node_m = self.rho * volume / 4.0
                nodal_mass[conn] += node_m
                for node in conn:
                    m_diag[3 * node : 3 * node + 3] += node_m
            else:
                me = _tet4_consistent_mass(volume, self.rho)
                m[np.ix_(dofs, dofs)] += me
                nodal_mass[conn] += self.rho * volume / 4.0

        if self.mass_model == "consistent":
            m_diag = np.diag(m).copy()
        if np.any(m_diag <= 0.0):
            raise ValueError("node with zero mass detected (orphan node?)")
        return 0.5 * (k + k.T), None if m is None else 0.5 * (m + m.T), m_diag, nodal_mass

    def _result_or_solve(self, result: ModalResult | None) -> ModalResult:
        if result is not None:
            return result
        return self.solve_modes()

    def _mass_apply(self, vec: np.ndarray) -> np.ndarray:
        if self.mass_model == "lumped":
            return self._M_diag * vec
        return self._M @ vec

    def _mass_inner(self, modes_flat: np.ndarray, vector_flat: np.ndarray) -> np.ndarray:
        return modes_flat @ self._mass_apply(vector_flat)

    def _mass_weighted_product(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        if self.mass_model == "lumped":
            return (left * self._M_diag[None, :]) @ right.T
        return left @ (self._M @ right.T)

    def _renormalize_modes(self, phi: np.ndarray) -> np.ndarray:
        gram = self._mass_weighted_product(phi, phi)
        scale = np.sqrt(np.maximum(np.diag(gram), 1.0e-300))
        return phi / scale[:, None]


__all__ = ["ModalResult", "ModalTet4Solver"]
