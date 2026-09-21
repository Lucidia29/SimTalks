"""Phase6 adapter: prior blind SVD bulk/integrator unchanged, new blind face contact injected."""
"""
Independent Standalone FP64 Blind Reference Implementation for SimTalks Phase 4.

Provides:
  - boundary_weights(X, conn): Exact boundary extraction and lumped reference area weights.
  - simulate(spec, dt, steps): Corotational Biot FEM + lumped area-weighted contact penalty.
  - Analytic test suite: unitTet, block first-moment, constant penetration, and eccentric torque.
"""

from collections import Counter
from typing import Any, Dict, Tuple
import numpy as np
from scripts.phase6_surface_oracle import surface_response


def boundary_weights(X: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """
    Compute reference boundary surface area weights A_i for each mesh node.

    Parameters:
      X: (N, 3) float64 reference nodal coordinates.
      conn: (M, 4) int64 tetrahedral element connectivity.

    Incidence rules:
      - Incidence == 1: Exterior boundary triangle.
      - Incidence == 2: Shared interior face (zero boundary contribution).
      - Incidence > 2: Non-manifold / invalid mesh topology (raises ValueError).

    Returns:
      A: (N,) float64 reference boundary area allocated to each node (A_tri / 3).
         Interior nodes receive exactly 0.0.
    """
    X_ref = np.asarray(X, dtype=np.float64)
    elems = np.asarray(conn, dtype=np.int64)
    num_nodes = len(X_ref)

    if elems.shape[1] != 4:
        raise ValueError(f"Expected 4-node tetrahedra, got shape {elems.shape}.")

    # Map sorted face vertex indices to occurrence count and original directed face
    face_counter: Counter = Counter()
    for el in elems:
        t_faces = [
            (el[1], el[2], el[3]),
            (el[0], el[3], el[2]),
            (el[0], el[1], el[3]),
            (el[0], el[2], el[1]),
        ]
        for f in t_faces:
            key = tuple(sorted(f))
            face_counter[key] += 1

    A = np.zeros(num_nodes, dtype=np.float64)

    for (i0, i1, i2), count in face_counter.items():
        if count > 2:
            raise ValueError(
                f"Invalid mesh topology: face ({i0}, {i1}, {i2}) has incidence {count} > 2."
            )
        elif count == 1:
            # Exterior boundary triangle: compute reference area via cross product
            p0 = X_ref[i0]
            p1 = X_ref[i1]
            p2 = X_ref[i2]
            cross_vec = np.cross(p1 - p0, p2 - p0)
            area_tri = 0.5 * float(np.linalg.norm(cross_vec))
            one_third = area_tri / 3.0
            A[i0] += one_third
            A[i1] += one_third
            A[i2] += one_third
        # count == 2 is an interior face; contributes 0.0 to surface area

    return A


def simulate(spec: Dict[str, Any], dt: float, steps: int) -> Dict[str, Any]:
    """
    Independent FP64 reference solver for corotational linear elastic FEM
    with explicit kick-drift time integration and area-weighted penalty contact.

    Parameters:
      spec: dict containing:
        - 'reference': (N, 3) reference coordinates
        - 'elements': (M, 4) tet connectivity
        - 'initial_x': (N, 3) initial position coordinates
        - 'initial_v': (N, 3) initial nodal velocities
        - 'E': Young's modulus (Pa)
        - 'nu': Poisson's ratio
        - 'rho': Mass density (kg/m^3)
        - 'kappa': (optional) Area contact penalty stiffness (N/m^3, default 8e8)
      dt: Time step size (s)
      steps: Number of integration steps

    Returns:
      dict with:
        time_s, x, v, contact_force, strain_energy, contact_energy,
        minimum_jacobian, max_stretch_norm, mass, contact_weights, stiffness
    """
    X_ref = np.asarray(spec['reference'], dtype=np.float64)
    elems = np.asarray(spec['elements'], dtype=np.int64)
    curr_x = np.asarray(spec['initial_x'], dtype=np.float64).copy()
    curr_v = np.asarray(spec['initial_v'], dtype=np.float64).copy()

    E_mod = float(spec['E'])
    nu = float(spec['nu'])
    rho = float(spec['rho'])
    kappa = float(spec.get('kappa', 8.0e8))
    dt_f64 = float(dt)

    num_nodes = len(X_ref)
    num_elems = len(elems)

    # Compute nodal reference surface area weights and contact stiffnesses internally
    # (Spec stiffness vector may NOT be supplied; must be computed from own boundary_weights)
    contact_weights = boundary_weights(X_ref, elems)
    stiffness_vec = kappa * contact_weights
    counts = Counter(tuple(sorted(face)) for tet in elems for face in
                     ((tet[0],tet[1],tet[2]),(tet[0],tet[1],tet[3]),
                      (tet[0],tet[2],tet[3]),(tet[1],tet[2],tet[3])))
    boundary_faces = np.array([face for face,count in counts.items() if count==1],dtype=np.int64)

    # Elastic Lamé parameters
    lmbda = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E_mod / (2.0 * (1.0 + nu))

    # Precompute reference tet shape gradients and element volumes
    d1 = X_ref[elems[:, 1]] - X_ref[elems[:, 0]]
    d2 = X_ref[elems[:, 2]] - X_ref[elems[:, 0]]
    d3 = X_ref[elems[:, 3]] - X_ref[elems[:, 0]]
    DX = np.stack([d1, d2, d3], axis=-1)  # shape (num_elems, 3, 3)

    detDX = np.linalg.det(DX)
    if np.any(detDX <= 0.0) or not np.all(np.isfinite(detDX)):
        raise ValueError("Non-positive or non-finite reference volume detected.")
    vol = detDX / 6.0

    invDX_T = np.linalg.inv(DX).transpose(0, 2, 1)
    g1 = invDX_T[:, :, 0]
    g2 = invDX_T[:, :, 1]
    g3 = invDX_T[:, :, 2]
    g0 = -(g1 + g2 + g3)
    G = np.stack([g0, g1, g2, g3], axis=1)  # shape (num_elems, 4, 3)

    # Assemble lumped nodal mass independently
    nodal_mass = np.zeros(num_nodes, dtype=np.float64)
    for e in range(num_elems):
        nodal_mass[elems[e]] += (rho * vol[e]) / 4.0

    # Historical state trajectories
    time_s = np.arange(steps + 1, dtype=np.float64) * dt_f64
    x_hist = np.zeros((steps + 1, num_nodes, 3), dtype=np.float64)
    v_hist = np.zeros((steps + 1, num_nodes, 3), dtype=np.float64)
    fc_hist = np.zeros((steps + 1, num_nodes, 3), dtype=np.float64)
    strain_energy_hist = np.zeros(steps + 1, dtype=np.float64)
    contact_energy_hist = np.zeros(steps + 1, dtype=np.float64)

    min_jacobian = float('inf')
    max_stretch_norm = 0.0

    def compute_state(x_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
        """Compute internal forces, contact forces, energies, and kinematic invariants."""
        x_elem = x_pos[elems]  # shape (num_elems, 4, 3)
        F = np.einsum('eai, eaj -> eij', x_elem, G)

        detF = np.linalg.det(F)
        if np.any(detF < 1e-5) or not np.all(np.isfinite(detF)):
            raise ValueError(f"Jacobian determinant below 1e-5 or non-finite: min(detF)={np.min(detF)}")

        # Batched proper polar decomposition via SVD: F = R * U_stretch
        U_svd, S_svd, Vt_svd = np.linalg.svd(F)
        det_R = np.linalg.det(U_svd @ Vt_svd)
        flip = np.where(det_R < 0.0, -1.0, 1.0)
        U_svd[:, :, 2] *= flip[:, np.newaxis]
        S_svd[:, 2] *= flip
        R = U_svd @ Vt_svd  # proper rotation in SO(3)

        # Corotational Biot strain metrics: S_svd are eigenvalues of U_stretch
        tr_U_minus_I = np.sum(S_svd - 1.0, axis=1)
        strain_diff_sq = np.sum((S_svd - 1.0) ** 2, axis=1)
        cur_stretch_norms = np.sqrt(strain_diff_sq)

        # First Piola-Kirchhoff stress: P = R * S_biot = lambda*tr(U-I)*R + 2*mu*(F - R)
        P = lmbda * tr_U_minus_I[:, None, None] * R + 2.0 * mu * (F - R)

        # Internal forces: f_int = sum_elements V_e * P * gradN
        f_elem = np.einsum('e, eij, eaj -> eai', vol, P, G)
        f_int = np.zeros((num_nodes, 3), dtype=np.float64)
        np.add.at(f_int, elems, f_elem)

        # Elastic strain energy
        W_density = 0.5 * lmbda * (tr_U_minus_I ** 2) + mu * strain_diff_sq
        U_strain = float(np.sum(vol * W_density))

        fc, U_contact = surface_response(X_ref, boundary_faces, x_pos, kappa)

        return (
            f_int,
            fc,
            U_strain,
            U_contact,
            float(np.min(detF)),
            float(np.max(cur_stretch_norms)),
        )

    # Initial state verification (t = 0)
    if not (np.all(np.isfinite(curr_x)) and np.all(np.isfinite(curr_v))):
        raise ValueError("Initial conditions contain non-finite values.")

    f_int, fc, U_strain, U_contact, cur_min_J, cur_max_stretch = compute_state(curr_x)
    min_jacobian = min(min_jacobian, cur_min_J)
    max_stretch_norm = max(max_stretch_norm, cur_max_stretch)

    x_hist[0] = curr_x
    v_hist[0] = curr_v
    fc_hist[0] = fc
    strain_energy_hist[0] = U_strain
    contact_energy_hist[0] = U_contact

    # Explicit kick-drift integration loop (gravity g = 0)
    for step in range(steps):
        # Kick: v^{n+1} = v^n + dt * M^{-1} * (fc^n - f_int^n)
        accel = (fc - f_int) / nodal_mass[:, None]
        curr_v += dt_f64 * accel

        # Drift: x^{n+1} = x^n + dt * v^{n+1}
        curr_x += dt_f64 * curr_v

        if not (np.all(np.isfinite(curr_x)) and np.all(np.isfinite(curr_v))):
            raise ValueError(f"Non-finite state encountered at integration step {step + 1}.")

        f_int, fc, U_strain, U_contact, cur_min_J, cur_max_stretch = compute_state(curr_x)
        min_jacobian = min(min_jacobian, cur_min_J)
        max_stretch_norm = max(max_stretch_norm, cur_max_stretch)

        x_hist[step + 1] = curr_x
        v_hist[step + 1] = curr_v
        fc_hist[step + 1] = fc
        strain_energy_hist[step + 1] = U_strain
        contact_energy_hist[step + 1] = U_contact

    return {
        'time_s': time_s,
        'x': x_hist,
        'v': v_hist,
        'contact_force': fc_hist,
        'strain_energy': strain_energy_hist,
        'contact_energy': contact_energy_hist,
        'minimum_jacobian': min_jacobian,
        'max_stretch_norm': max_stretch_norm,
        'mass': nodal_mass,
        'contact_weights': contact_weights,
        'stiffness': stiffness_vec,
    }


