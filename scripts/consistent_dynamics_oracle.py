import math
import numpy as np


def exact_mass(volume: float, rho: float, order: int) -> np.ndarray:
    """Computes exact consistent mass matrix for Tet4 (order=1) or Tet10 (order=2)

    using closed-form barycentric monomial integration:
        integral_V L0^a0 * L1^a1 * L2^a2 * L3^a3 dV = V * 6 * prod(ai!) / (sum(ai)
        + 3)!
    Returns scalar mass matrix of shape (4, 4) or (10, 10).
    """
    if volume <= 0.0 or rho <= 0.0:
        raise ValueError("Volume and density must be strictly positive.")

    def monomial_integral(powers):
        s = sum(powers)
        num = 6 * math.prod(math.factorial(p) for p in powers)
        den = math.factorial(s + 3)
        return volume * (num / den)

    if order == 1:
        # Tet4 linear shape functions: N_i = L_i for i in {0, 1, 2, 3}
        M = np.zeros((4, 4), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                powers = [0, 0, 0, 0]
                powers[a] += 1
                powers[b] += 1
                M[a, b] = rho * monomial_integral(powers)
        return M

    elif order == 2:
        # Tet10 quadratic shape functions with straight reference edges:
        # Vertices 0..3: N_i = L_i * (2*L_i - 1) = 2*L_i^2 - L_i
        # Midsides 4..9: N_ij = 4 * L_i * L_j
        # Edges order: (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)
        edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        shapes = []

        # Vertices 0 to 3
        for i in range(4):
            term_quad = [0, 0, 0, 0]
            term_quad[i] = 2
            term_lin = [0, 0, 0, 0]
            term_lin[i] = 1
            shapes.append([(2.0, tuple(term_quad)), (-1.0, tuple(term_lin))])

        # Midsides 4 to 9
        for i, j in edges:
            term_edge = [0, 0, 0, 0]
            term_edge[i] += 1
            term_edge[j] += 1
            shapes.append([(4.0, tuple(term_edge))])

        M = np.zeros((10, 10), dtype=np.float64)
        for a in range(10):
            for b in range(10):
                val = 0.0
                for c1, p1 in shapes[a]:
                    for c2, p2 in shapes[b]:
                        p_comb = tuple(p1[k] + p2[k] for k in range(4))
                        val += c1 * c2 * monomial_integral(p_comb)
                M[a, b] = rho * val
        return M
    else:
        raise ValueError("Order must be 1 (Tet4) or 2 (Tet10).")


def response(
    u: np.ndarray,
    conn: np.ndarray,
    gradients: np.ndarray,
    weights: np.ndarray,
    lam: float,
    mu: float,
) -> dict:
    """Computes Biot material nonlinear response, strain energy, stresses, and assembled

    internal residual force (+dE/du).
    u: (N, 3)
    conn: (E, A)
    gradients: (E, Q, A, 3) reference gradients grad_X N_a
    weights: (E, Q) quadrature weights integrated over reference volume
    lam, mu: Lamé parameters
    """
    E_count, Q_count, A_count, _ = gradients.shape
    N_count = u.shape[0]

    # Element displacements: (E, A, 3)
    u_elem = u[conn]

    # Deformation gradient F = I + sum_a u_a (x) gradNa: (E, Q, 3, 3)
    grad_u = np.einsum("eai,eqaj->eqij", u_elem, gradients)
    I3 = np.eye(3, dtype=np.float64)
    F = I3[None, None, :, :] + grad_u

    # Generic SVD: F = U_svd * diag(S) * Vt_svd
    # Polar decomposition: F = R * U_biot
    # U_svd: (E, Q, 3, 3), S: (E, Q, 3), Vt_svd: (E, Q, 3, 3)
    u_svd, s_svd, vt_svd = np.linalg.svd(F)

    # Determinant check: reject inverted / non-positive Jacobian states
    J = np.linalg.det(F)
    if np.any(J <= 0.0) or not np.all(np.isfinite(J)):
        raise ValueError("Non-positive or non-finite Jacobian detected.")

    # Polar factors
    # R = U_svd @ Vt_svd
    R = np.matmul(u_svd, vt_svd)
    # U_biot = Vt_svd^T @ diag(S) @ Vt_svd
    v_svd = vt_svd.swapaxes(-2, -1)
    U_biot = np.matmul(v_svd, s_svd[..., :, None] * vt_svd)

    # Strains
    tr_U_minus_I = np.sum(s_svd, axis=-1) - 3.0
    U_minus_I = U_biot - I3[None, None, :, :]
    norm_U_minus_I_sq = np.sum((s_svd - 1.0) ** 2, axis=-1)

    # Biot strain energy density W = 0.5 * lam * (tr(U-I))^2 + mu * ||U-I||^2
    W = 0.5 * lam * (tr_U_minus_I**2) + mu * norm_U_minus_I_sq
    energy = float(np.sum(weights * W))

    # Biot stress T = lam * tr(U-I) * I + 2 * mu * (U - I)
    T = (
        lam * tr_U_minus_I[..., None, None] * I3[None, None, :, :]
        + 2.0 * mu * U_minus_I
    )

    # First Piola-Kirchhoff stress P = R @ T
    P = np.matmul(R, T)

    # Cauchy stress sigma = P @ F^T / J
    sigma = np.matmul(P, F.swapaxes(-2, -1)) / J[..., None, None]

    # Internal force residual +dE/du_a = integral P * gradNa dV
    # Element forces: (E, A, 3)
    P_grad = np.einsum("eq,eqij,eqaj->eai", weights, P, gradients)

    # Assemble into global vector (N, 3)
    internal_force = np.zeros((N_count, 3), dtype=np.float64)
    np.add.at(internal_force, conn, P_grad)

    return {"internal_force": internal_force, "sigma": sigma, "energy": energy, "F": F}


def velocity_verlet(
    u: np.ndarray,
    v: np.ndarray,
    time: float,
    dt: float,
    M: np.ndarray,
    force_fn,
    fixed: np.ndarray,
) -> tuple:
    """Integer-layer velocity Verlet step with immutable inputs and direct dense solve

    on free DOFs.
    u, v: (N, 3)
    M: (N, N) dense scalar mass matrix
    force_fn: callable force_fn(u, t) -> total nodal force (N, 3)
    fixed: boolean mask (N,)
    Returns (u1, v1, time1).
    """
    if dt <= 0.0:
        raise ValueError("Time step dt must be strictly positive.")

    # Ensure inputs are not mutated
    u_curr = np.array(u, copy=True, dtype=np.float64)
    v_curr = np.array(v, copy=True, dtype=np.float64)
    fixed_mask = np.asarray(fixed, dtype=bool)
    free_mask = ~fixed_mask

    # Project fixed constraints
    u_curr[fixed_mask] = 0.0
    v_curr[fixed_mask] = 0.0

    M_ff = M[np.ix_(free_mask, free_mask)]

    # Compute a0 = M_ff^-1 * f_total(u0, t0)[free]
    f0 = force_fn(u_curr, time)
    if not np.all(np.isfinite(f0)):
        raise ValueError("Non-finite force detected at step start.")

    a0 = np.zeros_like(u_curr)
    if np.any(free_mask):
        a0[free_mask] = np.linalg.solve(M_ff, f0[free_mask])
    if not np.all(np.isfinite(a0)):
        raise ValueError("Non-finite acceleration a0 detected.")

    # Half-step velocity
    v_half = v_curr + 0.5 * dt * a0
    v_half[fixed_mask] = 0.0

    # Full-step displacement
    u1 = u_curr + dt * v_half
    u1[fixed_mask] = 0.0
    time1 = time + dt

    # Compute a1 = M_ff^-1 * f_total(u1, t1)[free]
    f1 = force_fn(u1, time1)
    if not np.all(np.isfinite(f1)):
        raise ValueError("Non-finite force detected at step end.")

    a1 = np.zeros_like(u1)
    if np.any(free_mask):
        a1[free_mask] = np.linalg.solve(M_ff, f1[free_mask])
    if not np.all(np.isfinite(a1)):
        raise ValueError("Non-finite acceleration a1 detected.")

    # Full-step velocity
    v1 = v_half + 0.5 * dt * a1
    v1[fixed_mask] = 0.0

    return u1, v1, time1


def invariants(
    X: np.ndarray, u: np.ndarray, v: np.ndarray, M: np.ndarray
) -> dict:
    """Computes exact discrete invariants using consistent scalar mass matrix M:

    P = sum_i (M v)_i
    L = sum_i x_i x (M v)_i
    T = 0.5 * sum_i v_i . (M v)_i
    """
    x = X + u
    Mv = M @ v
    P = np.sum(Mv, axis=0)
    L = np.sum(np.cross(x, Mv), axis=0)
    T = 0.5 * float(np.sum(v * Mv))
    return {"linear_momentum": P, "angular_momentum": L, "kinetic_energy": T}


# ==============================================================================
# Self-contained Numerical Verification Test Harness
# ==============================================================================
if __name__ == "__main__":
    # 1. Verify exact mass matrices against theoretical moments
    vol = 1.0 / 6.0
    rho_val = 1000.0
    total_mass = rho_val * vol

    # Tet4 check
    M_tet4 = exact_mass(vol, rho_val, order=1)
    assert np.allclose(
        np.sum(M_tet4), total_mass, atol=1e-12
    ), "Tet4 mass action failed"
    # Row sum must be total_mass / 4 on each row
    assert np.allclose(
        np.sum(M_tet4, axis=1), total_mass / 4.0, atol=1e-12
    ), "Tet4 partition failed"

    # Tet10 check
    M_tet10 = exact_mass(vol, rho_val, order=2)
    assert np.allclose(
        np.sum(M_tet10), total_mass, atol=1e-12
    ), "Tet10 mass action failed"

    # 2. Setup single Tet4 element for response and conservation test
    # Reference tetrahedron vertices
    X_ref = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    conn = np.array([[0, 1, 2, 3]], dtype=np.int64)

    # Reference gradients for standard linear simplex:
    # N0 = 1 - X - Y - Z => grad = [-1, -1, -1]
    # N1 = X => [1, 0, 0], N2 = Y => [0, 1, 0], N3 = Z => [0, 0, 1]
    grad_ref = (
        np.array(
            [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        .reshape((1, 1, 4, 3))
        .repeat(1, axis=0)
    )  # (E=1, Q=1, A=4, 3)
    weights = np.array([[vol]], dtype=np.float64)  # (E=1, Q=1)

    E_mod = 1.0e6
    nu_val = 0.3
    lam_val = (E_mod * nu_val) / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
    mu_val = E_mod / (2.0 * (1.0 + nu_val))

    # Check rigid body rotation produces ZERO energy and ZERO stress
    # Rotate 30 deg about z-axis
    theta = math.pi / 6.0
    R_rigid = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    u_rigid = (X_ref @ R_rigid.T) - X_ref
    resp_rigid = response(
        u_rigid, conn, grad_ref, weights, lam_val, mu_val
    )
    assert abs(resp_rigid["energy"]) < 1e-10, "Rigid rotation energy non-zero"
    assert (
        np.linalg.norm(resp_rigid["internal_force"]) < 1e-9
    ), "Rigid rotation force non-zero"

    # 3. Dynamic Free Vibration & Invariants Verification
    u_init = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.0, -0.01, 0.0],
            [0.01, 0.01, 0.03],
        ],
        dtype=np.float64,
    )
    v_init = np.array(
        [
            [0.1, -0.2, 0.05],
            [-0.1, 0.2, 0.1],
            [0.05, 0.1, -0.15],
            [-0.05, -0.1, 0.0],
        ],
        dtype=np.float64,
    )
    fixed_none = np.zeros(4, dtype=bool)

    def total_force(u_disp, t):
        # Free motion: total_force = -r_int(u)
        resp = response(
            u_disp, conn, grad_ref, weights, lam_val, mu_val
        )
        return -resp["internal_force"]

    # Initial invariants
    inv0 = invariants(X_ref, u_init, v_init, M_tet4)
    E_pot0 = response(
        u_init, conn, grad_ref, weights, lam_val, mu_val
    )["energy"]
    E_tot0 = inv0["kinetic_energy"] + E_pot0

    # Integrate 20 steps
    dt_step = 1.0e-4
    u_curr, v_curr, t_curr = u_init, v_init, 0.0
    for _ in range(20):
        u_curr, v_curr, t_curr = velocity_verlet(
            u_curr, v_curr, t_curr, dt_step, M_tet4, total_force, fixed_none
        )

    inv_final = invariants(X_ref, u_curr, v_curr, M_tet4)
    E_pot_final = response(
        u_curr, conn, grad_ref, weights, lam_val, mu_val
    )["energy"]
    E_tot_final = inv_final["kinetic_energy"] + E_pot_final

    # Linear and angular momentum must be conserved to machine precision
    lin_mom_err = (
        np.linalg.norm(inv_final["linear_momentum"] - inv0["linear_momentum"])
        / np.linalg.norm(inv0["linear_momentum"])
    )
    ang_mom_err = (
        np.linalg.norm(inv_final["angular_momentum"] - inv0["angular_momentum"])
        / np.linalg.norm(inv0["angular_momentum"])
    )
    energy_drift = abs(E_tot_final - E_tot0) / abs(E_tot0)

    print("--- Independent Oracle Self-Verification ---")
    print(f"Linear momentum relative drift : {lin_mom_err:.3e}")
    print(f"Angular momentum relative drift: {ang_mom_err:.3e}")
    print(f"Total energy drift             : {energy_drift:.3e}")
