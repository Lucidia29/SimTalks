# Conservative triangle contact oracle; stable two-positive-gap integral qualified in S8/S10.
import numpy as np

def surface_response(X, faces, x, kappa, point=(0.0, 0.0, 0.0), normal=(0.0, 1.0, 0.0)):
    """
    Computes conservative reference-surface penalty contact nodal forces and total energy.
    
    Parameters
    ----------
    X : np.ndarray of shape (N, 3)
        Undeformed reference nodal coordinates.
    faces : np.ndarray of shape (F, 3)
        Boundary triangle connectivity indices.
    x : np.ndarray of shape (N, 3)
        Current deformed nodal coordinates.
    kappa : float
        Penalty stiffness in N/m^3. Must be finite and non-negative.
    point : array_like of shape (3,), optional
        A point on the rigid contact plane. Default is (0, 0, 0).
    normal : array_like of shape (3,), optional
        Outward normal vector of the rigid contact plane. Default is (0, 1, 0).
        
    Returns
    -------
    nodal_forces : np.ndarray of shape (N, 3)
        Consistent nodal forces f_a = -dU/dx_a in Newtons.
    total_energy : float
        Total contact potential energy U in Joules.
    """
    # 1. Validate inputs
    X = np.asarray(X, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    p0 = np.asarray(point, dtype=np.float64).reshape(3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(x)) and 
            np.all(np.isfinite(p0)) and np.all(np.isfinite(n))):
        raise ValueError("Non-finite coordinates or plane parameters detected.")
    
    n_norm = np.linalg.norm(n)
    if n_norm <= 1e-15:
        raise ValueError("Contact plane normal vector cannot be degenerate or zero.")
    n = n / n_norm
    
    if kappa < 0.0 or not np.isfinite(kappa):
        raise ValueError("Stiffness kappa must be non-negative and finite.")
    if len(faces) == 0:
        return np.zeros_like(x, dtype=np.float64), 0.0

    # 2. Reference geometry (Reference area never current area)
    X_faces = X[faces]  # Shape: (F, 3, 3)
    V12 = X_faces[:, 1, :] - X_faces[:, 0, :]
    V13 = X_faces[:, 2, :] - X_faces[:, 0, :]
    cross_prod = np.cross(V12, V13)
    A0 = 0.5 * np.linalg.norm(cross_prod, axis=1)  # Shape: (F,)
    
    if np.any(A0 <= 1e-16):
        raise ValueError("Degenerate reference boundary triangle with zero or negative area detected.")

    # 3. Penetration evaluation at deformed vertices
    x_faces = x[faces]  # Shape: (F, 3, 3)
    # g = -n dot (x - p0)
    g = -np.sum((x_faces - p0) * n, axis=2)  # Shape: (F, 3)

    pos = g > 0.0
    num_pos = np.sum(pos, axis=1)  # Shape: (F,)

    nodal_forces = np.zeros_like(x, dtype=np.float64)
    total_energy = 0.0

    # Case 3: All 3 vertices penetrating
    m3 = (num_pos == 3)
    if np.any(m3):
        g_m3 = g[m3]
        A0_m3 = A0[m3]
        g0, g1, g2 = g_m3[:, 0], g_m3[:, 1], g_m3[:, 2]
        g_sum = g0 + g1 + g2
        
        I0_m3 = (A0_m3 / 12.0) * (g0**2 + g1**2 + g2**2 + g_sum**2)
        total_energy += 0.5 * kappa * np.sum(I0_m3)
        
        I_faces = np.empty((np.sum(m3), 3), dtype=np.float64)
        I_faces[:, 0] = (A0_m3 / 12.0) * (2.0 * g0 + g1 + g2)
        I_faces[:, 1] = (A0_m3 / 12.0) * (g0 + 2.0 * g1 + g2)
        I_faces[:, 2] = (A0_m3 / 12.0) * (g0 + g1 + 2.0 * g2)
        
        f_faces = (kappa * I_faces)[:, :, None] * n  # Shape: (F3, 3, 3)
        np.add.at(nodal_forces, faces[m3], f_faces)

    # Case 1: Exactly 1 vertex penetrating
    m1 = (num_pos == 1)
    if np.any(m1):
        g_m1 = g[m1]
        A0_m1 = A0[m1]
        F1 = np.sum(m1)
        row_idx = np.arange(F1)
        
        idx_pos = np.argmax(pos[m1], axis=1)
        idx_j = (idx_pos + 1) % 3
        idx_k = (idx_pos + 2) % 3
        
        gi = g_m1[row_idx, idx_pos]
        gj = g_m1[row_idx, idx_j]
        gk = g_m1[row_idx, idx_k]
        
        denom_j = gi - gj
        denom_k = gi - gk
        sj = gi / denom_j
        sk = gi / denom_k
        
        I0_m1 = (A0_m1 / 6.0) * (gi**4) / (denom_j * denom_k)
        total_energy += 0.5 * kappa * np.sum(I0_m1)
        
        factor = (A0_m1 / 12.0) * gi
        Ii = factor * sj * sk * (4.0 - sj - sk)
        Ij = factor * (sj**2) * sk
        Ik = factor * sj * (sk**2)
        
        I_faces = np.empty((F1, 3), dtype=np.float64)
        I_faces[row_idx, idx_pos] = Ii
        I_faces[row_idx, idx_j] = Ij
        I_faces[row_idx, idx_k] = Ik
        
        f_faces = (kappa * I_faces)[:, :, None] * n
        np.add.at(nodal_forces, faces[m1], f_faces)

    # S8 m2: positive-coefficient rational integral and analytic derivatives.
    # Avoid full-minus-outside cancellation for shallow penetration.
    # a,b are positive gaps; c is the nonpenetrating gap magnitude.
    m2 = (num_pos == 2)
    if np.any(m2):
        g_m2 = g[m2]
        A0_m2 = A0[m2]
        F2 = np.sum(m2)
        row_idx = np.arange(F2)
        idx_neg = np.argmin(pos[m2], axis=1)
        idx_i = (idx_neg + 1) % 3
        idx_j = (idx_neg + 2) % 3
        gi = g_m2[row_idx, idx_i]
        gj = g_m2[row_idx, idx_j]
        hk = -g_m2[row_idx, idx_neg]
        scale = np.maximum(np.maximum(gi, gj), hk)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError('S8 m2 requires finite positive penetration scale')
        a, b, c = gi / scale, gj / scale, hk / scale
        ac, bc = a + c, b + c
        denominator = ac * bc
        numerator = a*b*(a*a + a*b + b*b) + c*(a+b)*(a*a+b*b)
        total_energy += np.sum((kappa*A0_m2/12.0)*scale**2*numerator/denominator)
        da = (a*a*b*(2*a+b) + 2*c*a*(a+b)**2 + c*c*(3*a*a+2*a*b+b*b))/(ac*ac*bc)
        db = (b*b*a*(2*b+a) + 2*c*b*(a+b)**2 + c*c*(3*b*b+2*a*b+a*a))/(bc*bc*ac)
        dk = (a*a*b*b*(a+b) + 2*c*a*b*(a*a+a*b+b*b) + c*c*(a+b)*(a*a+b*b))/(denominator*denominator)
        factor = kappa*A0_m2*scale/12.0
        f_scalar = np.empty((F2, 3), dtype=np.float64)
        f_scalar[row_idx, idx_i] = factor*da
        f_scalar[row_idx, idx_j] = factor*db
        f_scalar[row_idx, idx_neg] = factor*dk
        np.add.at(nodal_forces, faces[m2], f_scalar[:, :, None]*n)

    return nodal_forces, float(total_energy)
