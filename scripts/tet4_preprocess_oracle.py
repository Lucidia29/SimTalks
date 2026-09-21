import numpy as np


def tet4_linear_elastic_reference(
    X: np.ndarray, E: float, nu: float, rho: float
) -> dict:
  """Independent NumPy reference for a straight Tet4 linear elastic element.

  Solves shape function gradients via affine inversion [1, X] P = I, supporting
  arbitrary node orientation, auxetic negative lambda (-1 < nu < 0), and
  node-major xyz ordering.
  """
  X = np.asarray(X, dtype=np.float64)
  if X.shape != (4, 3):
    raise ValueError("X must have shape (4, 3)")
  if E <= 0.0 or rho <= 0.0:
    raise ValueError("E and rho must be strictly positive")
  if not (-1.0 < nu < 0.5):
    raise ValueError("nu must lie in (-1.0, 0.5)")

  # 1. Affine shape coefficient solve
  A = np.column_stack([np.ones(4, dtype=np.float64), X])
  det_A = float(np.linalg.det(A))
  if np.isclose(det_A, 0.0, atol=1e-15):
    raise ValueError("Degenerate tetrahedron: coplanar vertices")

  # Orientation-independent positive volume
  volume = abs(det_A) / 6.0

  # P = inv(A); grad_N[i, :] = [b_i, c_i, d_i] = P[1:4, i]
  P = np.linalg.inv(A)
  grad_N = P[1:4, :].T  # Shape (4, 3)

  # 2. Isotropic Constitutive Matrix C (6x6) supporting negative lambda
  mu = E / (2.0 * (1.0 + nu))
  lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
  C = np.zeros((6, 6), dtype=np.float64)
  C[0:3, 0:3] = lam
  np.fill_diagonal(C[0:3, 0:3], lam + 2.0 * mu)
  C[3, 3] = mu
  C[4, 4] = mu
  C[5, 5] = mu

  # 3. Strain-displacement matrix B (6x12) in node-major xyz order
  # eps = [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx]^T
  B = np.zeros((6, 12), dtype=np.float64)
  for i in range(4):
    bx, by, bz = grad_N[i, 0], grad_N[i, 1], grad_N[i, 2]
    c = 3 * i
    B[0, c + 0] = bx
    B[1, c + 1] = by
    B[2, c + 2] = bz
    B[3, c + 0] = by
    B[3, c + 1] = bx  # gamma_xy
    B[4, c + 1] = bz
    B[4, c + 2] = by  # gamma_yz
    B[5, c + 0] = bz
    B[5, c + 2] = bx  # gamma_zx

  # 4. Consistent stiffness matrix K (12x12)
  K = volume * (B.T @ C @ B)
  K = 0.5 * (K + K.T)

  # 5. Local critical central difference time step
  m_node = rho * volume / 4.0
  eigvals = np.linalg.eigvalsh(K)
  max_eig_K = float(eigvals[-1])
  omega_max = np.sqrt(max_eig_K / m_node)
  dt = float(2.0 / omega_max)

  return {
      "grad_N": grad_N,
      "volume": volume,
      "K": K,
      "dt": dt,
      "C": C,
      "B": B,
      "eigvals": eigvals,
  }
