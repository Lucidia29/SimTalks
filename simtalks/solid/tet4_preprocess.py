"""Blocked reference Tet4 geometry and exact row-lumped element spectra.

This changes preprocessing execution only. It does not supply a global
nonlinear/contact tangent stability certificate.
"""
import numpy as np


def tet4_geometry(vertices):
    """Same orientation-agnostic geometry and degeneracy threshold as FemSolid."""
    xe = np.asarray(vertices, dtype=np.float64)
    J = (xe[:, 1:] - xe[:, :1]).swapaxes(1, 2)
    determinant = np.linalg.det(J)
    scale = np.max(np.abs(J), axis=(1, 2))
    scale = np.where(scale == 0, 1., scale)
    if np.any(~np.isfinite(determinant)) or np.any(np.abs(determinant) <= 1e-12*scale**3):
        raise ValueError("degenerate Tet4 (duplicate / coplanar nodes)")
    inverse = np.linalg.inv(J)
    gradient = np.empty((len(xe), 4, 3), dtype=np.float64)
    gradient[:, 1:] = inverse
    gradient[:, 0] = -(inverse[:, 0] + inverse[:, 1] + inverse[:, 2])
    return gradient, np.abs(determinant)/6.


def element_critical_dt(gradient, volume, lam, mu, rho):
    """Batched counterpart of the original 12x12 element spectral calculation.

    Inputs are validated internal element data; this is not a public material
    or mesh validation API. Negative lambda is supported when bulk/shear >0.
    """
    g = np.asarray(gradient, dtype=np.float64)
    v = np.asarray(volume, dtype=np.float64)
    lam, mu, rho = np.broadcast_arrays(np.asarray(lam, dtype=np.float64),
                                      np.asarray(mu, dtype=np.float64),
                                      np.asarray(rho, dtype=np.float64), v)[:3]
    blocks = (lam[:, None, None, None, None]*np.einsum("eai,ebj->eaibj", g, g)
              + mu[:, None, None, None, None]*np.einsum("eaj,ebi->eaibj", g, g)
              + mu[:, None, None, None, None]*np.einsum("eak,ebk,ij->eaibj", g, g, np.eye(3)))
    stiffness = (v[:, None, None, None, None]*blocks).reshape(-1, 12, 12)
    maximum = np.linalg.eigvalsh(stiffness)[:, -1]
    omega2 = maximum/(rho*v/4.)
    result = np.full(len(g), np.inf)
    positive = omega2 > 0.
    result[positive] = 2./np.sqrt(omega2[positive])
    return result


def prepare_tet4_reference(nodes, elements, lam, mu, rho, *, block_size=4096):
    """Return full reference gradient/volume arrays and minimum element dt.

    Only 3x3 geometry and 12x12 spectral temporaries are blocked. Full gradient
    and volume outputs remain owned by the caller, as in the original path.
    """
    if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, (int, np.integer)) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    n = len(elements)
    gradient = np.empty((n, 4, 3), dtype=np.float64)
    volume = np.empty(n, dtype=np.float64)
    dt = np.inf
    for start in range(0, n, block_size):
        sl = slice(start, min(start+block_size, n))
        g, v = tet4_geometry(nodes[elements[sl]])
        gradient[sl], volume[sl] = g, v
        dt = min(dt, float(np.min(element_critical_dt(g, v, lam[sl], mu[sl], rho[sl]))))
    return gradient, volume, float(dt)
