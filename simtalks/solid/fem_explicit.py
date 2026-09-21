"""Explicit-dynamics FEM: Tet4 linear elasticity, lumped mass, central diff.

Standalone solver (does NOT depend on DEMSolver) for stream D milestone F0.
Independent clean-room implementation from public textbook theory:

  - Tet4 (4-node linear tetrahedron): linear shape functions => constant
    strain-displacement operator B (the gradients grad_N_a are constant
    over the element), precomputed once. Hughes, *The Finite Element
    Method* (1987); Zienkiewicz & Taylor; Cook et al., *Concepts and
    Applications of Finite Element Analysis*.
    # provenance: see register #33 (pending coord. with mainline A)
  - Isotropic linear elasticity (Hooke), tensor form (NOT Voigt):
        sigma = lam*tr(eps)*I + 2*mu*eps,
        mu = E/(2(1+nu)),  lam = E*nu/((1+nu)(1-2nu)).
    # provenance: see register #34
  - Lumped (diagonal) mass, equal split rho*V_e/4 to the 4 element nodes.
    Hughes (1987) ch.7; Belytschko et al., *Nonlinear Finite Elements*
    ch.6.  # provenance: see register #35
  - Central-difference (leapfrog) explicit integration with CFL bound.
    Belytschko ch.6; Hughes ch.9; Courant-Friedrichs-Lewy.
    # provenance: see register #36

Internal force, tensor form (avoids the Voigt engineering-shear factor-2
pitfall and keeps the path continuous for reverse-mode autodiff):

    eps  = sym( sum_b u_b (x) grad_N_b ),   u_b = x_b - X_b
    sigma = lam*tr(eps)*I + 2*mu*eps
    f_a  = V_e * (sigma . grad_N_a)          # nodal force vec3, a=0..3

Semi-discrete equation  M ddx + f_int(x) = f_ext  with diagonal M, then

    a^n       = m_inv * (f_ext - f_int(x^n) - c*v^{n-1/2})
    v^{n+1/2} = v^{n-1/2} + dt*a^n
    x^{n+1}   = x^n + dt*v^{n+1/2}

Assembly is atomic-free and bitwise-deterministic, mirroring the repo's
per-X gather convention (ThermalField #24, MeshReactionProbe): a per-
element kernel writes the 4 element nodal forces, then a per-node kernel
gathers them through a CSR node->element incidence table in a fixed
ascending order.  No atomics anywhere => determinism moat preserved and
the path stays reverse-mode-autodiff sane (G-1/G-3/G-4/G-6).

G-contract:
  G-1  grad_N / V_e / m_inv / incidence are one-shot host precompute;
       step() is pure device launches; energies/displacements are small
       diagnostic readbacks meant for analysis code, not the hot loop.
  G-3  read-old-write-new: the force kernels read x^n; the integrator
       reads (x^n, v^{n-1/2}, f_int) and writes fresh x/v buffers that are
       then swapped (double-buffered x and v).
  G-4  sigma = C:eps is C-infinity continuous (no yield surface; plastic
       extensions, when added, must be flagged).
  G-6  m_inv = 1/m is precomputed; the hot loop only multiplies.

Scope v1 (documented limits):
  - isotropic linear elastic material only; ``small_strain`` kinematics remains
    the default.  The opt-in ``corotational`` path supports large proper rigid
    rotation with small elastic strain, but not finite-strain material response.
  - Tet4 only (no Tet10 / hex / reduced integration). Tet4 is known to be
    overly stiff in bending (shear locking); bending V&V must use mesh
    convergence, not a single coarse mesh vs Euler-Bernoulli (see F0 spec
    section 5.2 — the F0 dynamic anchor is the locking-free axial wave).
  - explicit only; no implicit/static linear solve. Quasi-static problems
    are reached by damped relaxation (global_damping).
  - isotropic linear material can be homogeneous scalars or per-element
    E/nu/rho arrays. Nonlinearity and failure are future work.
  - boundary conditions v1: fixed (Dirichlet-zero) nodes and prescribed-
    velocity (driven) nodes, plus external nodal forces.
"""

import math
import time

import numpy as np
import warp as wp


KINEMATICS_SMALL_STRAIN = 0
KINEMATICS_COROTATIONAL = 1
KINEMATICS_MODES = {
    "small_strain": KINEMATICS_SMALL_STRAIN,
    "corotational": KINEMATICS_COROTATIONAL,
}
MASS_PRECISION_MODES = ("float32", "float64")
COROTATIONAL_JACOBIAN_MIN = 1.0e-5
COROTATIONAL_POLAR_TOLERANCE = 1.0e-10


class DropSampleContext:
    """Ephemeral access to the contact response for one sampled state."""

    __slots__ = ("_step_index", "_contact", "_active")

    def __init__(self, step_index, contact):
        self._step_index = int(step_index)
        self._contact = contact
        self._active = True

    @property
    def step_index(self):
        return self._step_index

    def contact_for_step(self, expected_step_index):
        """Return contact only for the matching, still-active sample step."""

        if not self._active:
            raise RuntimeError("drop sample context has expired")
        expected = int(expected_step_index)
        if expected != self._step_index:
            raise RuntimeError(
                "drop sample context step mismatch: "
                f"expected {expected}, actual {self._step_index}")
        return self._contact

    def _invalidate(self):
        self._active = False
        self._contact = None


class CorotationalJacobianError(RuntimeError):
    """Raised before an invalid corotational state is evaluated or committed."""

    def __init__(self, *, element_id, jacobian, stage, threshold):
        self.element_id = int(element_id)
        self.jacobian = float(jacobian)
        self.stage = str(stage)
        self.threshold = float(threshold)
        super().__init__(
            "corotational deformation Jacobian failed at "
            f"{self.stage}: element={self.element_id}, "
            f"det(F)={self.jacobian:.9g}, required>={self.threshold:.9g}"
        )


# --------------------------------------------------------------------------
# Warp kernels (fp32, matching the DEM/thermal core; the numpy golden
# standard runs fp64 — see scripts/fem_ref.py).
# --------------------------------------------------------------------------

class CorotationalPolarError(RuntimeError):
    """A positive-J state whose computed proper polar factor failed validation."""
    def __init__(self, *, element_id, jacobian, stage, residual):
        self.element_id = int(element_id)
        self.jacobian = float(jacobian)
        self.stage = str(stage)
        self.residual = float(residual)
        self.threshold = COROTATIONAL_POLAR_TOLERANCE
        self.reason = "polar"
        super().__init__(
            f"corotational polar decomposition failed at {self.stage}: "
            f"element={self.element_id}, det(F)={self.jacobian:.9g}, "
            f"polar_residual={self.residual:.9g}, required<={self.threshold:.9g}")


@wp.func
def _identity33():
    return wp.mat33(1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0)


@wp.func
def _element_displacement_gradient(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    e: int,
):
    n0 = conn[e, 0]
    u0 = u[n0]
    H = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for b in range(4):
        nb = conn[e, b]
        ub64 = u[nb] - u0
        ub = wp.vec3(
            wp.float32(ub64[0]),
            wp.float32(ub64[1]),
            wp.float32(ub64[2]),
        )
        H += wp.outer(ub, grad_N[e, b])
    return H


@wp.func
def _proper_polar_rotation(F: wp.mat33):
    # Newton polar iteration is accurate for the explicitly supported regime:
    # positive-J, well-conditioned F with small elastic stretch. Starting from
    # F preserves proper handedness and avoids fp32 SVD basis noise when the
    # three singular values cluster near one.
    rotation = F
    for _ in range(6):
        rotation = 0.5 * (
            rotation + wp.transpose(wp.inverse(rotation)))
    return rotation


@wp.kernel
def _element_internal_force(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    fe: wp.array2d(dtype=wp.vec3),
):
    """K1: per-element nodal internal force fe[e, a] = V_e * (sigma . grad_N_a).

    Constant-strain Tet4: eps and sigma are uniform over the element, so
    the four nodal forces follow from one stress evaluation."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    H = _element_displacement_gradient(u, conn, grad_N, e)
    eps = 0.5 * (H + wp.transpose(H))
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _identity33() + 2.0 * mu * eps
    ve = vol[e]
    for a in range(4):
        fe[e, a] = ve * (sig * grad_N[e, a])



@wp.func
def _identity33d():
    return wp.mat33d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0),
                     wp.float64(0.0), wp.float64(1.0), wp.float64(0.0),
                     wp.float64(0.0), wp.float64(0.0), wp.float64(1.0))


@wp.func
def _corotational_deformation_gradient(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    e: int,
):
    # Both reference gradients and arithmetic must retain fp64. Large rotations
    # make H order one while the elastic stretch can be only 1e-3 or smaller.
    H = wp.mat33d(wp.float64(0.0))
    u0 = u[conn[e, 0]]
    for b in range(4):
        H = H + wp.outer(u[conn[e, b]] - u0, grad_N[e, b])
    return _identity33d() + H


@wp.func
def _proper_polar_rotation64(F: wp.mat33d):
    # Same six Newton iterations and small-elastic-stretch scope as the
    # established fp32 polar routine; this is not a finite-strain extension.
    rotation = F
    for _ in range(6):
        rotation = wp.float64(0.5) * (
            rotation + wp.transpose(wp.inverse(rotation)))
    return rotation


@wp.func
def _polar_residual64(F: wp.mat33d, rotation: wp.mat33d):
    # A numerical qualification of the candidate, not a material strain limit.
    # Scale F before products/norms: squaring large finite entries can overflow.
    scale = wp.float64(0.0)
    for i in range(3):
        for j in range(3):
            if not wp.isfinite(F[i, j]) or not wp.isfinite(rotation[i, j]):
                return wp.float64(wp.inf)
            scale = wp.max(scale, wp.abs(F[i, j]))
    if scale <= wp.float64(0.0):
        return wp.float64(wp.inf)
    orth = wp.transpose(rotation) * rotation - _identity33d()
    det_r = wp.determinant(rotation)
    orth_error = wp.sqrt(wp.ddot(orth, orth))
    if not wp.isfinite(orth_error) or not wp.isfinite(det_r) or det_r <= wp.float64(0.0):
        return wp.float64(wp.inf)
    scaled_f = F / scale
    raw_u = wp.transpose(rotation) * scaled_f
    scaled_u = wp.float64(0.5) * (raw_u + wp.transpose(raw_u))
    # Symmetry and reconstruction alone admit a 180-degree wrong factor with
    # two negative stretches. Require the unique positive-definite right stretch.
    minor2 = scaled_u[0, 0] * scaled_u[1, 1] - scaled_u[0, 1] * scaled_u[0, 1]
    det_u = wp.determinant(scaled_u)
    if (not wp.isfinite(det_u) or not wp.isfinite(minor2)
            or scaled_u[0, 0] <= wp.float64(0.0)
            or minor2 <= wp.float64(0.0) or det_u <= wp.float64(0.0)):
        return wp.float64(wp.inf)
    norm_f = wp.sqrt(wp.ddot(scaled_f, scaled_f))
    skew = wp.float64(0.5) * (raw_u - wp.transpose(raw_u))
    reconstruction = scaled_f - rotation * scaled_u
    sym_error = wp.sqrt(wp.ddot(skew, skew)) / norm_f
    rec_error = wp.sqrt(wp.ddot(reconstruction, reconstruction)) / norm_f
    if not wp.isfinite(sym_error) or not wp.isfinite(rec_error):
        return wp.float64(wp.inf)
    return wp.max(wp.max(orth_error, wp.abs(det_r - wp.float64(1.0))),
                  wp.max(sym_error, rec_error))


@wp.kernel
def _elem_corotational_strain_energy(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    kinematics_mode: int,
    pe: wp.array(dtype=float),
):
    # Public caller validates J before this diagnostic kernel is launched.
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    rotation = _proper_polar_rotation64(F)
    eps = wp.float64(0.5) * (
        wp.transpose(rotation) * F + wp.transpose(F) * rotation) - _identity33d()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    stress = wp.float64(lam_elem[e]) * tr * _identity33d() + wp.float64(2.0) * wp.float64(mu_elem[e]) * eps
    pe[e] = wp.float32(wp.float64(0.5) * wp.ddot(stress, eps) * wp.float64(vol[e]))


@wp.kernel
def _element_corotational_stress(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    kinematics_mode: int,
    out_sig: wp.array(dtype=wp.mat33),
):
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    rotation = _proper_polar_rotation64(F)
    stretch = wp.float64(0.5) * (
        wp.transpose(rotation) * F + wp.transpose(F) * rotation)
    eps = stretch - _identity33d()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    stress = wp.float64(lam_elem[e]) * tr * _identity33d() + wp.float64(2.0) * wp.float64(mu_elem[e]) * eps
    cauchy = rotation * (stress * stretch) * wp.transpose(rotation) / wp.determinant(F)
    cauchy = wp.float64(0.5) * (cauchy + wp.transpose(cauchy))
    out_sig[e] = wp.mat33(
        wp.float32(cauchy[0, 0]), wp.float32(cauchy[0, 1]), wp.float32(cauchy[0, 2]),
        wp.float32(cauchy[1, 0]), wp.float32(cauchy[1, 1]), wp.float32(cauchy[1, 2]),
        wp.float32(cauchy[2, 0]), wp.float32(cauchy[2, 1]), wp.float32(cauchy[2, 2]))


@wp.kernel
def _element_corotational_internal_force(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    jacobian_min: wp.float64,
    polar_tolerance: wp.float64,
    failed_element: wp.array(dtype=wp.int32),
    jacobian_out: wp.array2d(dtype=float),
    polar_residual_out: wp.array2d(dtype=wp.float64),
    runtime_minimum_jacobian: wp.array(dtype=float),
    fe: wp.array2d(dtype=wp.vec3),
):
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    jacobian = wp.determinant(F)
    jacobian_out[0, e] = wp.float32(jacobian)
    if wp.isfinite(jacobian):
        wp.atomic_min(runtime_minimum_jacobian, 0, wp.float32(jacobian))
    valid = wp.isfinite(jacobian) and jacobian >= jacobian_min
    for i in range(3):
        for j in range(3):
            valid = valid and wp.isfinite(F[i, j])
    polar_residual_out[0, e] = wp.float64(-1.0)
    if not valid:
        wp.atomic_min(failed_element, 0, e)
        for a in range(4):
            fe[e, a] = wp.vec3(0.0, 0.0, 0.0)
        return

    rotation = _proper_polar_rotation64(F)
    residual = _polar_residual64(F, rotation)
    polar_residual_out[0, e] = residual
    if residual > polar_tolerance:
        wp.atomic_min(failed_element, 0, e)
        for a in range(4):
            fe[e, a] = wp.vec3(0.0, 0.0, 0.0)
        return
    stretch = wp.float64(0.5) * (
        wp.transpose(rotation) * F + wp.transpose(F) * rotation)
    eps = stretch - _identity33d()
    lam = wp.float64(lam_elem[e])
    mu = wp.float64(mu_elem[e])
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    stress = lam * tr * _identity33d() + wp.float64(2.0) * mu * eps
    first_piola = rotation * stress
    ve = wp.float64(vol[e])
    for a in range(4):
        force = ve * (first_piola * grad_N[e, a])
        fe[e, a] = wp.vec3(wp.float32(force[0]), wp.float32(force[1]), wp.float32(force[2]))


@wp.kernel
def _monitor_deformation_jacobian(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3d),
    jacobian_min: wp.float64,
    polar_tolerance: wp.float64,
    stage_index: int,
    failed_element: wp.array(dtype=wp.int32),
    jacobian_out: wp.array2d(dtype=float),
    polar_residual_out: wp.array2d(dtype=wp.float64),
    runtime_minimum_jacobian: wp.array(dtype=float),
):
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad_N, e)
    jacobian = wp.determinant(F)
    jacobian_out[stage_index, e] = wp.float32(jacobian)
    if wp.isfinite(jacobian):
        wp.atomic_min(runtime_minimum_jacobian, 0, wp.float32(jacobian))
    valid = wp.isfinite(jacobian) and jacobian >= jacobian_min
    for i in range(3):
        for j in range(3):
            valid = valid and wp.isfinite(F[i, j])
    polar_residual_out[stage_index, e] = wp.float64(-1.0)
    if not valid:
        wp.atomic_min(failed_element, stage_index, e)
        return
    residual = _polar_residual64(F, _proper_polar_rotation64(F))
    polar_residual_out[stage_index, e] = residual
    if residual > polar_tolerance:
        wp.atomic_min(failed_element, stage_index, e)


@wp.kernel
def _gather_node_force(
    ne_ptr: wp.array(dtype=wp.int32),
    ne_elem: wp.array(dtype=wp.int32),
    ne_local: wp.array(dtype=wp.int32),
    fe: wp.array2d(dtype=wp.vec3),
    f_int: wp.array(dtype=wp.vec3),
):
    """K2: per-node atomic-free gather of element nodal forces.

    Node i sums the contributions fe[e, a] of every (element e, local node
    a) incident on it, in a fixed ascending order fixed by the CSR table
    (ne_ptr/ne_elem/ne_local). No atomics => bitwise-deterministic."""
    i = wp.tid()
    f = wp.vec3(0.0, 0.0, 0.0)
    start = ne_ptr[i]
    end = ne_ptr[i + 1]
    for k in range(start, end):
        f = f + fe[ne_elem[k], ne_local[k]]
    f_int[i] = f


@wp.kernel
def _integrate(
    f_ext: wp.array(dtype=wp.vec3),
    f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=float),
    free_mask: wp.array(dtype=float),
    damping: float,
    dt: float,
    v: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3),
    position_offset: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3),
    u_new: wp.array(dtype=wp.vec3d),
    x_new: wp.array(dtype=wp.vec3),
):
    """K3: central-difference (leapfrog) node update, double-buffered.

    free_mask = 1 for free nodes, 0 for fixed/driven nodes. A masked node
    keeps its velocity (so fixed nodes with v=0 stay put, and driven nodes
    advect at their prescribed constant v), while its position always
    integrates x += dt*v."""
    i = wp.tid()
    fm = free_mask[i]
    a = m_inv[i] * (f_ext[i] - f_int[i] - damping * v[i])
    vn = v[i] + dt * a * fm
    delta_u = wp.vec3d(
        wp.float64(dt * vn[0]),
        wp.float64(dt * vn[1]),
        wp.float64(dt * vn[2]),
    )
    un = u[i] + delta_u
    v_new[i] = vn
    u_new[i] = un
    un32 = wp.vec3(
        wp.float32(un[0]),
        wp.float32(un[1]),
        wp.float32(un[2]),
    )
    x_new[i] = X[i] + position_offset[0] + un32


@wp.kernel
def _integrate_mass64(
    f_ext: wp.array(dtype=wp.vec3d),
    f_int: wp.array(dtype=wp.vec3),
    m_inv: wp.array(dtype=wp.float64),
    free_mask: wp.array(dtype=float),
    damping: wp.float64,
    dt: wp.float64,
    v: wp.array(dtype=wp.vec3),
    u: wp.array(dtype=wp.vec3d),
    X: wp.array(dtype=wp.vec3),
    position_offset: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3),
    u_new: wp.array(dtype=wp.vec3d),
    x_new: wp.array(dtype=wp.vec3),
):
    """Mass-consistent mixed-precision central-difference update.

    The optional ``mass_precision='float64'`` path keeps external force,
    inverse mass, damping, and the actual force-to-acceleration product in
    fp64.  Velocity and force/stress state otherwise retain the established
    fp32 ABI, so the final velocity is rounded only after the fp64 update.
    """
    i = wp.tid()
    fm = wp.float64(free_mask[i])
    vx = wp.float64(v[i][0])
    vy = wp.float64(v[i][1])
    vz = wp.float64(v[i][2])
    fx = (
        f_ext[i][0]
        - wp.float64(f_int[i][0])
        - damping * vx
    )
    fy = (
        f_ext[i][1]
        - wp.float64(f_int[i][1])
        - damping * vy
    )
    fz = (
        f_ext[i][2]
        - wp.float64(f_int[i][2])
        - damping * vz
    )
    inv_mass = m_inv[i]
    vn = wp.vec3(
        wp.float32(vx + dt * inv_mass * fx * fm),
        wp.float32(vy + dt * inv_mass * fy * fm),
        wp.float32(vz + dt * inv_mass * fz * fm),
    )
    delta_u = wp.vec3d(
        dt * wp.float64(vn[0]),
        dt * wp.float64(vn[1]),
        dt * wp.float64(vn[2]),
    )
    un = u[i] + delta_u
    v_new[i] = vn
    u_new[i] = un
    un32 = wp.vec3(
        wp.float32(un[0]),
        wp.float32(un[1]),
        wp.float32(un[2]),
    )
    x_new[i] = X[i] + position_offset[0] + un32


@wp.kernel
def _elem_strain_energy(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    vol: wp.array(dtype=float),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    kinematics_mode: int,
    pe: wp.array(dtype=float),
):
    """Diagnostic: per-element strain energy 1/2 * (sigma:eps) * V_e."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    H = _element_displacement_gradient(u, conn, grad_N, e)
    F = _identity33() + H
    eps = 0.5 * (H + wp.transpose(H))
    if kinematics_mode == KINEMATICS_COROTATIONAL:
        rotation = _proper_polar_rotation(F)
        stretch = 0.5 * (
            wp.transpose(rotation) * F + wp.transpose(F) * rotation)
        eps = stretch - _identity33()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _identity33() + 2.0 * mu * eps
    pe[e] = 0.5 * wp.ddot(sig, eps) * vol[e]


@wp.kernel
def _node_kinetic_energy(
    v: wp.array(dtype=wp.vec3),
    m_node: wp.array(dtype=float),
    ke: wp.array(dtype=float),
):
    """Diagnostic: per-node kinetic energy 1/2 * m * |v|^2."""
    i = wp.tid()
    ke[i] = 0.5 * m_node[i] * wp.dot(v[i], v[i])


@wp.kernel
def _node_kinetic_energy_mass64(
    v: wp.array(dtype=wp.vec3),
    m_node: wp.array(dtype=wp.float64),
    ke: wp.array(dtype=wp.float64),
):
    """Per-node kinetic energy with fp64 mass and accumulation terms."""
    i = wp.tid()
    vx = wp.float64(v[i][0])
    vy = wp.float64(v[i][1])
    vz = wp.float64(v[i][2])
    ke[i] = wp.float64(0.5) * m_node[i] * (
        vx * vx + vy * vy + vz * vz
    )


@wp.kernel
def _element_stress(
    u: wp.array(dtype=wp.vec3d),
    conn: wp.array2d(dtype=wp.int32),
    grad_N: wp.array2d(dtype=wp.vec3),
    lam_elem: wp.array(dtype=float),
    mu_elem: wp.array(dtype=float),
    kinematics_mode: int,
    out_sig: wp.array(dtype=wp.mat33),
):
    """Diagnostic: per-element Cauchy stress tensor (patch test, section 5.1)."""
    e = wp.tid()
    lam = lam_elem[e]
    mu = mu_elem[e]
    H = _element_displacement_gradient(u, conn, grad_N, e)
    F = _identity33() + H
    eps = 0.5 * (H + wp.transpose(H))
    rotation = _identity33()
    stretch = _identity33()
    if kinematics_mode == KINEMATICS_COROTATIONAL:
        rotation = _proper_polar_rotation(F)
        stretch = 0.5 * (
            wp.transpose(rotation) * F + wp.transpose(F) * rotation)
        eps = stretch - _identity33()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    sig = lam * tr * _identity33() + 2.0 * mu * eps
    if kinematics_mode == KINEMATICS_COROTATIONAL:
        jacobian = wp.max(wp.determinant(F), 1.0e-8)
        cauchy = (rotation * (sig * stretch)) * wp.transpose(rotation) / jacobian
        out_sig[e] = 0.5 * (cauchy + wp.transpose(cauchy))
    else:
        out_sig[e] = sig


# --------------------------------------------------------------------------
# Host-side Tet4 geometry helpers (one-shot precompute, fp64).
# --------------------------------------------------------------------------

def _tet_grad_volume(Xe):
    """Constant shape-function gradients and (positive) volume of a Tet4.

    Xe: (4,3) reference node coords. Returns (grad_N (4,3), V>0).

    Barycentric map x = X0 + Je @ xi with Je = [X1-X0, X2-X0, X3-X0]
    (columns); xi = Je^{-1}(x-X0) so grad(xi_k) = row k of Je^{-1}. The
    linear shape functions are N0 = 1-xi1-xi2-xi3, N_k = xi_k, hence
    grad_N_k = row k of Je^{-1} and grad_N_0 = -(sum). The gradient is the
    true physical gradient and is correct regardless of element orientation;
    the integration measure uses the positive volume |det(Je)|/6."""
    Je = np.column_stack([Xe[1] - Xe[0], Xe[2] - Xe[0], Xe[3] - Xe[0]])
    detJ = np.linalg.det(Je)
    vol = abs(detJ) / 6.0
    # Reject degenerate tets here (duplicate/coplanar nodes give a singular
    # Je) so the caller sees one consistent ValueError instead of a leaked
    # numpy LinAlgError.
    scale = float(np.max(np.abs(Je))) or 1.0
    if not np.isfinite(detJ) or abs(detJ) <= 1e-12 * scale ** 3:
        raise ValueError("degenerate Tet4 (duplicate / coplanar nodes)")
    Jinv = np.linalg.inv(Je)
    g = Jinv                       # rows: grad(xi1), grad(xi2), grad(xi3)
    grad = np.empty((4, 3), dtype=np.float64)
    grad[1] = g[0]
    grad[2] = g[1]
    grad[3] = g[2]
    grad[0] = -(g[0] + g[1] + g[2])
    return grad, vol


def _element_critical_dt(grad, vol, lam, mu, rho):
    """Exact central-difference stability bound for one Tet4 element.

    dt_crit,e = 2 / omega_max,e with omega_max,e^2 = lambda_max(M_e^{-1} K_e).
    With lumped mass M_e = (rho*V_e/4) I_12 this is lambda_max(K_e)/(rho*V_e/4).
    The global bound is min_e dt_crit,e (Fried's theorem: the assembled
    omega_max never exceeds the largest element omega_max). This is the real
    CFL limit — the cheap min-altitude/c_d heuristic over-estimates it by
    ~20% on a regular tet, which is why a naive 0.9 safety blows up."""
    Ke = np.zeros((12, 12), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(4):
        ga = grad[a]
        for b in range(4):
            gb = grad[b]
            block = vol * (lam * np.outer(ga, gb)
                           + mu * np.outer(gb, ga)
                           + mu * float(np.dot(ga, gb)) * eye)
            Ke[3 * a:3 * a + 3, 3 * b:3 * b + 3] = block
    lam_max = float(np.linalg.eigvalsh(Ke)[-1])   # K_e symmetric PSD
    m = rho * vol / 4.0
    omega2 = lam_max / m
    if omega2 <= 0.0:
        return np.inf
    return 2.0 / np.sqrt(omega2)


def _element_material_field(value, n_elem, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(n_elem, float(arr), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.float64)
        if arr.size == 1:
            arr = np.full(n_elem, float(arr[0]), dtype=np.float64)
        elif arr.size != n_elem:
            raise ValueError(f"{name} must be a scalar or ({n_elem},) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _vec3_host(value, *, name):
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a vec3")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit_host(value, *, name):
    arr = _vec3_host(value, name=name)
    n = float(np.linalg.norm(arr))
    if n <= 0.0:
        raise ValueError(f"{name} must be nonzero")
    return arr / n


def impact_speed_from_height(height_m, gravity=9.81):
    h = float(height_m)
    g = float(gravity)
    if h < 0.0:
        raise ValueError("height_m must be >= 0")
    if g <= 0.0:
        raise ValueError("gravity must be positive")
    return math.sqrt(2.0 * g * h)


def von_mises_from_stress(stress):
    """Return von Mises equivalent stress for ``(..., 3, 3)`` tensors."""
    sig = np.asarray(stress, dtype=np.float64)
    if sig.shape[-2:] != (3, 3):
        raise ValueError("stress must end with shape (3, 3)")
    tr = np.trace(sig, axis1=-2, axis2=-1) / 3.0
    dev = sig - tr[..., None, None] * np.eye(3)
    return np.sqrt(1.5 * np.sum(dev * dev, axis=(-2, -1)))


def rigid_plane_contact_response(
    positions,
    velocities,
    *,
    point=(0.0, 0.0, 0.0),
    normal=(0.0, 0.0, 1.0),
    stiffness=1.0e6,
    damping=0.0,
    friction=0.0,
    friction_regularization_mps=1.0e-3,
    node_indices=None,
):
    """Assemble host-side nodal penalty contact forces against a rigid plane.

    ``node_indices`` restricts detection to an explicit slave-node set.
    ``stiffness`` may be a scalar, one value per model node, or one value per
    selected slave node.  The latter two forms support mesh-derived nodal
    penalty fields without applying contact to unrelated exterior surfaces.
    """
    c = float(damping)
    mu = float(friction)
    reg = float(friction_regularization_mps)
    if c < 0.0:
        raise ValueError("contact damping must be >= 0")
    if mu < 0.0:
        raise ValueError("contact friction must be >= 0")
    if reg <= 0.0:
        raise ValueError("friction_regularization_mps must be positive")

    x = np.asarray(positions, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    if x.shape != v.shape or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("positions and velocities must both be (n, 3)")
    if node_indices is None:
        selected = np.arange(len(x), dtype=np.int64)
    else:
        selected = np.asarray(node_indices, dtype=np.int64)
        if selected.ndim != 1 or selected.size == 0:
            raise ValueError("node_indices must be a non-empty 1D array")
        if selected.min() < 0 or selected.max() >= len(x):
            raise ValueError("node_indices out of range")
        if len(np.unique(selected)) != len(selected):
            raise ValueError("node_indices must be unique")

    stiffness_array = np.asarray(stiffness, dtype=np.float64)
    if stiffness_array.ndim == 0:
        selected_stiffness = np.full(
            len(selected), float(stiffness_array), dtype=np.float64)
    elif stiffness_array.shape == (len(x),):
        selected_stiffness = stiffness_array[selected]
    elif stiffness_array.shape == (len(selected),):
        selected_stiffness = stiffness_array
    else:
        raise ValueError(
            "stiffness must be scalar, (n_node,), or (n_selected,)")
    if (not np.all(np.isfinite(selected_stiffness))
            or np.any(selected_stiffness <= 0.0)):
        raise ValueError("contact stiffness must be positive and finite")

    n = _unit_host(normal, name="normal")
    p0 = _vec3_host(point, name="point")
    x_selected = x[selected]
    v_selected = v[selected]
    signed = (x_selected - p0) @ n
    active = signed < 0.0
    forces = np.zeros_like(x)
    if not np.any(active):
        return {
            "forces": forces,
            "total_force": np.zeros(3, dtype=np.float64),
            "max_penetration": 0.0,
            "active_nodes": 0,
            "active_node_indices": np.empty(0, dtype=np.int64),
            "spring_energy": 0.0,
        }

    penetration = -signed[active]
    active_indices = selected[active]
    active_stiffness = selected_stiffness[active]
    active_velocity = v_selected[active]
    vn = active_velocity @ n
    fn = active_stiffness * penetration
    approaching = vn < 0.0
    fn[approaching] += -c * vn[approaching]
    fn = np.maximum(fn, 0.0)
    f = fn[:, None] * n[None, :]

    if mu > 0.0:
        vt = active_velocity - vn[:, None] * n[None, :]
        vt_norm = np.linalg.norm(vt, axis=1)
        denom = np.sqrt(vt_norm * vt_norm + reg ** 2)
        f += -mu * fn[:, None] * (vt / denom[:, None])

    forces[active_indices] = f
    return {
        "forces": forces,
        "total_force": np.sum(forces, axis=0),
        "max_penetration": float(np.max(penetration)),
        "active_nodes": int(np.count_nonzero(active)),
        "active_node_indices": active_indices.copy(),
        "spring_energy": float(
        0.5 * np.sum(active_stiffness * penetration * penetration)),
    }


_TRIANGLE_DEGREE2_BARYCENTRIC = np.asarray([
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
], dtype=np.float64)

_TRIANGLE_DEGREE5_BARYCENTRIC = np.asarray([
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.059715871789770, 0.470142064105115, 0.470142064105115),
    (0.470142064105115, 0.059715871789770, 0.470142064105115),
    (0.470142064105115, 0.470142064105115, 0.059715871789770),
    (0.797426985353087, 0.101286507323456, 0.101286507323456),
    (0.101286507323456, 0.797426985353087, 0.101286507323456),
    (0.101286507323456, 0.101286507323456, 0.797426985353087),
], dtype=np.float64)

_TRIANGLE_DEGREE5_WEIGHTS = np.asarray([
    0.225000000000000,
    0.132394152788506,
    0.132394152788506,
    0.132394152788506,
    0.125939180544827,
    0.125939180544827,
    0.125939180544827,
], dtype=np.float64)


def triangle_degree5_rule():
    """Return the frozen seven-point Dunavant rule on a triangle.

    The weights sum to one, so callers multiply them by physical triangle
    area. Copies are returned to keep the source constants immutable.
    """

    return (
        _TRIANGLE_DEGREE5_BARYCENTRIC.copy(),
        _TRIANGLE_DEGREE5_WEIGHTS.copy(),
    )


def _clip_active_triangle_barycentric(nodal_gap):
    """Clip the unit barycentric triangle by the strict half-space gap < 0."""

    gap = np.asarray(nodal_gap, dtype=np.float64)
    if gap.shape != (3,) or not np.all(np.isfinite(gap)):
        raise ValueError("nodal_gap must be a finite length-three vector")
    vertices = [
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 1.0, 0.0), dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
    ]

    clipped = []
    previous = vertices[-1]
    previous_gap = float(previous @ gap)
    previous_inside = previous_gap < 0.0
    for current in vertices:
        current_gap = float(current @ gap)
        current_inside = current_gap < 0.0
        if previous_inside != current_inside:
            denominator = previous_gap - current_gap
            if denominator == 0.0:
                raise RuntimeError("active-triangle clipping has zero denominator")
            fraction = previous_gap / denominator
            intersection = previous + fraction * (current - previous)
            intersection /= np.sum(intersection)
            clipped.append(intersection)
        if current_inside:
            clipped.append(current.copy())
        previous = current
        previous_gap = current_gap
        previous_inside = current_inside

    if len(clipped) < 3:
        return np.empty((0, 3), dtype=np.float64)
    cleaned = []
    for vertex in clipped:
        if not cleaned or not np.array_equal(vertex, cleaned[-1]):
            cleaned.append(vertex)
    if len(cleaned) > 1 and np.array_equal(cleaned[0], cleaned[-1]):
        cleaned.pop()
    if len(cleaned) < 3:
        return np.empty((0, 3), dtype=np.float64)
    return np.ascontiguousarray(cleaned, dtype=np.float64)


def _barycentric_subtriangle_area_fraction(vertices):
    value = np.asarray(vertices, dtype=np.float64)
    uv0 = value[0, 1:]
    edge1 = value[1, 1:] - uv0
    edge2 = value[2, 1:] - uv0
    return abs(float(edge1[0] * edge2[1] - edge1[1] * edge2[0]))


def rigid_plane_surface_contact_response(
    positions,
    *,
    reference_positions,
    faces,
    face_penalty_density,
    reference_face_area=None,
    point=(0.0, 0.0, 0.0),
    normal=(0.0, 0.0, 1.0),
    damping=0.0,
    friction=0.0,
    radial_axis_point=None,
    radial_axis_direction=None,
    capture_profile=False,
):
    """Conservative clipped-triangle penalty contact against a rigid plane.

    The reference-area potential is integrated exactly on the linearly
    clipped active part of every slave triangle. The returned consistent
    nodal force is the negative gradient of that potential for a fixed rigid
    plane. This initial rung is deliberately frictionless and undamped.
    """

    if float(damping) != 0.0 or float(friction) != 0.0:
        raise ValueError("surface-integrated contact currently requires zero damping/friction")
    x = np.asarray(positions, dtype=np.float64)
    X = np.asarray(reference_positions, dtype=np.float64)
    tri = np.asarray(faces, dtype=np.int64)
    if x.shape != X.shape or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("positions and reference_positions must both be (n, 3)")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(X)):
        raise ValueError("surface-contact positions must be finite")
    if tri.ndim != 2 or tri.shape[1] != 3 or len(tri) == 0:
        raise ValueError("faces must be a non-empty (n_face, 3) array")
    if tri.min() < 0 or tri.max() >= len(x):
        raise ValueError("surface-contact face index out of range")
    if np.any(np.diff(np.sort(tri, axis=1), axis=1) == 0):
        raise ValueError("surface-contact face contains a repeated node")
    canonical_faces = np.sort(tri, axis=1)
    if len(np.unique(canonical_faces, axis=0)) != len(tri):
        raise ValueError("surface-contact faces must be unique")

    density = np.asarray(face_penalty_density, dtype=np.float64)
    if density.ndim == 0:
        density = np.full(len(tri), float(density), dtype=np.float64)
    if density.shape != (len(tri),):
        raise ValueError("face_penalty_density must be scalar or one per face")
    if not np.all(np.isfinite(density)) or np.any(density <= 0.0):
        raise ValueError("face penalty density must be positive and finite")

    reference_triangles = X[tri]
    computed_area = 0.5 * np.linalg.norm(np.cross(
        reference_triangles[:, 1] - reference_triangles[:, 0],
        reference_triangles[:, 2] - reference_triangles[:, 0],
    ), axis=1)
    if reference_face_area is None:
        area = computed_area
    else:
        area = np.asarray(reference_face_area, dtype=np.float64)
        if area.shape != (len(tri),):
            raise ValueError("reference_face_area must have one value per face")
        if not np.allclose(area, computed_area, rtol=5.0e-13, atol=0.0):
            raise ValueError("provided reference face area does not match geometry")
    if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        raise ValueError("surface-contact reference face is degenerate")

    n = _unit_host(normal, name="normal")
    p0 = _vec3_host(point, name="point")
    gaps = (x[tri] - p0[None, None, :]) @ n
    any_active = np.any(gaps < 0.0, axis=1)
    fully_active = np.all(gaps < 0.0, axis=1)
    partial = any_active & ~fully_active

    axis_point = None
    axis_direction = None
    if radial_axis_point is not None or radial_axis_direction is not None:
        if radial_axis_point is None or radial_axis_direction is None:
            raise ValueError("radial axis point and direction must be supplied together")
        axis_point = _vec3_host(radial_axis_point, name="radial_axis_point")
        axis_direction = _unit_host(
            radial_axis_direction, name="radial_axis_direction")

    nodal_normal_force = np.zeros(len(x), dtype=np.float64)
    face_active_area = np.zeros(len(tri), dtype=np.float64)
    potential = 0.0
    integrated_normal_force = 0.0
    max_penetration = 0.0
    pressure_peak = 0.0
    patch_radius = 0.0
    profile_points = []
    profile_weights = []
    profile_pressure = []

    def update_patch_radius(points):
        nonlocal patch_radius
        if axis_point is None or len(points) == 0:
            return
        relative = np.asarray(points, dtype=np.float64) - axis_point[None, :]
        axial = (relative @ axis_direction)[:, None] * axis_direction[None, :]
        patch_radius = max(
            patch_radius,
            float(np.max(np.linalg.norm(relative - axial, axis=1))),
        )

    def capture_subtriangle(face_index, parent_vertices, sub_area):
        # Diagnostic sampling only.  These degree-five points never feed back
        # into the exact degree-two force or potential integrations above.
        if not capture_profile or sub_area <= 0.0:
            return
        parent_barycentric = (
            _TRIANGLE_DEGREE5_BARYCENTRIC @ parent_vertices)
        q_reference = parent_barycentric @ reference_triangles[face_index]
        q_penetration = np.maximum(
            -(parent_barycentric @ gaps[face_index]), 0.0)
        profile_points.append(q_reference)
        profile_weights.append(sub_area * _TRIANGLE_DEGREE5_WEIGHTS)
        profile_pressure.append(density[face_index] * q_penetration)

    full_indices = np.flatnonzero(fully_active)
    if len(full_indices):
        penetration = -gaps[full_indices]
        face_scale = density[full_indices] * area[full_indices]
        face_nodal_force = (
            face_scale[:, None]
            * (np.sum(penetration, axis=1)[:, None] + penetration)
            / 12.0
        )
        np.add.at(
            nodal_normal_force,
            tri[full_indices].reshape(-1),
            face_nodal_force.reshape(-1),
        )
        integrated_normal_force += float(np.sum(
            face_scale * np.sum(penetration, axis=1) / 3.0,
            dtype=np.float64,
        ))
        potential += float(np.sum(
            face_scale
            * (np.sum(penetration * penetration, axis=1)
               + np.sum(penetration, axis=1) ** 2)
            / 24.0,
            dtype=np.float64,
        ))
        face_active_area[full_indices] = area[full_indices]
        max_penetration = max(
            max_penetration, float(np.max(penetration)))
        pressure_peak = max(
            pressure_peak,
            float(np.max(density[full_indices, None] * penetration)),
        )
        update_patch_radius(reference_triangles[full_indices].reshape(-1, 3))
        if capture_profile:
            identity = np.eye(3, dtype=np.float64)
            for face_index in full_indices:
                capture_subtriangle(
                    int(face_index), identity, float(area[face_index]))

    for face_index in np.flatnonzero(partial):
        face_index = int(face_index)
        polygon = _clip_active_triangle_barycentric(gaps[face_index])
        if len(polygon) < 3:
            continue
        polygon_reference = polygon @ reference_triangles[face_index]
        update_patch_radius(polygon_reference)
        polygon_penetration = np.maximum(
            -(polygon @ gaps[face_index]), 0.0)
        max_penetration = max(
            max_penetration, float(np.max(polygon_penetration)))
        pressure_peak = max(
            pressure_peak,
            float(density[face_index] * np.max(polygon_penetration)),
        )
        for local_index in range(1, len(polygon) - 1):
            subtriangle = np.vstack((
                polygon[0], polygon[local_index], polygon[local_index + 1]))
            fraction = _barycentric_subtriangle_area_fraction(subtriangle)
            sub_area = float(area[face_index] * fraction)
            if sub_area <= 0.0:
                continue
            q_barycentric = _TRIANGLE_DEGREE2_BARYCENTRIC @ subtriangle
            q_penetration = np.maximum(
                -(q_barycentric @ gaps[face_index]), 0.0)
            q_weight = sub_area / 3.0
            face_force = (
                density[face_index] * q_weight
                * np.sum(q_penetration[:, None] * q_barycentric, axis=0)
            )
            np.add.at(nodal_normal_force, tri[face_index], face_force)
            integrated_normal_force += float(
                density[face_index] * q_weight * np.sum(q_penetration))
            potential += float(
                0.5 * density[face_index] * q_weight
                * np.sum(q_penetration * q_penetration))
            face_active_area[face_index] += sub_area
            capture_subtriangle(face_index, subtriangle, sub_area)

    forces = nodal_normal_force[:, None] * n[None, :]
    nodal_total = float(np.sum(nodal_normal_force, dtype=np.float64))
    force_scale = max(abs(integrated_normal_force), np.finfo(np.float64).tiny)
    partition_error = abs(nodal_total - integrated_normal_force) / force_scale
    active_node_indices = np.flatnonzero(nodal_normal_force > 0.0)
    if profile_points:
        profile_reference_points = np.concatenate(profile_points, axis=0)
        profile_area_weights = np.concatenate(profile_weights, axis=0)
        profile_pressure_pa = np.concatenate(profile_pressure, axis=0)
    else:
        profile_reference_points = np.empty((0, 3), dtype=np.float64)
        profile_area_weights = np.empty(0, dtype=np.float64)
        profile_pressure_pa = np.empty(0, dtype=np.float64)
    return {
        "forces": forces,
        "total_force": n * nodal_total,
        "max_penetration": max_penetration,
        "active_nodes": int(len(active_node_indices)),
        "active_node_indices": active_node_indices,
        "active_faces": int(np.count_nonzero(face_active_area > 0.0)),
        "active_area_m2": float(np.sum(face_active_area, dtype=np.float64)),
        "face_active_area_m2": face_active_area,
        "spring_energy": potential,
        "integrated_normal_force_n": integrated_normal_force,
        "nodal_normal_force_n": nodal_normal_force,
        "force_partition_relative_error": partition_error,
        "patch_radius_m": patch_radius,
        "raw_surface_pressure_peak_pa": pressure_peak,
        "profile_reference_points_m": profile_reference_points,
        "profile_area_weights_m2": profile_area_weights,
        "profile_pressure_pa": profile_pressure_pa,
    }


def recommended_rigid_plane_contact_dt(
        masses, stiffness, safety, node_indices=None):
    mass_array = np.asarray(masses, dtype=np.float64)
    if mass_array.ndim != 1 or mass_array.size == 0:
        raise ValueError("masses must be a non-empty 1D array")
    if not np.all(np.isfinite(mass_array)) or np.any(mass_array <= 0.0):
        raise ValueError("all nodal masses must be positive")
    if node_indices is None:
        selected = np.arange(len(mass_array), dtype=np.int64)
    else:
        selected = np.asarray(node_indices, dtype=np.int64)
        if selected.ndim != 1 or selected.size == 0:
            raise ValueError("node_indices must be a non-empty 1D array")
        if selected.min() < 0 or selected.max() >= len(mass_array):
            raise ValueError("node_indices out of range")
        if len(np.unique(selected)) != len(selected):
            raise ValueError("node_indices must be unique")
    stiffness_array = np.asarray(stiffness, dtype=np.float64)
    if stiffness_array.ndim == 0:
        selected_stiffness = np.full(
            len(selected), float(stiffness_array), dtype=np.float64)
    elif stiffness_array.shape == mass_array.shape:
        selected_stiffness = stiffness_array[selected]
    elif stiffness_array.shape == (len(selected),):
        selected_stiffness = stiffness_array
    else:
        raise ValueError(
            "stiffness must be scalar, (n_node,), or (n_selected,)")
    if (not np.all(np.isfinite(selected_stiffness))
            or np.any(selected_stiffness <= 0.0)):
        raise ValueError("contact stiffness must be positive and finite")
    safety_factor = float(safety)
    if not math.isfinite(safety_factor) or safety_factor <= 0.0:
        raise ValueError("safety must be positive and finite")
    return safety_factor * float(np.min(np.sqrt(
        mass_array[selected] / selected_stiffness)))


# --------------------------------------------------------------------------
# FemSolid
# --------------------------------------------------------------------------

class FemSolid:
    """Explicit-dynamics linear-elastic Tet4 solver.

    By default, forces, velocities, masses, and reconstructed positions use
    fp32 device storage; the integrated displacement state uses fp64 to
    preserve small increments over long explicit runs.  The explicit
    ``mass_precision='float64'`` mode keeps lumped mass, inverse mass,
    external force, the force-to-acceleration product, and kinetic-energy
    diagnostics in fp64 while retaining the established fp32 velocity and
    internal-force state.

    Parameters
    ----------
    nodes : (n_node, 3) array_like
        Reference (rest) node coordinates.
    elements : (n_elem, 4) array_like of int
        Tet4 connectivity (node indices). Orientation-agnostic (volume uses
        |det|), but each tet must be non-degenerate.
    E, nu, rho : float or (n_elem,) array_like
        Young's modulus, Poisson ratio, and density. Scalars create a
        homogeneous isotropic body; arrays create element-wise isotropic
        material fields.
    device : str or None
        Warp device ('cpu', 'cuda:0', ...). None => Warp default.
    fixed_nodes : sequence of int, optional
        Dirichlet-zero nodes (velocity held at 0, position frozen).
    global_damping : float
        Mass-proportional viscous damping coefficient c (default 0). Used
        only to relax quasi-static problems; dynamic V&V runs c=0.
    kinematics : {"small_strain", "corotational"}
        Element kinematics. ``small_strain`` preserves the original linear
        formulation. ``corotational`` removes proper rigid rotation before
        evaluating the same small linear elastic strain law.
    mass_precision : {"float32", "float64"}
        Precision of the authoritative lumped mass and inverse-mass state.
        ``float32`` preserves the original solver ABI and is the default.
        ``float64`` enables the auditable mass-consistent mixed-precision
        integration and kinetic-energy path.

    Notes
    -----
    Excite with ``set_velocity`` (prescribed-velocity boundary) and/or by
    passing per-node external forces to ``step(dt, f_ext=...)``. State is
    double-buffered; call diagnostics (energies, displacements) outside the
    hot loop — each is a small host readback.
    """

    def __init__(self, nodes, elements, *, E, nu, rho,
                 device=None, fixed_nodes=None, global_damping=0.0,
                 kinematics="small_strain", mass_precision="float32"):
        X = np.ascontiguousarray(nodes, dtype=np.float64)
        conn = np.ascontiguousarray(elements, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != 3:
            raise ValueError("nodes must be (n_node, 3)")
        if conn.ndim != 2 or conn.shape[1] != 4:
            raise ValueError("elements must be (n_elem, 4) Tet4 connectivity")
        n_node = X.shape[0]
        n_elem = conn.shape[0]
        if conn.min() < 0 or conn.max() >= n_node:
            raise ValueError("element node index out of range")

        # --- material validation (fail fast — E<0 would otherwise only
        #     surface as a nan stable_dt; nu=0.5 / rho=0 divide by zero) -----
        E_elem = _element_material_field(E, n_elem, "E")
        nu_elem = _element_material_field(nu, n_elem, "nu")
        rho_elem = _element_material_field(rho, n_elem, "rho")
        if np.any(E_elem <= 0.0):
            raise ValueError("E must be positive")
        if np.any(rho_elem <= 0.0):
            raise ValueError("rho must be positive")
        if np.any((nu_elem <= -1.0) | (nu_elem >= 0.5)):
            raise ValueError("nu must satisfy -1 < nu < 0.5")
        if float(global_damping) < 0.0:
            raise ValueError("global_damping must be >= 0")
        if kinematics not in KINEMATICS_MODES:
            raise ValueError(
                "kinematics must be 'small_strain' or 'corotational'")
        if mass_precision not in MASS_PRECISION_MODES:
            raise ValueError(
                "mass_precision must be 'float32' or 'float64'")
        mu_elem = E_elem / (2.0 * (1.0 + nu_elem))
        lam_elem = E_elem * nu_elem / ((1.0 + nu_elem) * (1.0 - 2.0 * nu_elem))

        self.n_node = n_node
        self.n_elem = n_elem
        self.device = device
        self.damping = float(global_damping)
        self.kinematics = str(kinematics)
        self.mass_precision = str(mass_precision)
        self._kinematics_mode = int(KINEMATICS_MODES[self.kinematics])
        self.material_mode = (
            "homogeneous"
            if (
                np.allclose(E_elem, E_elem[0])
                and np.allclose(nu_elem, nu_elem[0])
                and np.allclose(rho_elem, rho_elem[0])
            )
            else "elementwise_isotropic"
        )

        # --- one-shot Tet4 geometry + exact element CFL bound -------------
        from .tet4_preprocess import prepare_tet4_reference
        grad_N, vol, dt_crit = prepare_tet4_reference(
            X, conn, lam_elem, mu_elem, rho_elem)
        self._dt_crit = float(dt_crit)

        total_vol = float(np.sum(vol))
        weights = vol / total_vol
        self.E = float(np.sum(weights * E_elem))
        self.nu = float(np.sum(weights * nu_elem))
        self.rho = float(np.sum(weights * rho_elem))
        self.mu = float(np.sum(weights * mu_elem))
        self.lam = float(np.sum(weights * lam_elem))
        self.cd = float(np.max(np.sqrt((lam_elem + 2.0 * mu_elem) / rho_elem)))
        self.E_elem_host = E_elem.copy()
        self.nu_elem_host = nu_elem.copy()
        self.rho_elem_host = rho_elem.copy()
        self.lam_elem_host = lam_elem.copy()
        self.mu_elem_host = mu_elem.copy()
        self._X_host = X.copy()
        self._conn_host = conn.copy()
        self._grad_N_host = grad_N.copy()

        # --- lumped mass (rho_e*V_e/4 to each of 4 nodes) -----------------
        m_node = np.zeros(n_node, dtype=np.float64)
        for e in range(n_elem):
            m_node[conn[e]] += rho_elem[e] * vol[e] / 4.0
        if np.any(m_node <= 0.0):
            raise ValueError("node with zero lumped mass (orphan node?)")
        m_inv = 1.0 / m_node
        self._m_node_min = float(m_node.min())
        # Immutable physical row-mass reference for replacement CFL bounds.
        self._reference_lumped_mass_host = m_node.copy()
        self._reference_dt_crit = self._dt_crit

        # --- node -> element CSR incidence (ascending node, ascending e) --
        counts = np.zeros(n_node, dtype=np.int64)
        for e in range(n_elem):
            for a in range(4):
                counts[conn[e, a]] += 1
        ne_ptr = np.zeros(n_node + 1, dtype=np.int32)
        ne_ptr[1:] = np.cumsum(counts)
        nnz = int(ne_ptr[-1])
        ne_elem = np.empty(nnz, dtype=np.int32)
        ne_local = np.empty(nnz, dtype=np.int32)
        cursor = ne_ptr[:-1].copy()
        for e in range(n_elem):
            for a in range(4):
                i = conn[e, a]
                pos = cursor[i]
                ne_elem[pos] = e
                ne_local[pos] = a
                cursor[i] += 1

        # --- boundary masks: fixed (immutable, top priority) + driven -----
        # free_mask drives the integrator (1 => force-driven, 0 => held).
        # fixed_host tracks Dirichlet-zero nodes separately so a later
        # set_driven_velocity / set_velocity can never silently move or
        # un-fix them (BC precedence: fixed > driven > free).
        fixed_host = np.zeros(n_node, dtype=bool)
        if fixed_nodes is not None:
            fixed = np.asarray(list(fixed_nodes), dtype=np.int64)
            if fixed.size and (fixed.min() < 0 or fixed.max() >= n_node):
                raise ValueError("fixed_nodes index out of range")
            fixed_host[fixed] = True
        self._fixed_host = fixed_host
        free_mask = np.where(fixed_host, 0.0, 1.0)

        # --- recenter the reference about its centroid --------------------
        # Positions and displacements are stored fp32; the kernels form the
        # displacement u = x - X by subtraction. Far from the origin that
        # subtraction loses fp32 digits catastrophically (a mesh at 1e3 with
        # 1e-2 strains carries ~1% error). The element gradients, volumes,
        # masses and incidence are all translation-invariant (built from edge
        # vectors), so we shift the *stored* coordinates to a centroid frame
        # and restore the absolute origin only on position readback. This
        # bounds the cancellation by the mesh extent (not its absolute
        # location) — same relative-coordinate trick as the mesh-reaction
        # wrench point (docs/coupling_mesh_feedback.md). The residual extent/
        # strain ratio is intrinsic to fp32 position storage (documented).
        self._origin = X.mean(axis=0)
        Xc = X - self._origin

        # --- upload to device (fp32 state, int32 topology) ----------------
        dev = self.device
        f32 = np.float32
        self.X = wp.array(Xc.astype(f32), dtype=wp.vec3, device=dev)
        self.x = wp.array(Xc.astype(f32), dtype=wp.vec3, device=dev)
        self.u = wp.zeros(n_node, dtype=wp.vec3d, device=dev)
        self._position_offset_host = np.zeros(3, dtype=np.float64)
        self._position_offset = wp.zeros(1, dtype=wp.vec3, device=dev)
        self.v = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.x_new = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.u_new = wp.zeros(n_node, dtype=wp.vec3d, device=dev)
        self.v_new = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.f_int = wp.zeros(n_node, dtype=wp.vec3, device=dev)
        self.fe = wp.zeros((n_elem, 4), dtype=wp.vec3, device=dev)
        external_force_dtype = (
            wp.vec3d if self.mass_precision == "float64" else wp.vec3)
        self._f_ext_zero = wp.zeros(
            n_node, dtype=external_force_dtype, device=dev)
        self.f_ext = self._f_ext_zero   # last external force applied by step()

        self.conn = wp.array(conn.astype(np.int32), dtype=wp.int32, device=dev)
        self.grad_N = wp.array(grad_N.astype(f32), dtype=wp.vec3, device=dev)
        self.vol = wp.array(vol.astype(f32), dtype=wp.float32, device=dev)
        self.lam_elem = wp.array(lam_elem.astype(f32), dtype=wp.float32, device=dev)
        self.mu_elem = wp.array(mu_elem.astype(f32), dtype=wp.float32, device=dev)
        self.rho_elem = wp.array(rho_elem.astype(f32), dtype=wp.float32, device=dev)
        if self.mass_precision == "float64":
            self.m_node = wp.array(
                m_node, dtype=wp.float64, device=dev)
            self.m_inv = wp.array(
                m_inv, dtype=wp.float64, device=dev)
        else:
            self.m_node = wp.array(
                m_node.astype(f32), dtype=wp.float32, device=dev)
            self.m_inv = wp.array(
                m_inv.astype(f32), dtype=wp.float32, device=dev)
        self.free_mask = wp.array(free_mask.astype(f32),
                                  dtype=wp.float32, device=dev)
        self.ne_ptr = wp.array(ne_ptr, dtype=wp.int32, device=dev)
        self.ne_elem = wp.array(ne_elem, dtype=wp.int32, device=dev)
        self.ne_local = wp.array(ne_local, dtype=wp.int32, device=dev)

        # scratch host copies for fast bc edits / diagnostics
        self._free_mask_host = free_mask
        self._pe = wp.zeros(n_elem, dtype=wp.float32, device=dev)
        kinetic_energy_dtype = (
            wp.float64 if self.mass_precision == "float64" else wp.float32)
        self._ke = wp.zeros(
            n_node, dtype=kinetic_energy_dtype, device=dev)
        self._sig = wp.zeros(n_elem, dtype=wp.mat33, device=dev)
        if self.kinematics == "corotational":
            # Upload the original fp64 host geometry, never a widened fp32 copy.
            self._corotational_grad_N = wp.array(grad_N, dtype=wp.vec3d, device=dev)
            self._corotational_failed_element = wp.empty(
                2, dtype=wp.int32, device=dev)
            self._corotational_jacobian = wp.empty(
                (2, n_elem), dtype=wp.float32, device=dev)
            self._corotational_polar_residual = wp.empty(
                (2, n_elem), dtype=wp.float64, device=dev)
            self._corotational_runtime_minimum_jacobian = wp.full(
                1, 1.0e30, dtype=wp.float32, device=dev)
        else:
            self._corotational_grad_N = None
            self._corotational_failed_element = None
            self._corotational_jacobian = None
            self._corotational_polar_residual = None
            self._corotational_runtime_minimum_jacobian = None

        self._refresh_mass_cfl()

    def _mass_cfl_for_inverse(self, inverse):
        inverse = np.asarray(inverse, dtype=np.float64)
        if not np.isfinite(inverse).all() or np.any(inverse <= 0):
            raise ValueError("inverse mass is not positive finite in stored precision")
        # The actual integrator uses this reciprocal, not the pre-cast input.
        # M_eff >= r_min M_reference implies omega_eff^2 <= omega_ref^2/r_min.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            ratio = np.min((1.0 / inverse) / self._reference_lumped_mass_host)
            bound = self._reference_dt_crit * np.sqrt(ratio)
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("mass CFL bound is not representable")
        return float(bound)

    def _refresh_mass_cfl(self):
        self._dt_crit = self._mass_cfl_for_inverse(self.m_inv.numpy())
        masses = self.m_node.numpy()
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("mass is not positive finite in stored precision")
        self._m_node_min = float(masses.min())

    def mass_properties(self):
        """Audit actual nodal mass against the material reference Tet domain.

        Reports reference COM/inertia and all-axis inertia error. It does not
        alter masses or claim current deformed-body inertia/stress accuracy.
        """
        self._require_synchronous_api()
        from .mass_discretization import mass_properties
        return mass_properties(self._X_host, self._conn_host,
                               self.rho_elem_host, self.m_node.numpy())

    def _require_synchronous_api(self):
        owner = getattr(self, "_resident_corotational_owner", None)
        if owner is not None and (owner.velocity_precision == "float64" or self.v.dtype == wp.vec3d):
            raise RuntimeError(
                "FemSolid is consumed by an FP64 resident stepper; "
                "use stepper.check() and runner.extract() or finished-run export")

    def set_lumped_mass(self, masses):
        """Replace positive diagonal masses and refresh their bulk CFL bound.

        Reference masses/step bound stay fixed across repeated replacements.
        All input/representation checks precede mutation; ownership forbids
        rebinding even on the legacy FP32 resident-velocity path.
        """
        self._require_synchronous_api()
        if getattr(self, "_resident_corotational_owner", None) is not None:
            raise RuntimeError("cannot replace mass after resident ownership")
        m_node = np.ascontiguousarray(masses, dtype=np.float64)
        if m_node.shape != (self.n_node,):
            raise ValueError("masses must be (n_node,)")
        if not np.all(np.isfinite(m_node)):
            raise ValueError("masses must be finite")
        if np.any(m_node <= 0.0):
            raise ValueError("masses must be positive")
        dtype = np.float64 if self.mass_precision == "float64" else np.float32
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            encoded = m_node.astype(dtype)
            inverse = (1.0 / m_node).astype(dtype)
        if not np.isfinite(encoded).all() or np.any(encoded <= 0):
            raise ValueError("mass is not positive finite in stored precision")
        bound = self._mass_cfl_for_inverse(inverse)
        wp_dtype = wp.float64 if self.mass_precision == "float64" else wp.float32
        new_mass = wp.array(encoded, dtype=wp_dtype, device=self.device)
        new_inverse = wp.array(inverse, dtype=wp_dtype, device=self.device)
        self.m_node, self.m_inv = new_mass, new_inverse
        self._m_node_min = float(encoded.min())
        self._dt_crit = bound

    # ----------------------------------------------------------------------
    # time integration
    # ----------------------------------------------------------------------
    def step(self, dt, f_ext=None):
        """Legacy kick-drift step with a full first kick (all on device).

        This synchronous API retains its historical initialization. Use the
        resident central_difference path for physical initial velocities and
        labeled staggered time levels.
        """
        self._require_synchronous_api()
        fext = self._resolve_f_ext(f_ext)
        self.f_ext = fext               # expose for diagnostics / coupling V&V
        if self.kinematics == "corotational":
            self._reset_corotational_monitor()
            self._launch_corotational_internal_force(self.u)
            self._raise_corotational_failure(0, "pre_force")
        else:
            wp.launch(_element_internal_force, dim=self.n_elem,
                      inputs=[self.u, self.conn, self.grad_N, self.vol,
                              self.lam_elem, self.mu_elem, self.fe],
                      device=self.device)
        wp.launch(_gather_node_force, dim=self.n_node,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local,
                          self.fe, self.f_int],
                  device=self.device)
        if self.mass_precision == "float64":
            wp.launch(
                _integrate_mass64,
                dim=self.n_node,
                inputs=[
                    fext,
                    self.f_int,
                    self.m_inv,
                    self.free_mask,
                    wp.float64(self.damping),
                    wp.float64(dt),
                    self.v,
                    self.u,
                    self.X,
                    self._position_offset,
                    self.v_new,
                    self.u_new,
                    self.x_new,
                ],
                device=self.device,
            )
        else:
            wp.launch(_integrate, dim=self.n_node,
                      inputs=[fext, self.f_int, self.m_inv, self.free_mask,
                              float(self.damping), float(dt),
                              self.v, self.u, self.X, self._position_offset,
                              self.v_new, self.u_new, self.x_new],
                      device=self.device)
        if self.kinematics == "corotational":
            self._launch_corotational_monitor(self.u_new, stage_index=1)
            self._raise_corotational_failure(1, "post_integrate")
        self.x, self.x_new = self.x_new, self.x
        self.u, self.u_new = self.u_new, self.u
        self.v, self.v_new = self.v_new, self.v

    def nodal_accelerations(self, f_ext=None):
        """Evaluate nodal acceleration at the current displacement state.

        Unlike a backward velocity difference, this diagnostic evaluates
        ``M^-1 (f_ext - f_int(x) - c v)`` at the currently displayed state.
        That distinction matters for explicit postprocessing: after step
        ``n`` the velocity difference belongs to the preceding force state,
        while a result field labelled at ``x_n`` normally uses forces at
        ``x_n``.  The method performs readback and is not part of the hot loop.
        """
        self._require_synchronous_api()
        fext = self._resolve_f_ext(f_ext)
        if self.kinematics == "corotational":
            self._reset_corotational_monitor()
            self._launch_corotational_internal_force(self.u)
            self._raise_corotational_failure(0, "acceleration")
        else:
            wp.launch(_element_internal_force, dim=self.n_elem,
                      inputs=[self.u, self.conn, self.grad_N, self.vol,
                              self.lam_elem, self.mu_elem, self.fe],
                      device=self.device)
        wp.launch(_gather_node_force, dim=self.n_node,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local,
                          self.fe, self.f_int],
                  device=self.device)
        external = fext.numpy().astype(np.float64)
        internal = self.f_int.numpy().astype(np.float64)
        velocity = self.v.numpy().astype(np.float64)
        inverse_mass = self.m_inv.numpy().astype(np.float64)
        acceleration = (
            external - internal - float(self.damping) * velocity
        ) * inverse_mass[:, None]
        acceleration *= self._free_mask_host[:, None]
        return acceleration

    def _reset_corotational_monitor(self):
        self._corotational_failed_element.fill_(self.n_elem)

    def _launch_corotational_internal_force(self, displacements):
        wp.launch(
            _element_corotational_internal_force,
            dim=self.n_elem,
            inputs=[
                displacements,
                self.conn,
                self._corotational_grad_N,
                self.vol,
                self.lam_elem,
                self.mu_elem,
                wp.float64(COROTATIONAL_JACOBIAN_MIN),
                wp.float64(COROTATIONAL_POLAR_TOLERANCE),
                self._corotational_failed_element,
                self._corotational_jacobian,
                self._corotational_polar_residual,
                self._corotational_runtime_minimum_jacobian,
                self.fe,
            ],
            device=self.device,
        )

    def _launch_corotational_monitor(self, displacements, *, stage_index):
        wp.launch(
            _monitor_deformation_jacobian,
            dim=self.n_elem,
            inputs=[
                displacements,
                self.conn,
                self._corotational_grad_N,
                wp.float64(COROTATIONAL_JACOBIAN_MIN),
                wp.float64(COROTATIONAL_POLAR_TOLERANCE),
                int(stage_index),
                self._corotational_failed_element,
                self._corotational_jacobian,
                self._corotational_polar_residual,
                self._corotational_runtime_minimum_jacobian,
            ],
            device=self.device,
        )

    def _raise_corotational_failure(self, stage_index, stage):
        element_id = int(self._corotational_failed_element.numpy()[stage_index])
        if element_id >= self.n_elem:
            return
        jacobian = float(
            self._corotational_jacobian.numpy()[stage_index, element_id])
        residual = float(self._corotational_polar_residual.numpy()[stage_index, element_id])
        if residual >= 0.0:
            raise CorotationalPolarError(
                element_id=element_id, jacobian=jacobian, stage=stage, residual=residual)
        raise CorotationalJacobianError(
            element_id=element_id,
            jacobian=jacobian,
            stage=stage,
            threshold=COROTATIONAL_JACOBIAN_MIN,
        )

    def _validate_corotational_device_state(self, displacements, *, stage):
        if self.kinematics != "corotational":
            return
        self._reset_corotational_monitor()
        self._launch_corotational_monitor(displacements, stage_index=0)
        self._raise_corotational_failure(0, stage)

    def _resolve_f_ext(self, f_ext):
        if f_ext is None:
            return self._f_ext_zero
        if isinstance(f_ext, wp.array):
            expected_dtype = (
                wp.vec3d if self.mass_precision == "float64" else wp.vec3)
            if f_ext.dtype != expected_dtype:
                raise TypeError("f_ext dtype must match mass_precision "
                                "(wp.vec3 for float32; wp.vec3d for float64)")
            if f_ext.shape != (self.n_node,):
                raise ValueError("f_ext must contain one vector per node")
            if f_ext.device != wp.get_device(self.device):
                raise ValueError("f_ext must be on the solver device")
            return f_ext
        host_dtype = (
            np.float64 if self.mass_precision == "float64" else np.float32)
        device_dtype = (
            wp.vec3d if self.mass_precision == "float64" else wp.vec3)
        arr = np.ascontiguousarray(f_ext, dtype=host_dtype)
        if arr.shape != (self.n_node, 3):
            raise ValueError("f_ext must be (n_node, 3)")
        return wp.array(arr, dtype=device_dtype, device=self.device)

    def stable_dt(self, safety=0.5):
        """Stable explicit step: safety * min(elastic CFL, damping limit).

        The original elastic bound is min_e dt_crit,e = 2/omega_max,e (exact element
        central-difference bound, _element_critical_dt). Custom masses scale it
        by sqrt(min_i(m_eff_i/m_reference_i)), with m_eff=1/stored_inverse_mass.
        This is a conservative reference-linear bulk bound; contact and finite
        deformation require their own checks. Mass-proportional
        viscous damping (the `-damping*v` term, damping in force/velocity)
        adds its own explicit bound: the per-node velocity decay factor
        (1 - dt*damping/m_node) must stay in (-1,1), i.e. dt < 2*m_node/damping.
        Without folding damping in, a high global_damping at 0.5*elastic_CFL
        blows up. safety must be < 1; the spec default is 0.5."""
        self._require_synchronous_api()
        crit = self._dt_crit
        if self.damping > 0.0:
            crit = min(crit, 2.0 * self._m_node_min / self.damping)
        return safety * crit

    def rigid_plane_contact(self, *, point=(0.0, 0.0, 0.0),
                            normal=(0.0, 0.0, 1.0), stiffness=1.0e6,
                            damping=0.0, friction=0.0,
                            friction_regularization_mps=1.0e-3,
                            positions=None, velocities=None,
                            node_indices=None):
        """Host-side penalty contact response against a rigid plane.

        This is the generic drop/contact capability owned by the explicit FEM
        solver.  Product standards and certification workflows remain outside
        the solver and should call this through case/workflow wrappers.
        """
        self._require_synchronous_api()
        pos = self.positions() if positions is None else positions
        vel = self.velocities() if velocities is None else velocities
        return rigid_plane_contact_response(
            pos,
            vel,
            point=point,
            normal=normal,
            stiffness=stiffness,
            damping=damping,
            friction=friction,
            friction_regularization_mps=friction_regularization_mps,
            node_indices=node_indices,
        )

    def rigid_plane_surface_contact(
            self, *, point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0),
            faces, face_penalty_density, reference_face_area=None,
            positions=None, reference_positions=None,
            damping=0.0, friction=0.0,
            radial_axis_point=None, radial_axis_direction=None,
            capture_profile=False):
        """Host-side conservative reference-surface contact response."""
        self._require_synchronous_api()

        pos = self.positions() if positions is None else positions
        reference = (
            self._X_host if reference_positions is None
            else reference_positions)
        return rigid_plane_surface_contact_response(
            pos,
            reference_positions=reference,
            faces=faces,
            face_penalty_density=face_penalty_density,
            reference_face_area=reference_face_area,
            point=point,
            normal=normal,
            damping=damping,
            friction=friction,
            radial_axis_point=radial_axis_point,
            radial_axis_direction=radial_axis_direction,
            capture_profile=capture_profile,
        )

    def rigid_plane_contact_dt(
            self, *, stiffness, safety=0.5, node_indices=None):
        self._require_synchronous_api()
        masses = self.m_node.numpy().astype(np.float64)
        return recommended_rigid_plane_contact_dt(
            masses, stiffness, safety, node_indices=node_indices)

    def run_drop_to_plane(
        self,
        *,
        name="rigid_plane_drop",
        point=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        stiffness=1.0e6,
        damping=0.0,
        friction=0.0,
        friction_regularization_mps=1.0e-3,
        drop_height_m=None,
        impact_velocity_mps=None,
        gravity=(0.0, 0.0, -9.81),
        duration_s=0.01,
        safety=0.35,
        record_interval=1,
        dt=None,
        steps=None,
        initialize_velocity=True,
        sample_callback=None,
        sample_context_callback=None,
        contact_nodes=None,
        observe_stress=True,
        contact_formulation="nodal",
        contact_faces=None,
        contact_face_penalty_density=None,
        contact_reference_positions=None,
        contact_reference_face_area=None,
        contact_radial_axis_point=None,
        contact_radial_axis_direction=None,
    ):
        """Run a generic rigid-plane drop case in-place.

        The method intentionally knows nothing about product standards,
        fixtures, reports, or acceptance rules.  It owns only the common
        explicit-dynamics loop: initial impact velocity, gravity, rigid-plane
        penalty contact, explicit stepping, and basic histories.
        """
        self._require_synchronous_api()
        duration = float(duration_s)
        if duration <= 0.0:
            raise ValueError("duration_s must be positive")
        if int(record_interval) < 1:
            raise ValueError("record_interval must be >= 1")
        record_interval = int(record_interval)
        target_normal = _unit_host(normal, name="normal")
        _vec3_host(point, name="point")
        gravity_vec = _vec3_host(gravity, name="gravity")
        stiffness_array = np.asarray(stiffness, dtype=np.float64)
        contact_stiffness = (
            float(stiffness_array)
            if stiffness_array.ndim == 0
            else np.ascontiguousarray(stiffness_array)
        )
        contact_damping = float(damping)
        contact_friction = float(friction)
        contact_friction_reg = float(friction_regularization_mps)
        if contact_damping < 0.0:
            raise ValueError("contact damping must be >= 0")
        if contact_friction < 0.0:
            raise ValueError("contact friction must be >= 0")
        if contact_friction_reg <= 0.0:
            raise ValueError("friction_regularization_mps must be positive")
        formulation = str(contact_formulation).lower()
        if formulation not in {"nodal", "surface_integrated"}:
            raise ValueError("contact_formulation must be nodal or surface_integrated")
        if formulation == "surface_integrated":
            if contact_faces is None or contact_face_penalty_density is None:
                raise ValueError(
                    "surface-integrated contact requires faces and penalty density")
            if contact_damping != 0.0 or contact_friction != 0.0:
                raise ValueError(
                    "surface-integrated contact requires zero damping/friction")

        if initialize_velocity:
            if impact_velocity_mps is not None:
                speed = float(impact_velocity_mps)
                if speed < 0.0:
                    raise ValueError("impact_velocity_mps must be >= 0")
            elif drop_height_m is not None:
                speed = impact_speed_from_height(
                    drop_height_m, float(np.linalg.norm(gravity_vec)))
            else:
                speed = 0.0
            v0 = -target_normal * speed
            self.set_velocity(np.broadcast_to(v0, (self.n_node, 3)).copy())

        masses = self.m_node.numpy().astype(np.float64)
        fem_dt = float(self.stable_dt(safety=safety))
        contact_dt = recommended_rigid_plane_contact_dt(
            masses, contact_stiffness, safety, node_indices=contact_nodes)
        step_dt = float(dt) if dt is not None else min(fem_dt, contact_dt)
        if step_dt <= 0.0 or not np.isfinite(step_dt):
            raise ValueError("dt must be positive and finite")
        n_steps = int(steps) if steps is not None else int(math.ceil(duration / step_dt))
        if n_steps < 1:
            raise ValueError("steps must be >= 1")

        prev_v = self.velocities().astype(np.float64)
        hist_t = []
        hist_contact = []
        hist_pen = []
        hist_vm = []
        hist_ke = []
        hist_se = []
        hist_acc = []
        hist_active = []
        peak_contact = 0.0
        max_penetration = 0.0
        observe_stress = bool(observe_stress)
        peak_vm = 0.0 if observe_stress else None
        peak_acc = 0.0
        force_dtype = (
            np.float64
            if self.mass_precision == "float64"
            else np.float32
        )

        def evaluate_contact(pos, vel):
            if formulation == "nodal":
                return self.rigid_plane_contact(
                    point=point,
                    normal=target_normal,
                    stiffness=contact_stiffness,
                    damping=contact_damping,
                    friction=contact_friction,
                    friction_regularization_mps=contact_friction_reg,
                    positions=pos,
                    velocities=vel,
                    node_indices=contact_nodes,
                )
            return self.rigid_plane_surface_contact(
                point=point,
                normal=target_normal,
                faces=contact_faces,
                face_penalty_density=contact_face_penalty_density,
                reference_face_area=contact_reference_face_area,
                positions=pos,
                reference_positions=contact_reference_positions,
                damping=contact_damping,
                friction=contact_friction,
                radial_axis_point=contact_radial_axis_point,
                radial_axis_direction=contact_radial_axis_direction,
            )

        def sample_state(contact, vel_before, step_index):
            nonlocal peak_contact, max_penetration, peak_vm, peak_acc
            pos = self.positions()
            vel = self.velocities().astype(np.float64)
            elem_stress = None
            elem_vm = None
            vm = None
            if observe_stress:
                elem_stress = self.element_stresses().astype(np.float64)
                elem_vm = von_mises_from_stress(elem_stress).astype(np.float64)
                vm = float(np.max(elem_vm))
            acc = float(np.max(np.linalg.norm((vel - vel_before) / step_dt, axis=1)))
            force_norm = float(np.linalg.norm(contact["total_force"]))
            peak_contact = max(peak_contact, force_norm)
            max_penetration = max(max_penetration, float(contact["max_penetration"]))
            if vm is not None:
                peak_vm = max(peak_vm, vm)
            peak_acc = max(peak_acc, acc)
            if sample_callback is not None:
                sample_callback(pos, vel, elem_stress, elem_vm)
            if sample_context_callback is not None:
                context = DropSampleContext(step_index, contact)
                try:
                    sample_context_callback(
                        pos, vel, elem_stress, elem_vm, context)
                finally:
                    context._invalidate()
            return force_norm, vm, acc

        for s in range(n_steps):
            pos = self.positions()
            vel = self.velocities().astype(np.float64)
            contact = evaluate_contact(pos, vel)
            f_ext = masses[:, None] * gravity_vec[None, :] + contact["forces"]
            force_norm, vm, acc = sample_state(contact, prev_v, s)
            if s % record_interval == 0:
                hist_t.append(s * step_dt)
                hist_contact.append(force_norm)
                hist_pen.append(float(contact["max_penetration"]))
                if vm is not None:
                    hist_vm.append(vm)
                hist_ke.append(float(self.kinetic_energy()))
                hist_se.append(float(self.strain_energy()))
                hist_acc.append(acc)
                hist_active.append(int(contact["active_nodes"]))
            prev_v = vel
            self.step(step_dt, f_ext=f_ext.astype(force_dtype))

        vel = self.velocities().astype(np.float64)
        pos = self.positions()
        contact = evaluate_contact(pos, vel)
        force_norm, vm, acc = sample_state(contact, prev_v, n_steps)
        hist_t.append(n_steps * step_dt)
        hist_contact.append(force_norm)
        hist_pen.append(float(contact["max_penetration"]))
        if vm is not None:
            hist_vm.append(vm)
        hist_ke.append(float(self.kinetic_energy()))
        hist_se.append(float(self.strain_energy()))
        hist_acc.append(acc)
        hist_active.append(int(contact["active_nodes"]))

        return {
            "case_name": str(name),
            "dt": step_dt,
            "steps": n_steps,
            "peak_contact_force": peak_contact,
            "max_penetration": max_penetration,
            "peak_acceleration": peak_acc,
            "peak_von_mises": peak_vm,
            "final_kinetic_energy": float(self.kinetic_energy()),
            "final_strain_energy": float(self.strain_energy()),
            "histories": {
                "time": np.asarray(hist_t, dtype=np.float64),
                "contact_force": np.asarray(hist_contact, dtype=np.float64),
                "penetration": np.asarray(hist_pen, dtype=np.float64),
                "max_von_mises": (
                    np.asarray(hist_vm, dtype=np.float64)
                    if observe_stress else None),
                "kinetic_energy": np.asarray(hist_ke, dtype=np.float64),
                "strain_energy": np.asarray(hist_se, dtype=np.float64),
                "peak_acceleration": np.asarray(hist_acc, dtype=np.float64),
                "active_contact_nodes": np.asarray(hist_active, dtype=np.int32),
            },
        }

    def run_drop_to_plane_final_state(
        self,
        *,
        point=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        stiffness=1.0e6,
        damping=0.0,
        friction=0.0,
        friction_regularization_mps=1.0e-3,
        impact_velocity_mps=0.0,
        gravity=(0.0, 0.0, -9.81),
        dt,
        steps,
        initialize_velocity=True,
        contact_nodes=None,
    ):
        """Advance a plane-impact case and retain only exact final U/V.

        This is the minimum-semantic-output path used by the performance
        benchmark.  It intentionally performs the same host plane-contact
        evaluation and ``step`` update as :meth:`run_drop_to_plane`, while
        omitting observer stress/energy pulls, histories, and peak reduction.
        It is not a different contact or integration formulation.
        """
        self._require_synchronous_api()

        target_normal = _unit_host(normal, name="normal")
        _vec3_host(point, name="point")
        gravity_vec = _vec3_host(gravity, name="gravity")
        step_dt = float(dt)
        n_steps = int(steps)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError("dt must be positive and finite")
        if n_steps < 1:
            raise ValueError("steps must be >= 1")
        contact_damping = float(damping)
        contact_friction = float(friction)
        contact_friction_reg = float(friction_regularization_mps)
        if contact_damping < 0.0:
            raise ValueError("contact damping must be >= 0")
        if contact_friction < 0.0:
            raise ValueError("contact friction must be >= 0")
        if contact_friction_reg <= 0.0:
            raise ValueError("friction_regularization_mps must be positive")
        stiffness_array = np.asarray(stiffness, dtype=np.float64)
        contact_stiffness = (
            float(stiffness_array)
            if stiffness_array.ndim == 0
            else np.ascontiguousarray(stiffness_array)
        )
        if initialize_velocity:
            speed = float(impact_velocity_mps)
            if not math.isfinite(speed) or speed < 0.0:
                raise ValueError("impact_velocity_mps must be finite and >= 0")
            velocity = np.broadcast_to(
                -target_normal * speed, (self.n_node, 3)).copy()
            self.set_velocity(velocity)

        masses = self.m_node.numpy().astype(np.float64)
        force_dtype = (
            np.float64 if self.mass_precision == "float64" else np.float32)
        contact_calls = 0
        # Exclude pending initialization work, then include completion of the
        # final integration kernel.  Without both synchronization points an
        # asynchronous device could move work across the advertised K0
        # boundary and make the loop timer systematically optimistic.
        wp.synchronize_device(self.device)
        integration_started = time.perf_counter()
        for _ in range(n_steps):
            positions = self.positions()
            velocity = self.velocities().astype(np.float64)
            contact = self.rigid_plane_contact(
                point=point,
                normal=target_normal,
                stiffness=contact_stiffness,
                damping=contact_damping,
                friction=contact_friction,
                friction_regularization_mps=contact_friction_reg,
                positions=positions,
                velocities=velocity,
                node_indices=contact_nodes,
            )
            contact_calls += 1
            external = (
                masses[:, None] * gravity_vec[None, :] + contact["forces"])
            self.step(step_dt, f_ext=external.astype(force_dtype))
        wp.synchronize_device(self.device)
        integration_loop_wall_s = time.perf_counter() - integration_started

        final_positions = self.positions().astype(np.float64)
        final_velocity = self.velocities().astype(np.float64)

        return {
            "dt": step_dt,
            "steps": n_steps,
            "contact_calls": contact_calls,
            "integration_loop_wall_s": integration_loop_wall_s,
            "final_positions": final_positions,
            "final_displacement": final_positions - self._X_host,
            "final_velocity": final_velocity,
        }

    # ----------------------------------------------------------------------
    # boundary conditions
    # ----------------------------------------------------------------------
    def set_velocity(self, vel):
        """Set the whole nodal velocity field (n_node, 3). Fixed nodes are
        forced to zero (top priority). (For a prescribed-velocity *boundary*
        on a subset, use set_driven_velocity.)"""
        self._require_synchronous_api()
        v = np.ascontiguousarray(vel, dtype=np.float32)
        if v.shape != (self.n_node, 3):
            raise ValueError("velocity must be (n_node, 3)")
        if not np.all(np.isfinite(v)):
            raise ValueError("velocity must be finite")
        v[self._fixed_host] = 0.0
        self.v = wp.array(v, dtype=wp.vec3, device=self.device)

    def set_displacement(self, disp):
        """Set node positions from a displacement field: x = X + disp.
        The supplied displacement stays float64; x is a float32 cache.
        Fixed nodes are clamped to their reference position (top priority)."""
        self._require_synchronous_api()
        d = np.ascontiguousarray(disp, dtype=np.float64).copy()
        if d.shape != (self.n_node, 3):
            raise ValueError("displacement must be (n_node, 3)")
        if not np.all(np.isfinite(d)):
            raise ValueError("displacement must be finite")
        d[self._fixed_host] = 0.0
        absolute = self._X_host + d
        self._validate_corotational_positions(absolute)
        candidate_u = wp.array(d, dtype=wp.vec3d, device=self.device)
        self._validate_corotational_device_state(candidate_u, stage="set_displacement")
        centered = (absolute - self._origin).astype(np.float32)
        self._position_offset_host = np.zeros(3, dtype=np.float64)
        self._position_offset.zero_()
        self.x = wp.array(centered, dtype=wp.vec3, device=self.device)
        self.u = candidate_u

    def set_driven_velocity(self, nodes, vel):
        """Prescribe a constant velocity on `nodes` (driven boundary).

        The nodes are masked out of the force-driven velocity update, so
        they advect at this fixed velocity (x += dt*vel) until changed.
        Fixed nodes cannot be driven (BC precedence fixed > driven)."""
        self._require_synchronous_api()
        nodes = np.asarray(list(nodes), dtype=np.int64)
        if nodes.size and (nodes.min() < 0 or nodes.max() >= self.n_node):
            raise ValueError("driven node index out of range (no negatives)")
        if np.any(self._fixed_host[nodes]):
            raise ValueError("cannot drive a fixed node (BC precedence)")
        vel = np.asarray(vel, dtype=np.float32)
        vnp = self.v.numpy()
        vnp[nodes] = vel
        self.v = wp.array(vnp, dtype=wp.vec3, device=self.device)
        self._free_mask_host[nodes] = 0.0
        self.free_mask = wp.array(self._free_mask_host.astype(np.float32),
                                  dtype=wp.float32, device=self.device)

    # ----------------------------------------------------------------------
    # diagnostics (small host readbacks — keep out of hot loops)
    # ----------------------------------------------------------------------
    def positions(self):
        """Absolute coordinates from the float32 cache plus the origin.

        For a full-precision state round trip use displacements() with
        set_displacement(); this cached position readback is not lossless.
        """
        self._require_synchronous_api()
        return self.x.numpy().astype(np.float64) + self._origin

    def velocities(self):
        self._require_synchronous_api()
        return self.v.numpy()

    def displacements(self):
        self._require_synchronous_api()
        return self.u.numpy().astype(np.float64) + self._position_offset_host

    def deformation_jacobians(self, positions=None):
        """Per-element ``det(F)`` for host-side validity diagnostics."""
        self._require_synchronous_api()
        pos = self.positions() if positions is None else np.asarray(
            positions, dtype=np.float64)
        if pos.shape != (self.n_node, 3):
            raise ValueError("positions must be (n_node, 3)")
        if not np.all(np.isfinite(pos)):
            raise ValueError("positions must be finite")
        element_positions = pos[self._conn_host]
        deformation_gradient = np.einsum(
            "eai,eaj->eij",
            element_positions,
            self._grad_N_host,
            optimize=True,
        )
        return np.linalg.det(deformation_gradient)

    def minimum_deformation_jacobian(self):
        self._require_synchronous_api()
        return float(np.min(self.deformation_jacobians()))

    def minimum_runtime_deformation_jacobian(self):
        """Minimum finite ``det(F)`` observed by corotational step guards."""
        self._require_synchronous_api()
        if self.kinematics != "corotational":
            return self.minimum_deformation_jacobian()
        return float(self._corotational_runtime_minimum_jacobian.numpy()[0])

    def _validate_corotational_positions(self, positions):
        if self.kinematics != "corotational":
            return
        jacobians = self.deformation_jacobians(positions)
        if np.any(jacobians < COROTATIONAL_JACOBIAN_MIN):
            raise ValueError(
                "corotational state requires positive deformation Jacobians >= "
                f"{COROTATIONAL_JACOBIAN_MIN:g}")

    @property
    def displacement(self):
        """Nodal integrated displacement field, shape ``(n_node, 3)``."""
        self._require_synchronous_api()
        return self.displacements()

    def node_disp(self, i):
        self._require_synchronous_api()
        return self.u.numpy()[i].astype(np.float64) + self._position_offset_host

    def internal_force(self):
        """Assembled internal nodal force for the current state (vec3 array).

        Recomputes f_int from x without advancing time (used by the patch
        test for the constant-stress self-equilibrium check)."""
        self._require_synchronous_api()
        if self.kinematics == "corotational":
            self._reset_corotational_monitor()
            self._launch_corotational_internal_force(self.u)
            self._raise_corotational_failure(0, "internal_force")
        else:
            wp.launch(_element_internal_force, dim=self.n_elem,
                      inputs=[self.u, self.conn, self.grad_N, self.vol,
                              self.lam_elem, self.mu_elem, self.fe],
                      device=self.device)
        wp.launch(_gather_node_force, dim=self.n_node,
                  inputs=[self.ne_ptr, self.ne_elem, self.ne_local,
                          self.fe, self.f_int],
                  device=self.device)
        return self.f_int.numpy()

    def element_stresses(self):
        """Per-element Cauchy stress tensor, shape (n_elem, 3, 3)."""
        self._require_synchronous_api()
        self._validate_corotational_device_state(
            self.u, stage="element_stresses")
        corotational = self.kinematics == "corotational"
        kernel = _element_corotational_stress if corotational else _element_stress
        gradients = self._corotational_grad_N if corotational else self.grad_N
        wp.launch(kernel, dim=self.n_elem,
                  inputs=[self.u, self.conn, gradients,
                          self.lam_elem, self.mu_elem, self._kinematics_mode,
                          self._sig],
                  device=self.device)
        return self._sig.numpy()

    def kinetic_energy(self):
        self._require_synchronous_api()
        kernel = (
            _node_kinetic_energy_mass64
            if self.mass_precision == "float64"
            else _node_kinetic_energy
        )
        wp.launch(kernel, dim=self.n_node,
                  inputs=[self.v, self.m_node, self._ke], device=self.device)
        return float(np.sum(self._ke.numpy(), dtype=np.float64))

    def strain_energy(self):
        self._require_synchronous_api()
        self._validate_corotational_device_state(self.u, stage="strain_energy")
        corotational = self.kinematics == "corotational"
        kernel = _elem_corotational_strain_energy if corotational else _elem_strain_energy
        gradients = self._corotational_grad_N if corotational else self.grad_N
        wp.launch(kernel, dim=self.n_elem,
                  inputs=[self.u, self.conn, gradients, self.vol,
                          self.lam_elem, self.mu_elem, self._kinematics_mode,
                          self._pe],
                  device=self.device)
        return float(np.sum(self._pe.numpy(), dtype=np.float64))

    def total_energy(self):
        """KE(v^{n+1/2}) + PE(x^n): the raw staggered energy. Oscillates at
        O(omega*dt) about the conserved value (use total_energy_sync for the
        true invariant)."""
        self._require_synchronous_api()
        return self.kinetic_energy() + self.strain_energy()

    def total_energy_sync(self, dt, f_ext=None):
        """Total energy with velocity synchronized to the current position
        time level estimate: v_sync = v_stored + dt/2 * a(x). This is a
        legacy diagnostic, not a correction of the full-kick startup. For a
        properly initialized staggered state it removes the O(dt)
        leapfrog staggering artifact, leaving only the true bounded O(dt^2)
        energy variation of the central-difference scheme. Diagnostic-only
        (host readbacks); the hot loop never calls it."""
        self._require_synchronous_api()
        fext = self._resolve_f_ext(f_ext).numpy().reshape(self.n_node, 3)
        fint = self.internal_force()
        v = self.v.numpy()
        minv = self.m_inv.numpy()[:, None]
        fm = self._free_mask_host[:, None]
        a = minv * (fext - fint - self.damping * v)
        v_sync = v + 0.5 * dt * a * fm
        m = self.m_node.numpy()
        ke = 0.5 * float(np.sum(m * np.sum(v_sync.astype(np.float64) ** 2, axis=1)))
        return ke + self.strain_energy()

    def set_state(self, x=None, v=None):
        """Overwrite current positions / velocities (host arrays).

        ``x`` is given in absolute coordinates and stored in the internal
        centroid frame (see __init__). Displacement is computed from the
        original float64 reference before quantizing the position cache."""
        self._require_synchronous_api()
        if x is not None:
            absolute = np.ascontiguousarray(x, np.float64).copy()
            if absolute.shape != (self.n_node, 3):
                raise ValueError("x must be (n_node, 3)")
            if not np.all(np.isfinite(absolute)):
                raise ValueError("x must be finite")
            absolute[self._fixed_host] = self._X_host[self._fixed_host]
            self._validate_corotational_positions(absolute)
            displacement = absolute - self._X_host
            candidate_u = wp.array(displacement, dtype=wp.vec3d, device=self.device)
            self._validate_corotational_device_state(candidate_u, stage="set_state")
            xc = absolute - self._origin
            self.x = wp.array(xc.astype(np.float32),
                              dtype=wp.vec3, device=self.device)
            # Preserve the supplied state before quantizing the position cache.
            self._position_offset_host = np.zeros(3, dtype=np.float64)
            self._position_offset.zero_()
            self.u = candidate_u
        if v is not None:
            vv = np.ascontiguousarray(v, np.float32)
            if vv.shape != (self.n_node, 3):
                raise ValueError("v must be (n_node, 3)")
            if not np.all(np.isfinite(vv)):
                raise ValueError("v must be finite")
            vv[self._fixed_host] = 0.0
            self.v = wp.array(vv, dtype=wp.vec3, device=self.device)
