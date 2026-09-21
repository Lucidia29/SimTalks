"""On-demand native element observations for an accepted resident state.

These fields use the existing elastic law in FP64 and do not modify dynamics.
The force assembly still stores FP32 element forces; observing a stress in FP64
does not upgrade those forces or the FP32 material/volume parameters.
"""
import numpy as np
import warp as wp
from .fem_explicit import (
    _corotational_deformation_gradient, _proper_polar_rotation64, _identity33d,
)


@wp.kernel
def _fields(
    u: wp.array(dtype=wp.vec3d), conn: wp.array2d(dtype=wp.int32),
    grad: wp.array2d(dtype=wp.vec3d), vol: wp.array(dtype=float),
    lam: wp.array(dtype=float), mu: wp.array(dtype=float),
    deformation: wp.array(dtype=wp.mat33d), rotation: wp.array(dtype=wp.mat33d),
    strain: wp.array(dtype=wp.mat33d), piola: wp.array(dtype=wp.mat33d),
    cauchy: wp.array(dtype=wp.mat33d), jacobian: wp.array(dtype=wp.float64),
    energy: wp.array(dtype=wp.float64), reference_volume: wp.array(dtype=wp.float64),
    current_volume: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    F = _corotational_deformation_gradient(u, conn, grad, e)
    R = _proper_polar_rotation64(F)
    U = wp.float64(0.5) * (wp.transpose(R)*F + wp.transpose(F)*R)
    eps = U - _identity33d()
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    # T is conjugate to U-I (Biot stress), not second Piola stress.
    T = wp.float64(lam[e])*tr*_identity33d() + wp.float64(2.)*wp.float64(mu[e])*eps
    P = R*T
    J = wp.determinant(F)
    sigma = P*wp.transpose(F)/J
    sigma = wp.float64(0.5)*(sigma + wp.transpose(sigma))
    V = wp.float64(vol[e])
    deformation[e] = F
    rotation[e] = R
    strain[e] = eps
    piola[e] = P
    cauchy[e] = sigma
    jacobian[e] = J
    energy[e] = wp.float64(0.5)*V*wp.ddot(T, eps)
    reference_volume[e] = V
    current_volume[e] = V*J


def element_fields(stepper):
    """Return independent NumPy arrays at a checked accepted position time.

    All elements are observed in connectivity order, without nodal averaging.
    Allocation and host readback occur here, never automatically in step().
    """
    if stepper._pending_dt is not None:
        raise RuntimeError("element fields require an accepted step boundary")
    stepper._validate(stepper._force_array(None))
    clock = stepper.time_state()
    s = stepper.solid
    matrix_names = ("deformation_gradient", "rotation", "corotated_strain",
                    "first_piola_pa", "cauchy_stress_pa")
    scalar_names = ("jacobian", "strain_energy_j", "reference_volume_m3",
                    "current_volume_m3")
    arrays = {name: wp.empty(s.n_elem, dtype=wp.mat33d, device=stepper.device)
              for name in matrix_names}
    arrays.update({name: wp.empty(s.n_elem, dtype=wp.float64, device=stepper.device)
                   for name in scalar_names})
    wp.launch(_fields, s.n_elem, inputs=[
        s.u, s.conn, s._corotational_grad_N, s.vol, s.lam_elem, s.mu_elem,
        *[arrays[k] for k in matrix_names + scalar_names]], device=stepper.device)
    result = {k: a.numpy() for k, a in arrays.items()}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError("nonfinite resident element observation")
    result.update(
        time_s=clock["position_time_s"], step_index=clock["step_index"],
        time_scheme=clock["time_scheme"], stress_measure="Cauchy",
        stress_frame="global_cartesian", element_order="solid.conn",
        field_precision="float64", material_parameter_precision="float32",
        stored_force_precision="float32",
    )
    return result
