"""Independent Analytic Reference for Rigid Contact Quadrature (Step S2).

Pure math implementation (no mesh, no external dependencies, no worker
clipping).
"""

import math


def contact_flat(
    delta: float,
    Lx: float = 0.02,
    Ly: float = 0.01,
    Lz: float = 0.01,
    kappa: float = 8e8,
) -> tuple[float, float]:
  """Exact continuum contact force and energy for flat rigid block.

  Integrates the penalty functional over bottom face and 4 submerged side
  strips.
  """
  if delta <= 0.0:
    return 0.0, 0.0
  if delta > Ly:
    raise ValueError(f"Penetration delta={delta} exceeds block height Ly={Ly}")

  # Bottom face contribution
  A_bottom = Lx * Lz
  F_bottom = kappa * A_bottom * delta
  U_bottom = 0.5 * kappa * A_bottom * (delta**2)

  # Submerged side strips contribution (perimeter P = 2*(Lx + Lz))
  P = 2.0 * (Lx + Lz)
  F_sides = kappa * P * 0.5 * (delta**2)
  U_sides = kappa * P * (1.0 / 6.0) * (delta**3)

  return F_bottom + F_sides, U_bottom + U_sides


def contact_tilted(
    delta: float,
    rot_order: str = "Rz_Rx",
    Lx: float = 0.02,
    Ly: float = 0.01,
    Lz: float = 0.01,
    kappa: float = 8e8,
) -> tuple[float, float]:
  """Exact continuum contact force and energy for tilted rigid block.

  Integrates over the 3 boundary faces adjoining the lowest corner.
  """
  if delta <= 0.0:
    return 0.0, 0.0

  th_z = math.radians(60.0)
  th_x = math.radians(20.0)

  if rot_order == "Rz_Rx":
    # Extrinsic matrix R = Rz(60) @ Rx(20)
    s1 = math.sin(th_z)
    s2 = math.cos(th_z) * math.cos(th_x)
    s3 = math.cos(th_z) * math.sin(th_x)
  elif rot_order == "Rx_Rz":
    # Matrix R = Rx(20) @ Rz(60)
    s1 = math.cos(th_x) * math.sin(th_z)
    s2 = math.cos(th_x) * math.cos(th_z)
    s3 = math.sin(th_x)
  else:
    raise ValueError(f"Unsupported rot_order: {rot_order}")

  # Check domain validity: triangular contact patch must remain on the 3 corner faces
  a1, a2, a3 = delta / s1, delta / s2, delta / s3
  if a1 > Lx or a2 > Ly or a3 > Lz:
    raise ValueError(
        f"Domain exceeded: patch legs ({a1:.3e}, {a2:.3e}, {a3:.3e}) exceed"
        f" block dimensions ({Lx}, {Ly}, {Lz})"
    )

  K_geom = (s1 + s2 + s3) / (s1 * s2 * s3)
  F = (kappa * (delta**3) / 6.0) * K_geom
  U = (kappa * (delta**4) / 24.0) * K_geom
  return F, U


if __name__ == "__main__":
  d_test = 100e-6  # 100 um
  F_flat, U_flat = contact_flat(d_test)
  F_tilt, U_tilt = contact_tilted(d_test, rot_order="Rz_Rx")

  # Numerical derivative check: dU/ddelta == F
  h = 1e-9
  _, U_fp = contact_flat(d_test + h)
  _, U_fm = contact_flat(d_test - h)
  dUd_flat = (U_fp - U_fm) / (2 * h)

  _, U_tp = contact_tilted(d_test + h, rot_order="Rz_Rx")
  _, U_tm = contact_tilted(d_test - h, rot_order="Rz_Rx")
  dUd_tilt = (U_tp - U_tm) / (2 * h)

  print(f"Flat 100um:   F = {F_flat:.10f} N, U = {U_flat:.16e} J")
  print(f"  dU/ddelta = {dUd_flat:.10f} N (rel diff: {abs(dUd_flat - F_flat)/F_flat:.2e})")
  print(f"Tilted 100um: F = {F_tilt:.12e} N, U = {U_tilt:.16e} J")
  print(f"  dU/ddelta = {dUd_tilt:.12e} N (rel diff: {abs(dUd_tilt - F_tilt)/F_tilt:.2e})")
