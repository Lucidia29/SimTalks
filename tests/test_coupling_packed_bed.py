"""T0-14: packed-bed pressure drop vs the Ergun equation (quasi-1D, rung #3).

A frozen bed of spheres (FIX_TRANSLATION | FIX_ROTATION) sits in a prescribed
superficial flow.  PorousDrag1D builds the slab porosity by P2G, applies the
Gidaspow per-particle drag, accumulates the reaction into per-slab momentum
sinks, and integrates the steady locally-averaged momentum balance
(eps dp/dx = -S) into a pressure profile.  References:

  - simple-cubic lattice bed: the slab porosity is known EXACTLY, and in the
    dense (Ergun) branch the integrated pressure drop must reproduce

        dp/L = 150 mu (1-eps)^2 u_s / (eps^3 d^2)
             + 1.75 rho_f (1-eps) u_s^2 / (eps^3 d)        (Ergun 1952)

    analytically -- the comparison checks the whole P2G -> closure -> sink ->
    integration chain with no fitted quantity;
  - jittered lattice: per-slab porosity is no longer uniform; the plugin's
    pressure drop must match the slab-wise Ergun sum evaluated on the
    measured porosity profile (assembly consistency on non-uniform eps);
  - dilute lattice (eps ~ 0.9): the Wen-Yu branch force is cross-checked
    per particle against an independent float64 evaluation of the textbook
    formula (pins the second Gidaspow branch).

The bed is also stepped with the DEM loop running to prove the plugin wires
through sim.step on frozen particles (forces accumulate, nothing moves).
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, WALLS_ALL, FIX_TRANSLATION, FIX_ROTATION
from simtalks.coupling import PorousDrag1D

RHO_F = 1000.0
MU_F = 1.0e-3


def ergun_dp_dl(u_s, eps, d, rho=RHO_F, mu=MU_F):
    return (150.0 * mu * (1.0 - eps) ** 2 * u_s / (eps ** 3 * d * d)
            + 1.75 * rho * (1.0 - eps) * u_s ** 2 / (eps ** 3 * d))


def _lattice_bed(nx=6, nz=6, ny=10, r=5e-4, spacing=2.1, jitter=0.0, seed=0):
    """Simple-cubic bed along y; returns (sim, positions, a, extents)."""
    a = spacing * r
    rng = np.random.default_rng(seed)
    xs = []
    for j in range(ny):
        for i in range(nx):
            for k in range(nz):
                p = [(i + 0.5) * a, (j + 0.5) * a, (k + 0.5) * a]
                if jitter > 0.0:
                    p = list(np.array(p) + rng.uniform(-jitter * a,
                                                       jitter * a, 3))
                xs.append(p)
    n = len(xs)
    m = 4.0 / 3.0 * math.pi * r ** 3 * 2500.0
    sim = DEMSolver(
        n=n, radius=r, mass=m,
        box_lo=(0, 0, 0), box_hi=(nx * a, ny * a, nz * a),
        model="linear", kn=1e4, cn=0.0, mu=0.0,
        open_faces=WALLS_ALL, gravity=(0.0, 0.0, 0.0),
    )
    sim.set_state(x=xs, v=[[0.0, 0.0, 0.0]] * n,
                  flags=[FIX_TRANSLATION | FIX_ROTATION] * n)
    return sim, np.array(xs), a, (nx, ny, nz)


def test_t0_14_lattice_bed_matches_ergun():
    r = 5e-4
    d = 2.0 * r
    u_s = 0.01
    sim, xs, a, (nx, ny, nz) = _lattice_bed(r=r)
    H = ny * a
    eps_exact = 1.0 - (4.0 / 3.0 * math.pi * r ** 3) / a ** 3   # 0.5477
    assert eps_exact < 0.8                                       # Ergun branch

    bed = PorousDrag1D(axis=1, n_cells=ny, lo=0.0, hi=H,
                       area=nx * a * nz * a, rho_f=RHO_F, mu_f=MU_F,
                       u_superficial=u_s)
    sim.attach_plugin(bed)
    for _ in range(3):
        sim.step(1e-5)          # frozen bed: forces accumulate, nothing moves

    # porosity from P2G is exact for the aligned lattice
    eps = bed.porosity()
    assert np.allclose(eps, eps_exact, rtol=1e-5), eps
    assert bed.clamp_count() == 0

    # nothing moved
    assert float(np.abs(sim.v.numpy()).max()) == 0.0

    # integrated pressure drop vs Ergun, analytic porosity
    dp_ref = ergun_dp_dl(u_s, eps_exact, d) * H
    dp = bed.pressure_drop()
    assert abs(dp - dp_ref) < 5e-3 * dp_ref, (
        f"bed dp={dp:.4f} Pa vs Ergun {dp_ref:.4f} Pa")


def test_t0_14_jittered_bed_slabwise_consistency():
    r = 5e-4
    d = 2.0 * r
    u_s = 0.01
    # jitter must exceed 0.5a so centres actually cross slab boundaries
    # (the bed is frozen, so incidental overlaps exert no effect on the
    # drag/porosity diagnostics under test)
    sim, xs, a, (nx, ny, nz) = _lattice_bed(r=r, jitter=0.6, seed=42)
    H = ny * a
    bed = PorousDrag1D(axis=1, n_cells=ny, lo=0.0, hi=H,
                       area=nx * a * nz * a, rho_f=RHO_F, mu_f=MU_F,
                       u_superficial=u_s)
    sim.attach_plugin(bed)
    sim.step(1e-5)

    eps = bed.porosity()
    assert bed.clamp_count() == 0
    # jitter moved centres across slab boundaries -> non-uniform profile
    assert eps.std() > 1e-4

    # plugin pressure drop == slab-wise Ergun sum on the measured porosity
    dp_slabs = sum(ergun_dp_dl(u_s, float(e), d) * bed.dx for e in eps)
    dp = bed.pressure_drop()
    assert abs(dp - dp_slabs) < 5e-3 * dp_slabs, (dp, dp_slabs)

    # order-of-magnitude sanity vs the uniform bed: porosity fluctuations
    # RAISE the drop (Ergun is convex in eps -- Jensen), measured ~7% here,
    # so this is a loose bound, not the accuracy gate (that's the slab-wise
    # check above)
    eps_mean = 1.0 - (4.0 / 3.0 * math.pi * r ** 3) / a ** 3
    dp_uniform = ergun_dp_dl(u_s, eps_mean, d) * H
    assert dp_uniform < dp < 1.15 * dp_uniform


def test_t0_14_wen_yu_branch_dilute():
    r = 5e-4
    d = 2.0 * r
    u_s = 0.05
    sim, xs, a, (nx, ny, nz) = _lattice_bed(r=r, spacing=3.5)
    H = ny * a
    eps_exact = 1.0 - (4.0 / 3.0 * math.pi * r ** 3) / a ** 3
    assert eps_exact > 0.8                                       # Wen-Yu branch

    bed = PorousDrag1D(axis=1, n_cells=ny, lo=0.0, hi=H,
                       area=nx * a * nz * a, rho_f=RHO_F, mu_f=MU_F,
                       u_superficial=u_s)
    sim.attach_plugin(bed)
    sim.step(1e-5)
    assert np.allclose(bed.porosity(), eps_exact, rtol=1e-5)

    # independent float64 Wen-Yu reference for one particle
    urel = u_s / eps_exact
    re = eps_exact * RHO_F * d * urel / MU_F
    cd = 24.0 / re * (1.0 + 0.15 * re ** 0.687) if re < 1000.0 else 0.44
    beta = (0.75 * cd * eps_exact * (1.0 - eps_exact) * RHO_F * urel / d
            * eps_exact ** -2.65)
    vp = 4.0 / 3.0 * math.pi * r ** 3
    f_ref = beta * vp / (1.0 - eps_exact) * urel

    # total sink = n_particles * per-particle axial force
    n = len(xs)
    total = float(np.sum(bed.momentum_sink()) * bed.v_cell)
    assert abs(total - n * f_ref) < 5e-3 * n * f_ref, (total, n * f_ref)


def test_t0_14_bad_config_rejected():
    with pytest.raises(ValueError):
        PorousDrag1D(axis=3, n_cells=10, lo=0, hi=1, area=1,
                     rho_f=RHO_F, mu_f=MU_F, u_superficial=0.01)
    with pytest.raises(ValueError):
        PorousDrag1D(axis=0, n_cells=10, lo=1, hi=0, area=1,
                     rho_f=RHO_F, mu_f=MU_F, u_superficial=0.01)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
