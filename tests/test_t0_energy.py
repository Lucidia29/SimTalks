"""T0-7 energy conservation / T0-8 momentum & angular momentum conservation.

T0-7: undamped, frictionless elastic system (Hertz, beta=0, mu=0) — total
mechanical energy sampled in free-flight states must be conserved.
Symplectic-Euler energy oscillates O(dt) *during* contact, so the gate
compares free-flight samples only (pe_contact ~ 0) and additionally bounds
the in-contact excursion.

T0-8: two-sphere oblique frictional collision in free space — internal
forces only, so linear momentum and angular momentum about the COM are
conserved even while friction converts translation into spin.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
E_STAR = 1e7


def test_t0_7_energy_conservation_elastic():
    sim = DEMSolver(open_faces=(False,) * 6, 
        n=4, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(0.08, 0.08, 0.08),
        model="hertz", e_star=E_STAR, beta=0.0, mu=0.0,
        gravity=(0.0, 0.0, 0.0),
    )
    x = [[0.020, 0.020, 0.020],
         [0.060, 0.025, 0.020],
         [0.025, 0.060, 0.055],
         [0.060, 0.060, 0.060]]
    v = [[0.9, 0.3, 0.2],
         [-0.7, 0.4, -0.3],
         [0.2, -0.8, 0.4],
         [-0.3, -0.2, -0.9]]
    sim.set_state(x=x, v=v)

    dt = 4e-6
    e0 = sim.energy()["total"]
    free, excursion = [], 0.0
    for s in range(30000):
        sim.step(dt)
        if (s + 1) % 50 == 0:
            e = sim.energy()
            excursion = max(excursion, abs(e["total"] - e0) / e0)
            if e["pe_contact"] < 1e-4 * e0:
                free.append(e["total"])

    free = np.array(free)
    assert len(free) > 50, "too few free-flight samples"
    drift = (free.max() - free.min()) / e0
    assert drift < 1e-3, f"free-flight energy drift {drift:.2e}"
    assert excursion < 2e-2, f"in-contact energy excursion {excursion:.2e}"


def test_t0_8_momentum_and_angular_momentum():
    sim = DEMSolver(open_faces=(False,) * 6, 
        n=2, radius=R, mass=MASS,
        box_lo=(0.0, 0.0, 0.0), box_hi=(1.0, 1.0, 1.0),
        model="hertz", e_star=E_STAR, beta=0.0, mu=0.5, ct=0.0,
        gravity=(0.0, 0.0, 0.0),
    )
    # oblique: offset by half a radius normal to the approach line
    gap = 2e-4
    off = 0.5 * R
    sim.set_state(
        x=[[0.5 - R - gap / 2, 0.5, 0.5], [0.5 + R + gap / 2, 0.5 + off, 0.5]],
        v=[[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]],
    )
    p0, l0 = sim.momentum()

    # Measure shortly after the contact ends: in free flight the fp32
    # position update (increment ~2e-6 of the stored value) accumulates a
    # quantization bias that pollutes the x-cross-v measurement linearly in
    # time — a measurement artifact, not a physics error (verified: same
    # drift with mu=0, and in-contact drift is ~2e-4 of L0).
    dt = 2e-6
    touched = False
    separated_at = None
    for s in range(4000):
        sim.step(dt)
        if separated_at is None and s % 20 == 0:
            x, _ = sim.get_state()
            d = np.linalg.norm(x[1] - x[0])
            if not touched and d < 2 * R:
                touched = True
            elif touched and d > 2 * R + 1e-5:
                separated_at = s
        if separated_at is not None and s >= separated_at + 100:
            break
    assert touched, "spheres never made contact"
    assert separated_at is not None, "collision never ended"
    p1, l1 = sim.momentum()

    # spin must actually have been generated (friction worked)
    spin = np.abs(sim.get_rotation()).max()
    assert spin > 0.1, f"expected friction-induced spin, max|w|={spin:.3f}"

    assert np.linalg.norm(p1 - p0) <= 1e-6 + 1e-5 * np.linalg.norm(
        MASS * np.array([0.5, 0, 0])), f"linear momentum drift {p1 - p0}"
    l_scale = MASS * 0.5 * off   # ~ m v lever
    assert np.linalg.norm(l1 - l0) < 2e-3 * l_scale, (
        f"angular momentum drift {np.linalg.norm(l1 - l0):.3e} "
        f"vs scale {l_scale:.3e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
