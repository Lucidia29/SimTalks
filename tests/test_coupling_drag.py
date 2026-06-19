"""T0-13: single-sphere settling terminal velocity (one-way drag coupling).

V&V rung #2 of the CFD-DEM ladder.  A single sphere in a prescribed quiescent
fluid settles under gravity + buoyancy + drag (simtalks.coupling.UniformFlowDrag
via the FieldPlugin hook); the terminal velocity is checked against analytic
references:

  - Stokes law:  v_t = (rho_p - rho_f) g d^2 / (18 mu)   (exact for the law;
    parameters chosen so Re_t ~ 0.1, i.e. the law is also physically valid);
  - Schiller-Naumann: v_t solves the implicit force balance
        3 pi mu d v (1 + 0.15 Re^0.687) = V (rho_p - rho_f) g,
    solved here independently by bisection.  Parameters give Re_t ~ 4.6 where
    the SN correction is ~43% -- the test also asserts the SN terminal velocity
    differs from the pure-Stokes value, proving the correction is live.

Note on the discrete steady state: with symplectic Euler the terminal velocity
is the exact fixed point of the velocity update (independent of dt), so the
terminal checks are tight; the transient check carries O(dt/tau) tolerance.
"""

import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver, WALLS_ALL
from simtalks.coupling import UniformFlowDrag

G = 9.81
RHO_F = 1000.0     # water
MU_F = 1.0e-3
RHO_P = 2500.0     # glass bead


def _sphere_sim(r, rho_p=RHO_P, gravity=(0.0, -G, 0.0)):
    m = 4.0 / 3.0 * math.pi * r**3 * rho_p
    sim = DEMSolver(
        n=1, radius=r, mass=m,
        box_lo=(0, 0, 0), box_hi=(0.01, 0.01, 0.01),
        model="linear", kn=1e4, cn=0.0, mu=0.0,
        open_faces=WALLS_ALL, gravity=gravity,
    )
    sim.set_state(x=[[0.005, 0.005, 0.005]], v=[[0.0, 0.0, 0.0]])
    return sim


def test_t0_13_stokes_terminal_velocity():
    r = 2.5e-5                                   # d = 50 um -> Re_t ~ 0.1
    d = 2.0 * r
    v_t = (RHO_P - RHO_F) * G * d * d / (18.0 * MU_F)
    tau = RHO_P * d * d / (18.0 * MU_F)          # Stokes relaxation time
    sim = _sphere_sim(r)
    drag = UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F, law="stokes")
    sim.attach_plugin(drag)

    dt = 1e-5
    n_tau = int(round(tau / dt))
    # transient: after one relaxation time, v ~ v_t (1 - 1/e)
    for _ in range(n_tau):
        sim.step(dt)
    v_at_tau = -sim.v.numpy()[0, 1]
    assert abs(v_at_tau - v_t * (1.0 - math.exp(-1.0))) < 0.05 * v_t, (
        f"v(tau)={v_at_tau:.4e}, expected ~{v_t * 0.632:.4e}")

    # terminal: run to 10 tau
    for _ in range(9 * n_tau):
        sim.step(dt)
    v_term = -sim.v.numpy()[0, 1]
    assert abs(v_term - v_t) < 5e-3 * v_t, (
        f"terminal v={v_term:.6e} vs Stokes v_t={v_t:.6e}")
    # physically in the Stokes regime
    re = drag.reynolds(sim)[0]
    assert re < 0.2, f"Re_t={re:.3f} not creeping flow"


def _sn_terminal_bisection(r, rho_p, rho_f, mu):
    """Independent reference: solve the SN force balance by bisection."""
    d = 2.0 * r
    weight = 4.0 / 3.0 * math.pi * r**3 * (rho_p - rho_f) * G

    def residual(v):
        re = rho_f * d * v / mu
        return 3.0 * math.pi * mu * d * v * (1.0 + 0.15 * re**0.687) - weight

    lo, hi = 1e-9, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def test_t0_13_schiller_naumann_terminal_velocity():
    r = 1.0e-4                                   # d = 200 um -> Re_t ~ 4.6
    d = 2.0 * r
    v_ref = _sn_terminal_bisection(r, RHO_P, RHO_F, MU_F)
    v_stokes = (RHO_P - RHO_F) * G * d * d / (18.0 * MU_F)
    # the SN correction must matter at this Re (else the test proves nothing)
    assert v_ref < 0.8 * v_stokes

    sim = _sphere_sim(r)
    drag = UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F, law="schiller-naumann")
    sim.attach_plugin(drag)
    tau = RHO_P * d * d / (18.0 * MU_F)
    dt = 1e-4
    steps = int(round(20.0 * tau / dt))
    for _ in range(steps):
        sim.step(dt)
    v_term = -sim.v.numpy()[0, 1]
    assert abs(v_term - v_ref) < 1e-2 * v_ref, (
        f"terminal v={v_term:.6e} vs SN bisection v_t={v_ref:.6e}")
    # Reynolds diagnostic agrees with the reference balance
    re = drag.reynolds(sim)[0]
    re_ref = RHO_F * d * v_ref / MU_F
    assert abs(re - re_ref) < 0.05 * re_ref, (re, re_ref)


def test_t0_13_neutral_buoyancy_stays_at_rest():
    r = 1.0e-4
    sim = _sphere_sim(r, rho_p=RHO_F)            # rho_p == rho_f
    drag = UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F, law="stokes")
    sim.attach_plugin(drag)
    for _ in range(200):
        sim.step(1e-4)
    v = np.linalg.norm(sim.v.numpy()[0])
    assert v < 1e-5, f"neutrally buoyant sphere drifted: |v|={v:.3e}"


def test_t0_13_relaxes_to_background_flow():
    """No gravity: particle relaxes exponentially onto a uniform stream."""
    r = 2.5e-5
    d = 2.0 * r
    u_f = 0.05
    tau = RHO_P * d * d / (18.0 * MU_F)
    sim = _sphere_sim(r, gravity=(0.0, 0.0, 0.0))
    drag = UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F,
                           v_fluid=(u_f, 0.0, 0.0), law="stokes",
                           buoyancy=False)
    sim.attach_plugin(drag)
    dt = 1e-5
    for _ in range(int(round(10.0 * tau / dt))):
        sim.step(dt)
    v = sim.v.numpy()[0]
    assert abs(v[0] - u_f) < 2e-3 * u_f, f"v_x={v[0]:.6e} vs u_f={u_f}"
    assert abs(v[1]) < 1e-8 and abs(v[2]) < 1e-8


def test_t0_13_field_registered():
    sim = _sphere_sim(1e-4)
    drag = UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F)
    sim.attach_plugin(drag)
    assert hasattr(sim, "fluid_re_p")
    assert "fluid_re_p" in sim._field_names
    with pytest.raises(ValueError):
        UniformFlowDrag(rho_f=RHO_F, mu_f=MU_F, law="newton")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
