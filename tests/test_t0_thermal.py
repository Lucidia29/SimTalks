"""T0-11/T0-12 gate tests — contact heat conduction vs analytic solutions.

References (public literature only):
  T0-11: constriction conductance H = 4 a k_i k_j/(k_i+k_j),
         a = sqrt(R_eff delta); same-material limit H = 2 k_s a.
         Batchelor & O'Brien, Proc. R. Soc. Lond. A 355 (1977).
         Two lumped capacities: dDT/dt = -H (1/C0 + 1/C1) DT, so
         DT(t) = DT0 exp(-t/tau), tau = 1/(H (1/C0 + 1/C1)).
  T0-12: 1D chain of equal spheres, ends held at fixed temperature.
         Continuum rod steady state: linear profile; conducted flux
         Q = H (T_hot - T_cold)/(N-1) link-uniform.
  Audit: adiabatic system conserves total sensible heat sum C_i T_i and
         obeys the discrete maximum principle under a stable dt.
"""

import math

import numpy as np

from simtalks.particle.engine import DEMSolver
from simtalks.fields.thermal import ThermalField

RHO = 2500.0
R = 0.01
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO   # 1.04720e-2 kg
CP = 500.0
CAP = MASS * CP                           # 5.23599 J/K
K_S = 50.0
DELTA = 2.0e-4                            # overlap: a = sqrt(R/2*delta) = 1e-3
A_CONTACT = math.sqrt(0.5 * R * DELTA)


def _static_sim(positions, materials=None, mat=None):
    """Mechanically inert skeleton: sim.step is never called, only the
    particle arrays and hash grid are used by the thermal field."""
    x = np.asarray(positions, dtype=np.float64)
    n = len(x)
    sim = DEMSolver(open_faces=(False,) * 6,
                 n=n, radius=R, mass=MASS,
                 box_lo=(0.0, 0.0, 0.0), box_hi=(4.0, 4.0, 4.0),
                 model="linear", kn=1e5,
                 materials=materials, mat=mat,
                 gravity=(0.0, 0.0, 0.0))
    sim.set_state(x=x, v=np.zeros((n, 3)))
    return sim


def test_t0_11_two_sphere_conduction():
    """Two equal spheres, same material: H = 2 k_s a, DT decays with
    tau = C/(2H); mean temperature is invariant."""
    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]])
    field = ThermalField(sim, k_s=K_S, c_p=CP)
    field.set_temperature([300.0, 400.0])

    h_ana = 2.0 * K_S * A_CONTACT                    # 0.1 W/K
    tau = CAP / (2.0 * h_ana)                        # 26.18 s
    dt = tau / 2000.0
    for _ in range(2000):                            # t = tau
        field.step(dt)

    t = field.get_temperature()
    dt_num = t[1] - t[0]
    dt_ana = 100.0 * math.exp(-1.0)
    assert abs(dt_num / dt_ana - 1.0) < 0.01
    # mean (== total energy for equal capacities) invariant
    assert abs(0.5 * (t[0] + t[1]) - 350.0) < 0.01
    # per-particle values
    assert abs(t[0] - (350.0 - 0.5 * dt_ana)) < 0.5 * dt_ana * 0.01
    assert abs(t[1] - (350.0 + 0.5 * dt_ana)) < 0.5 * dt_ana * 0.01


def test_t0_11_dissimilar_materials():
    """k0 != k1: H = 4 a k0 k1/(k0+k1) via the pair table."""
    k0, k1 = 50.0, 100.0
    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]],
                      materials=[{"kn": 1e5}, {"kn": 1e5}], mat=[0, 1])
    field = ThermalField(sim, k_s=[k0, k1], c_p=CP)
    field.set_temperature([300.0, 400.0])

    h_ana = 4.0 * A_CONTACT * k0 * k1 / (k0 + k1)    # 0.13333 W/K
    tau = 1.0 / (h_ana * (2.0 / CAP))
    dt = tau / 2000.0
    for _ in range(2000):
        field.step(dt)

    t = field.get_temperature()
    assert abs((t[1] - t[0]) / (100.0 * math.exp(-1.0)) - 1.0) < 0.01


def test_t0_11_interface_resistance():
    """R_c halves the conductance when R_c = 1/k_eq (legacy-compatible
    series-resistance knob): H = 4 a / (1/k_eq + R_c)."""
    rc = 2.0 / K_S                                   # = 1/k_eq, k_eq = k/2
    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]])
    field = ThermalField(sim, k_s=K_S, c_p=CP, contact_resistance=rc)
    field.set_temperature([300.0, 400.0])

    h_ana = 0.5 * (2.0 * K_S * A_CONTACT)            # 0.05 W/K
    tau = CAP / (2.0 * h_ana)
    dt = tau / 2000.0
    for _ in range(2000):
        field.step(dt)

    t = field.get_temperature()
    assert abs((t[1] - t[0]) / (100.0 * math.exp(-1.0)) - 1.0) < 0.01


def test_t0_12_chain_steady_state():
    """12-sphere chain, ends held at 400/300 K: steady profile matches the
    continuum rod (linear in position) and the conducted flux matches
    Q = H DT/(N-1) on every link."""
    n = 12
    s = 2.0 * R - DELTA
    sim = _static_sim([[1.0 + i * s, 1.0, 1.0] for i in range(n)])
    field = ThermalField(sim, k_s=K_S, c_p=CP, t_init=350.0)
    field.fix_temperature([0, n - 1], values=[400.0, 300.0])

    dt = field.stable_dt()                           # 0.5*C/(2H) ~ 13 s
    assert 1.0 < dt < 30.0
    # slowest interior mode: tau = C / (2H (1-cos(pi/11))) ~ 646 s
    h_ana = 2.0 * K_S * A_CONTACT
    tau_slow = CAP / (2.0 * h_ana * (1.0 - math.cos(math.pi / (n - 1))))
    n_steps = int(8.0 * tau_slow / dt) + 1
    for _ in range(n_steps):
        field.step(dt)

    t = field.get_temperature().astype(np.float64)
    profile = 400.0 + (300.0 - 400.0) * np.arange(n) / (n - 1)
    assert np.max(np.abs(t - profile)) / 100.0 < 0.02   # T0-12 gate: <2%

    # steady conducted flux through the hot end vs continuum value
    q_ana = h_ana * 100.0 / (n - 1)                  # 0.909 W
    q = field.heat_rate()
    assert abs(-q[0] / q_ana - 1.0) < 0.02
    assert abs(q[n - 1] / q_ana - 1.0) < 0.02
    # interior nodes are flux-balanced at steady state
    assert np.max(np.abs(q[1:-1])) < 0.02 * q_ana


def test_thermal_energy_audit_adiabatic():
    """Adiabatic 8-chain with random temperatures: total sensible heat is
    conserved, the discrete maximum principle holds, and the system
    equilibrates to the capacity-weighted mean."""
    n = 8
    s = 2.0 * R - DELTA
    sim = _static_sim([[1.0 + i * s, 1.0, 1.0] for i in range(n)])
    field = ThermalField(sim, k_s=K_S, c_p=CP)
    rng = np.random.default_rng(2026)
    t0 = 300.0 + 100.0 * rng.random(n)
    field.set_temperature(t0)

    e0 = field.thermal_energy()
    lo, hi = t0.min(), t0.max()
    dt = field.stable_dt()
    for _ in range(2000):
        field.step(dt)

    t = field.get_temperature().astype(np.float64)
    # energy audit (fp32 state, fp64 audit): drift below 2e-5 relative
    assert abs(field.thermal_energy() / e0 - 1.0) < 2e-5
    # maximum principle under a stable dt
    span = hi - lo
    assert t.min() >= lo - 1e-3 * span
    assert t.max() <= hi + 1e-3 * span
    # long-time limit: capacity-weighted mean (uniform capacities)
    assert np.max(np.abs(t - t0.mean())) < 1e-3 * span


def test_no_contact_no_flux():
    """Separated spheres exchange nothing: temperatures are bit-identical
    after stepping and the stability bound reports no constraint."""
    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R + 0.005, 1.0, 1.0]])
    field = ThermalField(sim, k_s=K_S, c_p=CP)
    field.set_temperature([300.0, 400.0])
    t0 = field.get_temperature().copy()

    assert field.stable_dt() == math.inf
    for _ in range(50):
        field.step(1.0)
    assert np.array_equal(field.get_temperature(), t0)


def test_thermal_as_field_plugin():
    """Attached mode: the same two-sphere decay as T0-11, but conduction is
    advanced INSIDE sim.step through the FieldPlugin post_integrate hook
    (frozen contact pair, grid reused from the mechanical step)."""
    from simtalks.particle.engine import FIX_TRANSLATION, FIX_ROTATION

    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]])
    sim.set_state(x=[[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]],
                  v=np.zeros((2, 3)),
                  flags=[FIX_TRANSLATION | FIX_ROTATION] * 2)
    field = ThermalField(sim, k_s=K_S, c_p=CP)
    sim.attach_plugin(field)
    field.set_temperature([300.0, 400.0])

    # canonical field alias registered and kept fresh across set_temperature
    assert sim.temperature is field.temp
    assert "temperature" in sim._field_names

    h_ana = 2.0 * K_S * A_CONTACT
    tau = CAP / (2.0 * h_ana)
    dt = tau / 2000.0
    for _ in range(2000):                            # t = tau, mechanics on
        sim.step(dt)

    t = field.get_temperature()
    assert abs((t[1] - t[0]) / (100.0 * math.exp(-1.0)) - 1.0) < 0.01
    assert abs(0.5 * (t[0] + t[1]) - 350.0) < 0.01
    # the frozen pair did not move
    assert float(np.abs(sim.v.numpy()).max()) == 0.0


def test_thermal_three_stage_hooks():
    """The plugin splits conduction across the two hook points: post_force
    computes the heat rate (qdot) from the current field, post_integrate
    consumes it.  Verify each hook does its own phase in isolation."""
    sim = _static_sim([[1.0, 1.0, 1.0], [1.0 + 2.0 * R - DELTA, 1.0, 1.0]])
    field = ThermalField(sim, k_s=K_S, c_p=CP)
    field.register_fields(sim)                     # attach without stepping
    field.set_temperature([300.0, 400.0])

    # grid must exist for the heat-rate query; mechanical step normally
    # builds it -- do it once by hand here since we call the hooks directly
    sim.grid.build(points=sim.x, radius=2.0 * sim.max_radius)

    # post_force computes the flux; the cold particle gains, hot loses
    assert np.allclose(field.heat_rate(), 0.0)
    field.post_force(sim, 1e-3)
    q = field.heat_rate()
    assert q[0] > 0.0 and q[1] < 0.0
    assert abs(q[0] + q[1]) < 1e-9 * abs(q[0])     # antisymmetric pair

    # temperature unchanged until post_integrate runs
    assert np.array_equal(field.get_temperature(), np.float32([300.0, 400.0]))
    t_before = field.get_temperature().copy()
    field.post_integrate(sim, 1e-3)
    t_after = field.get_temperature()
    assert t_after[0] > t_before[0] and t_after[1] < t_before[1]
