"""V&V for the completed potential-energy audit in DEMSolver.energy().

energy() now reports four PE buckets so a closed system conserves total energy:
  pe_contact   (now includes the hertz_md tangential term)
  pe_capillary (liquid-bridge, exact conservative potential)        [NEW]
  pe_bond      (parallel-bond elastic, 0.5 F^2/k, exact)            [NEW]

Each term gets an independent analytic anchor plus a conservation test:
  - bond:      0.5 k delta^2 from measured stretch; bonded pair oscillation
               conserves ke + pe_contact + pe_bond.
  - capillary: pe kernel vs an independent trapezoid integral of the FORCE
               kernel (two separate code paths); released pair converts the
               potential drop into kinetic energy exactly.
  - md:        no-slip limit pe == 0.5 T^2/kt == 0.5 kt delta^2.

Honest-labelling note (provenance #21): bond/capillary terms are exact;
the hertz_md tangential PE is a partial-slip approximation, exact only in the
no-slip limit tested here.
"""
import math

import numpy as np
import pytest
import warp as wp

from simtalks.particle.engine import DEMSolver

RHO = 2500.0


def _mass(r):
    return RHO * 4.0 / 3.0 * math.pi * r ** 3


# ---------------------------------------------------------------------------
# bond elastic PE
# ---------------------------------------------------------------------------

def _bonded_pair(r=0.01, knb=1e8, ksb=4e7, rest_gap=0.0):
    m = _mass(r)
    sim = DEMSolver(n=2, radius=r, mass=m, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model="linear", kn=1e6, cn=0.0, kt=1e6, ct=0.0, mu=0.0,
                 bond_kn=knb, bond_ks=ksb, bond_sigma_c=1e30, bond_tau_c=1e30,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0))
    d0 = 2.0 * r + rest_gap
    sim.set_state(x=[[-d0 / 2.0, 0, 0], [d0 / 2.0, 0, 0]],
                  v=[[0, 0, 0], [0, 0, 0]])
    sim.bond_particles(gap_factor=0.1)
    return sim, r, knb


def test_bond_axial_pe_balance_and_formula():
    """Load a bond in pure tension; near max stretch verify two things:
      (a) energy balance ke + pe_bond == the known input KE0 = m V^2 (no
          contact in tension, no gravity/damping) — anchors pe_bond MAGNITUDE
          to an independently known energy, tight;
      (b) pe_bond == 0.5 fn^2 / k_axial (single bond, both sides summed) —
          anchors the kernel's energy FORMULA to the reported bond force.
    """
    r = 0.01
    sim, _, knb = _bonded_pair(rest_gap=0.0)
    m = _mass(r)
    V = 0.03
    ke0 = m * V * V                              # 2 * 0.5 m V^2
    sim.set_state(x=sim.get_state()[0], v=[[-V, 0, 0], [V, 0, 0]])
    rb = sim.bond_lambda * r
    k_axial = knb * math.pi * rb * rb
    prev_vrel = 2.0 * V
    e = None
    for _ in range(2000):
        sim.step(1e-6)
        v = sim.get_state()[1]
        vrel = float(v[1][0] - v[0][0])
        if vrel <= 0.0 and prev_vrel > 0.0:      # max-stretch turning point
            e = sim.energy()
            break
        prev_vrel = vrel
    assert e is not None, "never reached the turning point"
    fn = abs(float(sim.b_fn.numpy()[0][0]))
    assert e["ke"] + e["pe_bond"] == pytest.approx(ke0, rel=3e-3)   # (a)
    assert e["pe_bond"] == pytest.approx(0.5 * fn * fn / k_axial, rel=1e-4)  # (b)
    assert e["pe_bond"] > 0.9 * ke0              # near max stretch
    assert np.abs(sim.b_fs.numpy()).max() < 1e-9 * fn   # axial only


def test_bond_oscillation_conserves_total():
    """A bonded pair oscillating axially (no gravity, no damping) conserves
    ke + pe_contact + pe_bond. Without pe_bond the audit would drift wildly."""
    sim, r, knb = _bonded_pair(rest_gap=0.0)
    sim.set_state(x=sim.get_state()[0], v=[[-0.02, 0, 0], [0.02, 0, 0]])
    dt = 2e-8
    totals = []
    for n in range(4000):
        sim.step(dt)
        if n % 100 == 0:
            e = sim.energy()
            totals.append(e["ke"] + e["pe_contact"] + e["pe_bond"])
    totals = np.array(totals)
    scale = float(np.max(np.abs(totals)))
    drift = float(totals.max() - totals.min()) / scale
    assert drift < 5e-3, f"bond-audit energy drift {drift:.2e}"


# ---------------------------------------------------------------------------
# capillary (liquid-bridge) PE
# ---------------------------------------------------------------------------

GAMMA, VOL, THETA = 0.072, 1e-12, 0.0


def _wet_pair(r=1e-3, gap=0.0, v=0.0):
    m = _mass(r)
    sim = DEMSolver(n=2, radius=r, mass=m, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model="hertz", e_star=1e8, nu=0.3, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0),
                 liquid_bridge={"surface_tension": GAMMA, "volume": VOL,
                                "contact_angle": THETA})
    d = 2.0 * r + gap
    sim.set_state(x=[[0, 0, 0], [d, 0, 0]], v=[[-v, 0, 0], [v, 0, 0]])
    return sim


def _cap_pe(gap):
    sim = _wet_pair(gap=gap)
    sim.step(1e-12)                            # force a fresh energy eval
    return sim.energy()["pe_capillary"]


def _cap_force(gap):
    sim = _wet_pair(gap=gap)
    sim.step(1e-12)
    return float(sim.f.numpy()[0][0])          # attractive -> +x on particle 0


def test_capillary_pe_matches_force_integral():
    """pe_capillary(S) (analytic antiderivative) == -int_S^{Sc} F dS computed
    by trapezoid from the independent FORCE kernel. Two separate code paths."""
    r = 1e-3
    R = r                                       # equal spheres
    Vstar = VOL / R ** 3
    s_c = (1.0 + 0.5 * THETA) * (Vstar ** (1.0 / 3.0)
                                 + Vstar ** (2.0 / 3.0) / 10.0) * R
    grid = np.linspace(0.0, s_c, 41)
    forces = np.array([_cap_force(float(s)) for s in grid])

    def trapz(y, xx):                                   # numpy 2.0 dropped trapz
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * (xx[1:] - xx[:-1])))

    for s0 in (0.0, 0.3 * s_c, 0.6 * s_c):
        mask = grid >= s0
        integral = trapz(forces[mask], grid[mask])      # int_{s0}^{Sc} F dS
        pe = _cap_pe(float(s0))
        assert pe == pytest.approx(-integral, rel=3e-2, abs=1e-10), \
            f"S={s0:.2e}: pe {pe:.3e} vs -intF {-integral:.3e}"
    # zero beyond rupture, negative (bound) inside
    assert _cap_pe(1.5 * s_c) == 0.0
    assert _cap_pe(0.2 * s_c) < 0.0


def test_capillary_force_is_pe_gradient():
    """F = -dU/dS recovered by finite difference (conservative-force check)."""
    r = 1e-3
    s0, h = 4e-5, 1e-6
    dUdS = (_cap_pe(s0 + h) - _cap_pe(s0 - h)) / (2.0 * h)
    f = _cap_force(s0)                          # +x on p0 = attractive = -F_S
    assert -dUdS == pytest.approx(-f, rel=2e-2)


def test_capillary_release_converts_pe_to_ke():
    """Two wet spheres released from rest approach; the kinetic energy gained
    equals the capillary potential drop (energy conservation)."""
    r = 1e-3
    s_start = 6e-5
    sim = _wet_pair(gap=s_start, v=0.0)
    e0 = sim.energy()
    u0, ke0 = e0["pe_capillary"], e0["ke"]
    dt = 2e-7
    for _ in range(1500):
        sim.step(dt)
        x = sim.get_state()[0]
        if (x[1][0] - x[0][0]) - 2 * r < 1e-5:  # stop before contact
            break
    e1 = sim.energy()
    dke = e1["ke"] - ke0
    dpe = e1["pe_capillary"] - u0
    assert dke > 0
    assert dke == pytest.approx(-dpe, rel=2e-2), \
        f"ke gain {dke:.3e} vs PE drop {-dpe:.3e}"


# ---------------------------------------------------------------------------
# hertz_md tangential PE (no-slip limit, exact)
# ---------------------------------------------------------------------------

def test_md_tangential_pe_noslip_limit():
    """In the no-slip limit (T << mu*N) the hertz_md tangential PE equals the
    linear-spring energy 0.5 T^2 / kt = 0.5 kt delta^2. Extract it as
    pe_contact(with friction) - normal_PE."""
    r, RHO_ = 0.01, 2500.0
    m = RHO_ * 4.0 / 3.0 * math.pi * r ** 3
    E, NU, MU = 1e8, 0.3, 0.5
    delta0 = 1e-5 * r
    y0 = r - delta0
    sim = DEMSolver(n=1, radius=r, mass=m, box_lo=(0, 0, 0), box_hi=(0.2, 0.2, 0.2),
                 model="hertz_md",
                 materials=[{"E": E, "nu": NU, "mu": MU, "ct": 0.0}], mat=[0],
                 wall_material=0, open_faces=(False,) * 6, gravity=(0, 0, 0))
    sim.set_state(x=[[0.1, y0, 0.1]], v=[[0, 0, 0]])
    # small tangential drive: a handful of steps keeps T well below mu*N
    V, dt = 1e-4, 1e-6
    for _ in range(5):
        x = sim.get_state()[0]
        sim.set_state(x=[[float(x[0][0]), y0, 0.1]], v=[[V, 0.0, 0.0]])
        sim.step(dt)
    fx = float(sim.f.numpy()[0][0])             # tangential force magnitude
    n_el = float(sim.md_aux.numpy()[0][0][2])
    assert abs(fx) < 0.2 * MU * n_el            # genuinely no-slip
    e_star = E / (2.0 * (1.0 - NU * NU))
    kt = 8.0 * (E / (2.0 * (1.0 + NU)) / (2.0 * (2.0 - NU))) \
        * math.sqrt(r * delta0)
    normal_pe = 8.0 / 15.0 * e_star * math.sqrt(r) * delta0 ** 2.5
    e = sim.energy()
    tangential_pe = e["pe_contact"] - normal_pe
    assert tangential_pe == pytest.approx(0.5 * fx * fx / kt, rel=2e-3)


def test_energy_keys_present_and_total_sums():
    """The audit dict always carries the four PE buckets and total is their
    sum with ke (a dry monodisperse scene leaves the new buckets at 0)."""
    r = 0.01
    sim = DEMSolver(n=2, radius=r, mass=_mass(r), box_lo=(-1, -1, -1),
                 box_hi=(1, 1, 1), model="linear", kn=1e5, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[-r, 0, 0], [r, 0, 0]], v=[[0, 0, 0], [0, 0, 0]])
    e = sim.energy()
    for key in ("ke", "pe_contact", "pe_capillary", "pe_bond", "pe_gravity",
                "total"):
        assert key in e
    assert e["pe_capillary"] == 0.0 and e["pe_bond"] == 0.0
    assert e["total"] == pytest.approx(
        e["ke"] + e["pe_contact"] + e["pe_capillary"] + e["pe_bond"]
        + e["pe_gravity"])
