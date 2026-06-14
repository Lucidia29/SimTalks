"""Regression tests for the F0 adversarial-review findings.

Guards the five issues found in loop_fem/work/codex_F0_kernel_review.md so
they cannot regress:
  1. stable_dt() returns a genuinely stable step (exact element CFL bound).
  2. boundary-condition state machine: fixed nodes are immovable and have
     top priority over driven; driven-node indices are validated.
  3. large rigid-body translation produces no fp32 pseudo-strain/force.
  4. material parameters fail fast (E>0, rho>0, -1<nu<0.5).
  5. degenerate elements raise a consistent ValueError (not LinAlgError).
"""
import numpy as np
import pytest

from simtalks.solid import FemSolid

DEV = "cpu"


def _reg_tet():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    return nodes, np.array([[0, 1, 2, 3]], int)


# --- finding 1: stable_dt is a true stability bound -----------------------
def test_stable_dt_is_actually_stable():
    nodes, elems = _reg_tet()
    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device=DEV)
    rng = np.random.RandomState(0)
    fem.set_state(x=nodes + 1e-3 * rng.randn(4, 3))
    dt = fem.stable_dt(0.9)                 # even an aggressive 0.9 must hold
    e0 = fem.total_energy_sync(dt)
    emax = e0
    for _ in range(500):
        fem.step(dt)
        e = fem.total_energy_sync(dt)
        emax = max(emax, abs(e))
    assert np.isfinite(emax)
    assert emax < 5.0 * e0                  # bounded, no exponential blow-up


# --- finding 2: BC state machine ------------------------------------------
def test_fixed_node_is_immovable_under_setters():
    nodes, elems = _reg_tet()
    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0,
                   device=DEV, fixed_nodes=[0])
    fem.set_displacement(np.tile([0.2, 0.0, 0.0], (4, 1)))
    assert np.allclose(fem.node_disp(0), 0.0)      # fixed node clamped to X
    fem.set_state(x=nodes + 0.3)
    assert np.allclose(fem.node_disp(0), 0.0)      # set_state also clamps


def test_driven_velocity_guards():
    nodes, elems = _reg_tet()
    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0,
                   device=DEV, fixed_nodes=[0])
    with pytest.raises(ValueError):
        fem.set_driven_velocity([0], [1.0, 0.0, 0.0])    # cannot drive fixed
    with pytest.raises(ValueError):
        fem.set_driven_velocity([-1], [1.0, 0.0, 0.0])   # no negative index
    with pytest.raises(ValueError):
        fem.set_driven_velocity([99], [1.0, 0.0, 0.0])   # out of range


# --- finding 3: large rigid translation, no pseudo-strain -----------------
@pytest.mark.parametrize("shift", [0.0, 1.0e3, 1.0e6])
def test_rigid_translation_no_pseudo_strain(shift):
    nodes, elems = _reg_tet()
    E = 1.0e7
    fem = FemSolid(nodes, elems, E=E, nu=0.0, rho=1.0, device=DEV)
    fem.set_state(x=nodes + shift)          # pure rigid translation
    sig = np.max(np.abs(fem.element_stresses()))
    fint = np.max(np.linalg.norm(fem.internal_force(), axis=1))
    assert sig < 1.0e-4 * E                 # was O(1e-2*E) before the u0 fix
    assert fint < 1.0e-4 * E


# --- finding 4: material validation ---------------------------------------
@pytest.mark.parametrize("kw", [
    {"E": -1.0, "nu": 0.3, "rho": 1.0},
    {"E": 0.0, "nu": 0.3, "rho": 1.0},
    {"E": 1.0, "nu": 0.3, "rho": 0.0},
    {"E": 1.0, "nu": 0.5, "rho": 1.0},
    {"E": 1.0, "nu": -1.0, "rho": 1.0},
])
def test_material_validation(kw):
    nodes, elems = _reg_tet()
    with pytest.raises(ValueError):
        FemSolid(nodes, elems, device=DEV, **kw)


# --- finding 5: degenerate elements -> ValueError -------------------------
@pytest.mark.parametrize("bad", [[[0, 1, 2, 2]], [[0, 1, 2, 0]]])
def test_degenerate_element_raises_valueerror(bad):
    nodes, _ = _reg_tet()
    with pytest.raises(ValueError):
        FemSolid(nodes, np.array(bad, int), E=1.0, nu=0.3, rho=1.0, device=DEV)
