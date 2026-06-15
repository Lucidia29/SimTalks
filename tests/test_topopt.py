"""Regression gate for the SIMP topology-optimisation MVP (simtalks/solid/topopt.py).

Fast pytest distillation of scripts/topopt_simp_gate.py — the two
machine-checkable invariants that protect the differentiable core + the
optimiser, on a small 6x3x2 mesh with the exact direct solver (a few seconds):

  1. SENSITIVITY: closed-form self-adjoint dc/drho_e == central FD of compliance
     (rel < 1e-3; exact direct solve, so the bar is FD truncation not fp).
  2. OPTIMISER: a few OC iterations reduce compliance and meet the volume target.
"""
import numpy as np

from simtalks.solid.topopt import (
    cantilever_scene, SimpTopOpt, direct_static_solve)


def _opt():
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    return SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                      solver="direct")


def test_compliance_sensitivity_matches_fd():
    """Closed-form self-adjoint sensitivity == central FD of compliance — the
    differentiable core of SIMP.  Probes the highest-|dc| elements (clean
    signal); exact direct solve so 1e-3 is the FD-truncation floor, not fp."""
    opt = _opt()
    u0, _ = opt._solve_state(solver="direct")
    _, dc, _ = opt._compliance_and_sens(u0)
    rho0 = opt.rho.copy()

    def solve_c(rho):
        _, c = direct_static_solve(opt.elements, opt.k0, opt._E_of_rho(rho),
                                   opt.f_ext, opt.fixed_nodes, opt.n_node)
        return c

    h, worst = 1e-4, 0.0
    for e in np.argsort(-np.abs(dc))[:4]:
        e = int(e)
        rp = rho0.copy(); rp[e] = min(1.0, rho0[e] + h)
        rm = rho0.copy(); rm[e] = max(opt.rho_min, rho0[e] - h)
        dc_fd = (solve_c(rp) - solve_c(rm)) / ((rp[e] - rho0[e]) + (rho0[e] - rm[e]))
        rel = abs(dc_fd - dc[e]) / max(abs(dc[e]), abs(dc_fd), 1e-300)
        worst = max(worst, rel)
        assert rel < 1e-3, (f"elem {e}: analytic {dc[e]:.6e} vs FD {dc_fd:.6e} "
                            f"(rel {rel:.2e})")
    assert worst < 1e-3


def test_optimiser_reduces_compliance_and_meets_volume():
    """A few OC iterations: compliance drops and the volume constraint is met."""
    opt = _opt()
    opt.run(max_iter=20, tol=0.01, verbose=False)
    comp = opt.history["compliance"]
    assert comp[-1] < comp[0], f"compliance did not decrease: {comp[0]} -> {comp[-1]}"
    vf = opt.history["vol_frac"][-1]
    assert abs(vf - 0.4) < 0.02, f"terminal volume fraction {vf} off target 0.4"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
