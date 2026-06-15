"""Regression gate for the SIMP topology-optimisation MVP (simtalks/solid/topopt.py).

Fast pytest distillation of scripts/topopt_simp_gate.py — the machine-checkable
invariants that protect the differentiable core + the optimiser, on small meshes
with the exact direct solver (a few seconds):

  1. SENSITIVITY: closed-form self-adjoint dc/drho_e == central FD of compliance
     (rel < 1e-3; exact direct solve, so the bar is FD truncation not fp).
  2. OPTIMISER: a few OC iterations reduce compliance and meet the volume target.

Plus the matrix-free CG state solver (cg_static_solve), the scalable
replacement for the dense direct solve:

  3. MATCH-DENSE: cg solution == direct_static_solve (disp rel < 1e-8, compliance
     rel < 1e-10) on a small mesh — same operator, CG just converged tight.
  4. SENSITIVITY (cg path): the closed-form sensitivity is still central-FD
     consistent (< 1e-3) when compliance is computed through the cg solver.
  5. CG plumbing: warm-start re-solve of the same system is a no-op (0 iters);
     the SimpTopOpt solver="cg" loop reduces compliance / meets the volume.
"""
import numpy as np

from simtalks.solid.topopt import (
    cantilever_scene, SimpTopOpt, direct_static_solve, cg_static_solve)


def _opt(solver="direct"):
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    return SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                      solver=solver)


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


# ----------------------------------------------------------------------------
# Matrix-free CG state solver (cg_static_solve) — the scalable replacement
# ----------------------------------------------------------------------------
def test_cg_matches_dense_uniform():
    """GATE 1 (match-dense): on a small mesh where the dense direct solve is
    exact, the matrix-free CG solve reproduces it — displacement rel < 1e-8,
    compliance rel < 1e-10. Same SPD free-DOF operator; CG just converged tight
    (tol 1e-12 here), so this is one-and-the-same solution, not an approximation.
    Uniform design rho = vol_frac."""
    opt = _opt()
    E = opt._E_of_rho(opt.rho)
    ud, cd = direct_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                 opt.fixed_nodes, opt.n_node)
    uc, cc, info = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                   opt.fixed_nodes, opt.n_node,
                                   tol=1e-12, return_info=True)
    assert info["converged"], f"CG did not converge: {info}"
    u_rel = np.linalg.norm(uc - ud) / max(np.linalg.norm(ud), 1e-300)
    c_rel = abs(cc - cd) / max(abs(cd), 1e-300)
    assert u_rel < 1e-8, f"disp rel {u_rel:.3e} (cg vs dense)"
    assert c_rel < 1e-10, f"compliance rel {c_rel:.3e} (cg vs dense)"


def test_cg_matches_dense_high_contrast():
    """Match-dense under a high-contrast design (random solid / rho_min field at
    E_min=1e-9 -> contrast ~1e9, ill-conditioned K). Jacobi-PCG must still land
    on the dense solution. This is the honest stress case for the preconditioner;
    bars stay loose (1e-7 / 1e-9) because a 1e9-contrast K loses a few digits."""
    opt = _opt()
    rng = np.random.default_rng(0)
    rho = np.where(rng.random(opt.n_elem) < 0.5, 1.0, opt.rho_min)
    opt.rho = rho
    E = opt._E_of_rho(rho)
    ud, cd = direct_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                 opt.fixed_nodes, opt.n_node)
    uc, cc, info = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                   opt.fixed_nodes, opt.n_node,
                                   tol=1e-12, return_info=True)
    u_rel = np.linalg.norm(uc - ud) / max(np.linalg.norm(ud), 1e-300)
    c_rel = abs(cc - cd) / max(abs(cd), 1e-300)
    assert u_rel < 1e-7, f"disp rel {u_rel:.3e} (high-contrast cg vs dense)"
    assert c_rel < 1e-9, f"compliance rel {c_rel:.3e} (high-contrast cg vs dense)"


def test_cg_sensitivity_matches_fd():
    """GATE 2 (sensitivity preserved on the cg path): the closed-form
    self-adjoint dc/drho_e is still central-FD consistent (< 1e-3) when the
    compliance is evaluated through the matrix-free CG solver instead of the
    dense one. CG is cold-started (warm_start=False) so each solve is a pure
    function of rho. tol is set tight (1e-12) for margin; empirically the gate
    holds even at cg_tol~1e-4 because the central FD differences two solves
    converged to the *same* tol so their residual error largely cancels and the
    h=1e-4 truncation floor dominates — but tight tol removes all doubt."""
    opt = _opt(solver="cg")
    opt.cg_tol = 1e-12
    u0, _ = opt._solve_state(solver="cg", warm_start=False)
    _, dc, _ = opt._compliance_and_sens(u0)
    rho0 = opt.rho.copy()

    def solve_c(rho):
        _, c = cg_static_solve(opt.elements, opt.k0, opt._E_of_rho(rho),
                               opt.f_ext, opt.fixed_nodes, opt.n_node,
                               tol=1e-12)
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


def test_cg_warm_start_is_noop_on_same_system():
    """CG plumbing: warm-starting from the exact solution of the SAME system
    takes 0 iterations (residual already below tol). This proves the warm-start
    x0 path is wired correctly (the OC loop reuses the previous iterate as x0;
    the realised cross-design speedup is reported separately, not asserted)."""
    opt = _opt()
    E = opt._E_of_rho(opt.rho)
    u0, _c0, info0 = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                     opt.fixed_nodes, opt.n_node,
                                     tol=1e-10, return_info=True)
    assert info0["iters"] > 0          # cold start actually iterated
    _u1, _c1, info1 = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                      opt.fixed_nodes, opt.n_node,
                                      tol=1e-10, x0=u0, return_info=True)
    assert info1["iters"] == 0, f"warm start from exact soln took {info1['iters']} iters"


def test_cg_loop_reduces_compliance_and_meets_volume():
    """The solver="cg" SIMP loop behaves like the direct loop: compliance drops
    and the volume target is met (the optimiser is solver-agnostic; this checks
    the cg path is a valid drop-in for the hot loop)."""
    opt = _opt(solver="cg")
    opt.run(max_iter=20, tol=0.01, verbose=False)
    comp = opt.history["compliance"]
    assert comp[-1] < comp[0], f"compliance did not decrease: {comp[0]} -> {comp[-1]}"
    vf = opt.history["vol_frac"][-1]
    assert abs(vf - 0.4) < 0.02, f"terminal volume fraction {vf} off target 0.4"


def test_cg_loop_tracks_direct_loop():
    """cg and direct OC loops produce the same compliance trajectory (rtol 1e-6)
    on a small mesh — the cg solver feeds the optimiser the same equilibrium the
    dense solver does, iteration for iteration."""
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    od = SimpTopOpt(sc, vol_frac=0.4, E_min=1e-9, solver="direct")
    oc = SimpTopOpt(sc, vol_frac=0.4, E_min=1e-9, solver="cg", cg_tol=1e-10)
    for _ in range(8):
        od.step()
        oc.step()
    assert np.allclose(od.history["compliance"], oc.history["compliance"],
                       rtol=1e-6), (
        f"cg vs direct compliance diverged:\n direct={od.history['compliance']}\n"
        f" cg    ={oc.history['compliance']}")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
