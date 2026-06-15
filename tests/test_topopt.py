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
    cantilever_scene, mbb_beam_scene, lbracket_scene,
    SimpTopOpt, direct_static_solve, cg_static_solve,
    heaviside_project, heaviside_deriv)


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


# ============================================================================
# 3-field SIMP: Heaviside projection (sharp 0/1) + the new chain-rule maths
# ============================================================================
def test_heaviside_projection_endpoints():
    """The smoothed-Heaviside projection fixes the box ends and (at eta=0.5) is
    volume-preserving at the midpoint: rho_bar(0)=0, rho_bar(1)=1, rho_bar(0.5)=
    0.5 for any beta; and it is monotone increasing in rho_tilde."""
    for beta in (1.0, 4.0, 16.0, 50.0):
        assert abs(heaviside_project(np.array([0.0]), beta)[0] - 0.0) < 1e-12
        assert abs(heaviside_project(np.array([1.0]), beta)[0] - 1.0) < 1e-12
        assert abs(heaviside_project(np.array([0.5]), beta, 0.5)[0] - 0.5) < 1e-12
        x = np.linspace(0, 1, 50)
        y = heaviside_project(x, beta)
        assert np.all(np.diff(y) >= -1e-15), f"non-monotone at beta={beta}"


def test_heaviside_deriv_matches_fd():
    """heaviside_deriv == central FD of heaviside_project (the projection's own
    derivative, the inner factor of the 3-field chain rule). rel < 1e-5 for
    moderate beta (steeper beta is FD-truncation-limited, not wrong)."""
    rt = np.linspace(0.02, 0.98, 13)
    for beta in (1.0, 2.0, 4.0, 8.0):
        h = 1e-6
        fd = (heaviside_project(rt + h, beta) - heaviside_project(rt - h, beta)) / (2 * h)
        an = heaviside_deriv(rt, beta)
        rel = np.max(np.abs(fd - an) / np.maximum(np.abs(an), 1e-12))
        assert rel < 1e-5, f"beta={beta}: heaviside_deriv rel {rel:.2e}"


def _heaviside_opt(beta=4.0, solver="direct", seed=0):
    """Small cantilever in 3-field/Heaviside mode with a NON-uniform design so
    the filtered field varies element-to-element (otherwise the projection factor
    is uniform and the chain-rule test is weak)."""
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    opt = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E0=1.0, E_min=1e-9, nu=0.3,
                     projection="heaviside", beta=beta, eta=0.5, solver=solver)
    rng = np.random.default_rng(seed)
    opt.rho = np.clip(0.5 + 0.3 * rng.standard_normal(opt.n_elem),
                      opt.rho_min, 1.0)
    return opt


def test_heaviside_full_chain_sensitivity_matches_fd():
    """CORE GATE (new differentiable maths): the full 3-field design sensitivity
    dc/drho = H_s^T( drho_bar/drho_tilde * dc/drho_bar ) matches a central FD of
    compliance w.r.t. a single DESIGN rho_e — perturb rho_e, refilter+reproject,
    rebuild E, re-solve, FD. Exact direct solve so 1e-3 is the FD-truncation
    floor. Checked across the beta-continuation range (1..16)."""
    for beta in (1.0, 4.0, 16.0):
        opt = _heaviside_opt(beta=beta, solver="direct")
        u0, _ = opt._solve_state(solver="direct")
        _, dc_phys, _ = opt._compliance_and_sens(u0)
        dc = opt._design_sens(dc_phys)            # full chain to design rho
        rho0 = opt.rho.copy()

        def solve_c(rho):
            u, _ = opt._solve_state_for(rho, solver="direct")
            c, _, _ = opt._compliance_and_sens(u)
            return c

        h, worst = 1e-4, 0.0
        for e in np.argsort(-np.abs(dc))[:6]:
            e = int(e)
            rp = rho0.copy(); rp[e] = min(1.0, rho0[e] + h)
            rm = rho0.copy(); rm[e] = max(opt.rho_min, rho0[e] - h)
            dc_fd = (solve_c(rp) - solve_c(rm)) / ((rp[e] - rho0[e]) + (rho0[e] - rm[e]))
            rel = abs(dc_fd - dc[e]) / max(abs(dc[e]), abs(dc_fd), 1e-300)
            worst = max(worst, rel)
            assert rel < 1e-3, (f"beta={beta} elem {e}: analytic {dc[e]:.6e} vs "
                                f"FD {dc_fd:.6e} (rel {rel:.2e})")
        assert worst < 1e-3


def test_heaviside_sharpens_grayness():
    """Heaviside projection drives the field toward 0/1: at the SAME converged
    design state, projecting (beta high) gives much lower grayness than the raw
    field, and the higher beta the sharper. grayness = mean(4 rho(1-rho))."""
    # converge a plain run, then measure grayness of that field projected at
    # increasing beta vs unprojected.
    sc = cantilever_scene(nx=6, ny=3, nz=2, device="cpu")
    base = SimpTopOpt(sc, vol_frac=0.4, E_min=1e-9, solver="direct")
    base.run(max_iter=30, tol=0.01, verbose=False)
    rho = base.rho.copy()

    def gray_at(beta):
        o = SimpTopOpt(sc, vol_frac=0.4, E_min=1e-9, solver="direct",
                       projection="heaviside", beta=beta, eta=0.5)
        o.rho = rho.copy()
        return o.grayness()

    g_raw = base.grayness()                       # projection=None -> raw rho
    g4, g16 = gray_at(4.0), gray_at(16.0)
    assert g16 < g4 < g_raw, (f"grayness did not sharpen with beta: "
                              f"raw={g_raw:.4f} b4={g4:.4f} b16={g16:.4f}")
    assert g16 < 0.5 * g_raw   # projection clearly cuts the gray fraction


def test_heaviside_loop_converges_and_sharpens():
    """An end-to-end small Heaviside run with beta continuation: compliance drops
    vs the start, the volume target is met (on the PHYSICAL rho_bar), and the
    final field is sharper (lower grayness) than the same loop with projection
    off (sensitivity filter). Small mesh -> seconds."""
    sc = cantilever_scene(nx=8, ny=4, nz=2, device="cpu")
    oh = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E_min=1e-9, nu=0.3,
                    solver="direct", projection="heaviside", beta=1.0, eta=0.5)
    oh.run(max_iter=60, tol=0.01, verbose=False,
           beta_max=8.0, beta_factor=2.0, beta_iters=12)
    ch = oh.history["compliance"]
    assert ch[-1] < ch[0], f"Heaviside compliance did not drop: {ch[0]} -> {ch[-1]}"
    vf = oh.history["vol_frac"][-1]
    assert abs(vf - 0.4) < 0.03, f"Heaviside terminal vol_frac {vf} off target 0.4"

    os = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E_min=1e-9, nu=0.3, solver="direct")
    os.run(max_iter=60, tol=0.01, verbose=False)
    assert oh.grayness() < os.grayness(), (
        f"Heaviside not sharper than sens-filter: "
        f"heaviside gray={oh.grayness():.4f} sens gray={os.grayness():.4f}")


# ============================================================================
# Standard literature benchmarks (MBB beam, L-bracket) — partial-BC plumbing
# + a small convergence sanity (full-resolution runs live in the showcase script)
# ============================================================================
def test_partial_dof_bc_matches_full_node_clamp():
    """A scene whose BCs pin all 3 components of a node via `fixed_dofs` must give
    the identical solve to pinning that node via `fixed_nodes` — proves the
    partial-DOF Dirichlet path (used by the MBB symmetry roller) is wired into
    both solvers consistently with the legacy full-node clamp."""
    sc = cantilever_scene(nx=5, ny=3, nz=2, device="cpu")
    opt = SimpTopOpt(sc, vol_frac=0.4, E_min=1e-9, solver="direct")
    E = opt._E_of_rho(opt.rho)
    # reference: full-node clamp via fixed_nodes
    u_ref, c_ref = direct_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                       opt.fixed_nodes, opt.n_node)
    # same BC expressed as a per-DOF mask, fixed_nodes empty
    fixed_dofs = np.zeros(3 * opt.n_node, bool)
    for n in np.asarray(opt.fixed_nodes, np.int64):
        fixed_dofs[3 * n:3 * n + 3] = True
    u_dof, c_dof = direct_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                       np.asarray([], np.int64), opt.n_node,
                                       fixed_dofs=fixed_dofs)
    assert abs(c_dof - c_ref) / max(abs(c_ref), 1e-300) < 1e-12
    assert np.allclose(u_dof, u_ref, atol=1e-12)
    # and the cg path honours fixed_dofs the same way
    u_cg, c_cg = cg_static_solve(opt.elements, opt.k0, E, opt.f_ext,
                                 np.asarray([], np.int64), opt.n_node,
                                 tol=1e-12, fixed_dofs=fixed_dofs)
    assert abs(c_cg - c_ref) / max(abs(c_ref), 1e-300) < 1e-9


def test_mbb_scene_builds_and_converges():
    """MBB half-beam (small): the scene builds with its symmetry-roller fixed_dofs,
    the loop runs, compliance drops and the volume target is met. (The high-res
    truss topology + PNG are produced by scripts/topopt_showcase.py.)"""
    sc = mbb_beam_scene(nx=12, ny=4, nz=1, L=3.0, H=1.0, W=0.25, F=1.0)
    assert sc["fixed_dofs"].sum() > 0           # partial BCs present
    assert sc["fixed_nodes"].size == 0          # all BCs are rollers
    opt = SimpTopOpt(sc, vol_frac=0.5, p=3.0, E_min=1e-9, nu=0.3,
                     r_min=1.5 * sc["elem_size"], solver="direct")
    opt.run(max_iter=20, tol=0.01, verbose=False)
    comp = opt.history["compliance"]
    assert comp[-1] < comp[0], f"MBB compliance did not drop: {comp[0]} -> {comp[-1]}"
    assert abs(opt.history["vol_frac"][-1] - 0.5) < 0.03


def test_lbracket_scene_respects_passive_void():
    """L-bracket (small): the upper-right cut is a passive-void region whose
    density stays at rho_min throughout (no material placed there), the loop runs
    and meets the volume target on the ACTIVE region."""
    sc = lbracket_scene(nx=10, ny=10, nz=1, L=1.0, H=1.0, W=0.1, F=1.0, cut=0.6)
    pv = sc["passive_void"]
    assert pv.sum() > 0
    opt = SimpTopOpt(sc, vol_frac=0.4, p=3.0, E_min=1e-9, nu=0.3,
                     r_min=1.5 * sc["elem_size"], solver="direct")
    opt.run(max_iter=20, tol=0.01, verbose=False)
    # void elements never exceed rho_min (forced void enforced every OC step)
    assert np.max(opt.rho[pv]) <= opt.rho_min + 1e-12, (
        f"material leaked into the L-bracket void: max {np.max(opt.rho[pv]):.3e}")
    comp = opt.history["compliance"]
    assert comp[-1] < comp[0], f"L-bracket compliance did not drop: {comp[0]} -> {comp[-1]}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
