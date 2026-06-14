"""D1 — fixed-point adjoint of the differentiable FEM-only forward, reverse-
solving dL/d(E, nu) for L = probe deflection at quasi-static rest.

Mechanism (CONTRACT S2, mirrors L2b loop/work/adjoint_steady.py):
    run_to_rest -> x*  ->  solve for lambda  ->  dL/dtheta = -lambda^T d f_int/d theta

LINEARIZATION (E's S2 finding, see SESSION_E_status.md / CONTRACT S2 note).
The CONTRACT writes "(I - J^T) lambda = -dL/dx  [K symmetric -> CG]".  Taken
literally with J = d step/d x of the *leapfrog* time-step, that operator is NOT
symmetric: on the (x, v) state J mixes  dv/dx = -dt M^-1 K ,  dx/dx = I - dt^2
M^-1 K ,  dx/dv = dt(1 - dt c M^-1) ,  dv/dv = (1 - dt c M^-1)  -- a non-symmetric
block map (this is exactly why case4b used BiCGStab).  CG would be invalid on it.

The operator that IS symmetric is the assembly stiffness itself.  At rest v*=0,
so equilibrium is the static residual  R(u, theta) = f_int(u, theta) - f_ext = 0
with  dR/du = K = d f_int/d u  (the Hessian of the strain energy -> symmetric PD
on the free DOFs once the Dirichlet BC removes rigid modes).  The implicit-
function-theorem adjoint of that equilibrium is

    K lambda = dL/du            (K symmetric -> CG, genuinely)
    dL/dtheta = -lambda^T d f_int/d theta .

This gives the SAME dL/dtheta as the (I-J^T) fixed-point form (same fixed point,
same du*/dtheta = -K^-1 d f_int/d theta), but on the operator that makes "K
symmetric -> CG" literally true.  So the matvec tapes ONLY the internal-force
assembly (_diff_internal_force + _diff_gather, exposed by fem_diff) -- not the
full leapfrog step.  The dot-product self-check <Kv,w>=<v,Kw> proves the operator
is symmetric (it would FAIL had we taped the leapfrog) -- this is the D1
"point-product self-check" gate, and the feasibility witness A asked for (CG
converges <=> K_ff SPD; no FD-through-fp spectrum needed).

step-VJP discipline (L2b lesson): each VJP uses a FRESH x* input buffer + fresh
fe/f_int outputs, and zeros ALL persistent grads, so no stale adjoint drifts the
matvec across CG iterations (non-deterministic matvec -> Krylov failure).

Gate (A's check_D1): dL/dE vs golden_D1.json rel < 1e-3 (the golden is a central
FD on fem_forward; 1e-3 is its own FD/relaxation precision, not an fp limit --
fem_diff is fp64).  Cross-check: linear elasticity gives dL/dE = -L/E exactly.

Output: loop_dfem/work/adjoint_fem.py (E + A).  Imports the merged S1 forward
simtalks/solid/fem_diff.py (run_to_rest / step / (E,nu) params leaf).
"""
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simtalks.solid.fem_diff import (                              # noqa: E402
    d1_scene, fem_forward, _diff_internal_force, _diff_gather)

wp.init()


def _make_adjoint(fem):
    """Build the assembly state/theta-VJP closure at the rest state x* held in
    `fem`.  Returns (vjp, free_mask, n_node).

    vjp(seed_fint) tapes  f_int = assemble(x*, theta)  with fresh buffers, seeds
    the f_int output adjoint, and returns
        (d f_int^T . seed  w.r.t. x*) = K^T seed = K seed   [vec3d, (n_node,3)]
        (d f_int^T . seed  w.r.t. theta)                    [ (2,) for (E,nu) ]
    """
    dev = fem.device
    n_node, n_elem = fem.n_node, fem.n_elem
    x_star_np = fem.x.numpy().copy()              # x* snapshot (fixed during CG)
    free_mask = fem.free_mask.numpy().copy()      # 1 free / 0 fixed
    fem.params.requires_grad = True               # the (E, nu) leaf

    def vjp(seed_fint):
        # FRESH input/intermediate/output buffers every call (L2b discipline).
        x_star = wp.array(x_star_np, dtype=wp.vec3d, device=dev, requires_grad=True)
        fe_t = wp.zeros((n_elem, 4), dtype=wp.vec3d, device=dev, requires_grad=True)
        fint_t = wp.zeros(n_node, dtype=wp.vec3d, device=dev, requires_grad=True)
        # zero ALL persistent grads the backward accumulates into
        if fem.params.grad is not None:
            fem.params.grad.zero_()
        tape = wp.Tape()
        with tape:
            wp.launch(_diff_internal_force, dim=n_elem, device=dev,
                      inputs=[x_star, fem.X, fem.conn, fem.grad_N, fem.vol,
                              fem.params, fe_t])
            wp.launch(_diff_gather, dim=n_node, device=dev,
                      inputs=[fem.ne_ptr, fem.ne_elem, fem.ne_local, fe_t, fint_t])
        seed = wp.array(np.ascontiguousarray(seed_fint, np.float64),
                        dtype=wp.vec3d, device=dev)
        tape.backward(grads={fint_t: seed})
        return x_star.grad.numpy().copy(), fem.params.grad.numpy()[:2].copy()

    return vjp, free_mask, n_node


def cg(matvec, b, tol=1e-12, maxit=4000):
    """Conjugate gradients for the SPD masked stiffness K_ff (matrix-free)."""
    x = np.zeros_like(b)
    r = b - matvec(x)
    p = r.copy()
    rs = float(r @ r)
    bnorm = float(np.sqrt(b @ b)) + 1e-300
    hist = []
    for _ in range(maxit):
        Ap = matvec(p)
        pAp = float(p @ Ap)
        if pAp <= 0.0:                       # SPD violated -> not CG-able
            hist.append(("indefinite", pAp))
            break
        alpha = rs / pAp
        x += alpha * p
        r -= alpha * Ap
        rs_new = float(r @ r)
        res = float(np.sqrt(rs_new)) / bnorm
        hist.append(res)
        if res < tol:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x, hist


def fem_adjoint_grad(scene=None, theta=(1.0e7, 0.0), cg_tol=1e-12):
    """dL/d(E, nu) for L = probe deflection, by the symmetric-K fixed-point
    adjoint.  Returns a dict with gradients, L, CG history, and self-checks."""
    scene = scene if scene is not None else d1_scene()
    fwd = fem_forward(scene, theta)            # build + run_to_rest -> x*
    fem, L, info = fwd["fem"], fwd["L"], fwd["info"]
    probe, axis = int(scene["probe_node"]), int(scene.get("probe_axis", 2))

    vjp, free_mask, n_node = _make_adjoint(fem)
    fm = free_mask[:, None]

    def matvec(v_flat):
        v = (v_flat.reshape(n_node, 3) * fm)   # restrict to free DOFs (lambda_fixed=0)
        Kv, _ = vjp(v)                         # K v  (K symmetric -> = K^T v)
        return (Kv * fm).reshape(-1)           # project result back to free DOFs

    # rhs = dL/du ;  L = observable_probe = -u[probe, axis]  =>  dL/du[probe,axis] = -1
    b = np.zeros((n_node, 3), np.float64)
    b[probe, axis] = -1.0
    b = (b * fm).reshape(-1)

    # --- self-check 1: operator symmetry <Kv,w> = <v,Kw> (proves K-VJP, not J) -
    rng = np.random.default_rng(0)
    v = (rng.standard_normal((n_node, 3)) * fm).reshape(-1)
    w = (rng.standard_normal((n_node, 3)) * fm).reshape(-1)
    Kv, Kw = matvec(v), matvec(w)
    lhs, rhs = float(Kv @ w), float(v @ Kw)
    sym_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    spd_witness = float(v @ Kv)                # > 0 expected (SPD on free DOFs)

    # --- solve K lambda = dL/du, then dL/dtheta = -lambda^T d f_int/d theta ----
    lam_flat, hist = cg(matvec, b, tol=cg_tol)
    lam = (lam_flat.reshape(n_node, 3) * fm)
    _, theta_grad = vjp(lam)
    dL = -theta_grad
    res_final = hist[-1] if hist and not isinstance(hist[-1], tuple) else float("nan")
    return {
        "dL_dE": float(dL[0]), "dL_dnu": float(dL[1]), "L": float(L),
        "rest_info": info, "cg_iters": len(hist), "cg_res": res_final,
        "sym_rel": sym_rel, "spd_witness": spd_witness,
        "theta": (float(theta[0]), float(theta[1])),
    }


def _check_against_golden():
    golden = json.loads((Path(__file__).with_name("golden_D1.json")).read_text())
    g_dLdE = golden["dLdE"]["converged"]
    g_dLdnu = golden["dLdnu"]["converged"]
    g_L = golden["L"]
    theta = (golden["theta"]["E"], golden["theta"]["nu"])

    r = fem_adjoint_grad(theta=theta)

    def rel(a, b):
        return abs(a - b) / max(abs(a), abs(b), 1e-300)

    rel_E = rel(r["dL_dE"], g_dLdE)
    rel_nu = rel(r["dL_dnu"], g_dLdnu)
    analytic_dLdE = -g_L / theta[0]            # linear elasticity: L ∝ 1/E
    rel_an = rel(r["dL_dE"], analytic_dLdE)

    print("=" * 72)
    print("D1 fixed-point adjoint (symmetric-K CG) vs Codex FD golden")
    print("=" * 72)
    print(f"  rest: steps={r['rest_info']['steps']} vmax={r['rest_info']['vmax']:.2e} "
          f"converged={r['rest_info']['converged']}")
    print(f"  CG: {r['cg_iters']} iters, final rel-res {r['cg_res']:.2e}")
    print(f"  self-check symmetry <Kv,w>=<v,Kw> rel = {r['sym_rel']:.2e}  "
          f"(< 1e-5 gate; proves operator is K, not leapfrog J)")
    print(f"  SPD witness v^T K v = {r['spd_witness']:.3e}  (> 0 expected)")
    print(f"  L = {r['L']:.10e}   (golden {g_L:.10e})")
    print("-" * 72)
    print(f"  dL/dE  adjoint = {r['dL_dE']:.10e}")
    print(f"         golden  = {g_dLdE:.10e}   rel = {rel_E:.2e}")
    print(f"         -L/E    = {analytic_dLdE:.10e}   rel = {rel_an:.2e}")
    print(f"  dL/dnu adjoint = {r['dL_dnu']:.10e}")
    print(f"         golden  = {g_dLdnu:.10e}   rel = {rel_nu:.2e}")
    print("-" * 72)
    gate = (rel_E < 1e-3 and r["sym_rel"] < 1e-5 and r["dL_dE"] < 0.0
            and r["spd_witness"] > 0.0)
    print(f"  D1 GATE (dL/dE rel<1e-3, sym<1e-5, sign<0, SPD): "
          f"{'PASS' if gate else 'FAIL'}")
    print(f"  ADJOINT_D1 dL/dE={r['dL_dE']:.10e} dL/dnu={r['dL_dnu']:.10e} "
          f"rel_E={rel_E:.2e} rel_nu={rel_nu:.2e}")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(_check_against_golden())
