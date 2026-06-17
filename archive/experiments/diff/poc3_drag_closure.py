"""PoC-3: CFD-DEM drag-closure coefficient inversion (the differentiable drag moat).

Closes the loop the charter forecast (diff_feasibility §6): invert drag-closure
coefficients from a target observable by gradient descent. Two closures, two
observable types, mirroring C's *merged, V&V-green* kernels exactly:

  3a  Schiller-Naumann settling      leaf = SN coeff 0.15 / exponent 0.687
      observable = terminal velocity (a DYNAMIC steady state)
      mirrors simtalks/coupling/particle_fluid.py @ origin/main
  3b  Ergun packed-bed pressure drop leaf = Ergun 150 (viscous) / 1.75 (inertial)
      observable = pressure drop (a STATISTICAL/steady observable)
      mirrors simtalks/coupling/porous_drag.py @ origin/main (Gidaspow eps<0.8)

Why this is the easy, production-ready end of the differentiability boundary
(contrast with PoC-1/PoC-2): drag closures are SMOOTH in the parameters. No
contact set changes, no friction cone, no chaos. The PoC-2 toolkit (dissipative
window, soft clamp, FLOOR) is mostly unnecessary here -- the ONE shared
pathology is the G-4 corollary (E-13 / §2.1): |u|^0.687 has an inf adjoint at
u_rel = 0, killed by C's SPEED_FLOOR (G-4 fix, commit 33a3e3b). This PoC
exercises that fix directly (floor on -> finite gradient; floor off -> NaN).

Faithful-mirror methodology (same as PoC-1/PoC-2, respects the frozen-tag
charter): E reimplements C's closure math + parameter-block layout + SPEED_FLOOR
in a double-buffered diff harness (C's kernels write f[i]+=fd into DemSim.step,
which is in-place / non-differentiable, E-1/E-2). The forward is cross-checked
against C's analytic V&V (T0-13 SN bisection v_ref; T0-14 Ergun closed form),
so a green forward => the gradient result transfers to the production kernel.

Differentiability rules exercised: E-10/G-2 (coefficients in a requires_grad
wp.array, mirroring C's params block layout), E-9/G-1 (loss reduced device-side),
E-1 (state double-buffered per step), E-13/G-4 corollary (SPEED_FLOOR).

Run:  .venv\\Scripts\\python.exe experiments\\diff\\poc3_drag_closure.py --gate all
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import warp as wp

wp.init()

# -- shared fluid/material constants (C's T0-13 / T0-14 setups) --------------
G = 9.81
RHO_F = 1000.0           # water [kg/m^3]
RHO_P = 2500.0           # glass bead [kg/m^3]
MU_F = 1.0e-3            # [Pa s]
SPEED_FLOOR = 1.0e-9     # C's G-4 floor (coupling/particle_fluid.py)

# SN settling (T0-13 schiller-naumann case: d=200um -> Re_t ~ 4.6)
R_SN = 1.0e-4
SN_A0 = 0.15            # true Schiller-Naumann coefficient (calibration target)
SN_B0 = 0.687          # true Schiller-Naumann exponent

# Ergun bed (T0-14 SC lattice: spacing 2.1r -> eps = 0.5477, Ergun branch)
R_BED = 5.0e-4
BED_SPACING = 2.1
ERGUN_VISC0 = 150.0    # true Ergun viscous coefficient
ERGUN_INER0 = 1.75     # true Ergun inertial coefficient

RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RESULTS_PATH = os.path.join(RES_DIR, "poc3_results.json")

# parameter-block layout mirrors coupling/particle_fluid.py _P_* exactly
_P_SN_A, _P_SN_B, _P_MU, _P_RHO, _P_VFX, _P_VFY, _P_VFZ = range(7)


# ============================================================================
# PoC-3a: Schiller-Naumann settling
# ============================================================================

@wp.kernel
def sn_drag_step(
    v: wp.array2d(dtype=wp.vec3),
    params: wp.array(dtype=float),
    s: int,
    r: float, mass: float, gravity: wp.vec3,
    use_sn: int, use_buoyancy: int, floor: float, dt: float,
):
    """One explicit-Euler velocity step, row s -> s+1 (mirrors _uniform_drag
    force law + DemSim integrate; position irrelevant for terminal velocity).
    `floor` is a parameter so the gate can toggle the G-4 SPEED_FLOOR fix."""
    i = wp.tid()
    mu_f = params[_P_MU]
    rho_f = params[_P_RHO]
    v_fluid = wp.vec3(params[_P_VFX], params[_P_VFY], params[_P_VFZ])
    d = 2.0 * r
    urel = v_fluid - v[s, i]
    speed = wp.length(urel)
    phi = float(1.0)
    if use_sn != 0:
        speed_safe = wp.max(speed, floor)               # G-4 fix (C 33a3e3b)
        re_safe = rho_f * d * speed_safe / mu_f
        phi = 1.0 + params[_P_SN_A] * wp.pow(re_safe, params[_P_SN_B])
    pi = 3.14159265358979
    fd = (3.0 * pi * mu_f * d * phi) * urel
    if use_buoyancy != 0:
        vol = (4.0 / 3.0) * pi * r * r * r
        fd = fd - rho_f * vol * gravity
    accel = fd * (1.0 / mass) + gravity
    v[s + 1, i] = v[s, i] + accel * dt


@wp.kernel
def sn_force_vy(vy: wp.array(dtype=float), params: wp.array(dtype=float),
                r: float, floor: float, fout: wp.array(dtype=float)):
    """Vertical SN drag force at particle velocity (0, vy, 0), quiescent fluid.
    At vy=0 the relative velocity is exactly 0 -- the §2.1 trap point. Used to
    differentiate the FORCE w.r.t. the state (velocity), where the |u|^0.687
    adjoint inf actually bites (unlike the coefficient adjoint, which the urel
    prefactor structurally zeroes). Demonstrates C's SPEED_FLOOR is load-bearing
    on the state Jacobian (-> two-way coupling)."""
    mu_f = params[_P_MU]
    rho_f = params[_P_RHO]
    d = 2.0 * r
    urel = wp.vec3(0.0, -vy[0], 0.0)
    speed = wp.length(urel)
    speed_safe = wp.max(speed, floor)
    re_safe = rho_f * d * speed_safe / mu_f
    phi = 1.0 + params[_P_SN_A] * wp.pow(re_safe, params[_P_SN_B])
    fout[0] = (3.0 * 3.14159265358979 * mu_f * d * phi) * urel[1]


def g4_force_jacobian(floor):
    """d(F_y)/d(v_y) at v_rel = 0 (the §2.1 trap). Returns the state-Jacobian;
    NaN under floor=0 confirms the |u|^0.687 inf adjoint; finite under the
    SPEED_FLOOR confirms C's G-4 fix resolves it."""
    vy = wp.zeros(1, dtype=float, requires_grad=True)   # v_y = 0 -> u_rel = 0
    params = wp.array([SN_A0, SN_B0, MU_F, RHO_F, 0.0, 0.0, 0.0],
                      dtype=float, requires_grad=True)
    fout = wp.zeros(1, dtype=float, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(sn_force_vy, dim=1, inputs=[vy, params, R_SN, floor, fout])
    tape.backward(loss=fout)
    return float(vy.grad.numpy()[0])


@wp.kernel
def sn_finalize(v: wp.array2d(dtype=wp.vec3), s: int, v_target: float,
                vterm: wp.array(dtype=float), loss: wp.array(dtype=float)):
    # settling is along -y; terminal velocity magnitude = -v_y (no sqrt ->
    # smooth, and v_y is well away from 0 at terminal so it would be safe anyway)
    vt = -v[s, 0][1]
    vterm[0] = vt
    dd = vt - v_target
    loss[0] = dd * dd


def sn_bisection_vterm(r, sn_a=SN_A0, sn_b=SN_B0):
    """Independent host solve of the SN force balance (mirrors C's T0-13
    _sn_terminal_bisection): 3 pi mu d v (1 + a Re^b) = V (rho_p-rho_f) g."""
    d = 2.0 * r
    weight = 4.0 / 3.0 * math.pi * r ** 3 * (RHO_P - RHO_F) * G
    lo, hi = 1e-9, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        re = RHO_F * d * mid / MU_F
        drag = 3.0 * math.pi * MU_F * d * mid * (1.0 + sn_a * re ** sn_b)
        if drag > weight:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


class SNSettle:
    """Pre-allocated double-buffered settling run for one sphere."""

    def __init__(self, r=R_SN, n_tau=20.0, dt=1.0e-4):
        self.r = r
        d = 2.0 * r
        self.mass = 4.0 / 3.0 * math.pi * r ** 3 * RHO_P
        self.tau = RHO_P * d * d / (18.0 * MU_F)
        self.dt = dt
        self.steps = int(round(n_tau * self.tau / dt))
        g = dict(dtype=wp.vec3, requires_grad=True)
        self.v = wp.zeros((self.steps + 1, 1), **g)
        self.params = wp.zeros(7, dtype=float, requires_grad=True)
        self.vterm = wp.zeros(1, dtype=float, requires_grad=True)
        self.loss = wp.zeros(1, dtype=float, requires_grad=True)
        self.gravity = wp.vec3(0.0, -G, 0.0)

    def _reset(self, sn_a, sn_b):
        for a in (self.v, self.vterm, self.loss):
            a.zero_()
            if a.grad is not None:
                a.grad.zero_()
        if self.params.grad is not None:
            self.params.grad.zero_()
        self.params.assign(np.array([sn_a, sn_b, MU_F, RHO_F, 0.0, 0.0, 0.0],
                                    dtype=np.float32))

    def run(self, sn_a=SN_A0, sn_b=SN_B0, grad_of=None, v_target=0.0,
            use_sn=1, floor=SPEED_FLOOR):
        self._reset(sn_a, sn_b)

        def steps_and_loss():
            for s in range(self.steps):
                wp.launch(sn_drag_step, dim=1,
                          inputs=[self.v, self.params, s, self.r, self.mass,
                                  self.gravity, use_sn, 1, floor, self.dt])
            wp.launch(sn_finalize, dim=1,
                      inputs=[self.v, self.steps, v_target, self.vterm,
                              self.loss])

        grad_a = grad_b = None
        if grad_of is None:
            steps_and_loss()
        else:
            tape = wp.Tape()
            with tape:
                steps_and_loss()
            tape.zero()
            tape.backward(loss=self.vterm if grad_of == "vterm" else self.loss)
            grad_a = float(self.params.grad.numpy()[_P_SN_A])
            grad_b = float(self.params.grad.numpy()[_P_SN_B])
        return {"vterm": float(self.vterm.numpy()[0]),
                "loss": float(self.loss.numpy()[0]),
                "grad_sn_a": grad_a, "grad_sn_b": grad_b}


# ============================================================================
# PoC-3b: Ergun packed-bed pressure drop (Gidaspow eps<0.8 branch)
# ============================================================================

_PB_VISC, _PB_INER, _PB_MU, _PB_RHO = 0, 1, 2, 3


@wp.kernel
def ergun_dp(
    params: wp.array(dtype=float),
    eps: float, d: float, u_s: float, length: float, floor: float,
    dp_target: float,
    dp_out: wp.array(dtype=float), loss: wp.array(dtype=float),
):
    """Uniform packed bed pressure drop (mirrors porous_drag _porous_drag
    Ergun branch: beta -> S = beta*u_rel -> dp = S/eps*L, integrates to Ergun).
    Frozen bed, steady -> single eval, no time loop. dp is LINEAR in both
    calibration leaves (visc, iner) -> a convex/linear inverse problem."""
    mu_f = params[_PB_MU]
    rho_f = params[_PB_RHO]
    urel = u_s / eps                                    # interstitial - 0
    speed = wp.max(urel, floor)
    one_m_e = 1.0 - eps
    beta = (params[_PB_VISC] * one_m_e * one_m_e * mu_f / (eps * d * d)
            + params[_PB_INER] * one_m_e * rho_f * speed / d)
    s_sink = beta * urel                                # slab drag density
    dp = s_sink / eps * length
    dp_out[0] = dp
    dd = dp - dp_target
    loss[0] = dd * dd


def ergun_dp_dl_host(u_s, eps, d, visc=ERGUN_VISC0, iner=ERGUN_INER0):
    """Analytic Ergun dp/dL (mirrors C's T0-14 ergun_dp_dl reference)."""
    return (visc * MU_F * (1.0 - eps) ** 2 * u_s / (eps ** 3 * d * d)
            + iner * RHO_F * (1.0 - eps) * u_s ** 2 / (eps ** 3 * d))


def bed_eps(r=R_BED, spacing=BED_SPACING):
    a = spacing * r
    return 1.0 - (4.0 / 3.0 * math.pi * r ** 3) / a ** 3


class ErgunBed:
    def __init__(self, r=R_BED, spacing=BED_SPACING, n_layers=10):
        self.r = r
        self.d = 2.0 * r
        self.eps = bed_eps(r, spacing)
        self.length = n_layers * spacing * r
        self.params = wp.zeros(4, dtype=float, requires_grad=True)
        self.dp = wp.zeros(1, dtype=float, requires_grad=True)
        self.loss = wp.zeros(1, dtype=float, requires_grad=True)

    def run(self, u_s, visc=ERGUN_VISC0, iner=ERGUN_INER0, grad_of=None,
            dp_target=0.0):
        for a in (self.dp, self.loss):
            a.zero_()
            if a.grad is not None:
                a.grad.zero_()
        if self.params.grad is not None:
            self.params.grad.zero_()
        self.params.assign(np.array([visc, iner, MU_F, RHO_F], dtype=np.float32))

        def evaluate():
            wp.launch(ergun_dp, dim=1,
                      inputs=[self.params, self.eps, self.d, u_s, self.length,
                              SPEED_FLOOR, dp_target, self.dp, self.loss])

        g_visc = g_iner = None
        if grad_of is None:
            evaluate()
        else:
            tape = wp.Tape()
            with tape:
                evaluate()
            tape.zero()
            tape.backward(loss=self.dp if grad_of == "dp" else self.loss)
            g_visc = float(self.params.grad.numpy()[_PB_VISC])
            g_iner = float(self.params.grad.numpy()[_PB_INER])
        return {"dp": float(self.dp.numpy()[0]), "loss": float(self.loss.numpy()[0]),
                "grad_visc": g_visc, "grad_iner": g_iner}


# -- FD comparator (codex_E01 module, inline fallback) -----------------------

def get_fd_report():
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from fd_check import fd_report
        return fd_report, "fd_check.py (codex_E01)"
    except ImportError:
        def fd_report(f, x0, h_rels=(1e-1, 3e-2, 1e-2, 3e-3), consistency_tol=0.05):
            scan = [{"h_rel": hr, "h": hr * abs(x0),
                     "fd": (f(x0 + hr * abs(x0)) - f(x0 - hr * abs(x0)))
                     / (2.0 * hr * abs(x0))} for hr in h_rels]
            best, spread = None, float("inf")
            for a, b in zip(scan[:-1], scan[1:]):
                sp = abs(a["fd"] - b["fd"]) / max(abs(a["fd"]), abs(b["fd"]), 1e-30)
                if sp < spread:
                    spread, best = sp, (a, b)
            return {"scan": scan, "value": 0.5 * (best[0]["fd"] + best[1]["fd"]),
                    "uncertainty": 0.5 * abs(best[0]["fd"] - best[1]["fd"]),
                    "rel_spread": spread, "consistent": spread < consistency_tol,
                    "n_evals": 2 * len(h_rels)}
        return fd_report, "inline fallback"


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================================
# gates
# ============================================================================

def gate_machinery(out):
    print("\n== gate machinery: SN settling forward fidelity + G-4 floor ==")
    sim = SNSettle()
    print(f"  N=1  steps={sim.steps}  tau={sim.tau:.3e}s  dt={sim.dt:g}")
    # forward fidelity: terminal velocity vs independent SN bisection (C T0-13)
    fwd = sim.run(grad_of="vterm")
    v_ref = sn_bisection_vterm(R_SN)
    v_stokes = (RHO_P - RHO_F) * G * (2 * R_SN) ** 2 / (18.0 * MU_F)
    rel_fwd = abs(fwd["vterm"] - v_ref) / v_ref
    re_t = RHO_F * 2 * R_SN * fwd["vterm"] / MU_F
    print(f"  forward v_term={fwd['vterm']:.6e}  SN bisection={v_ref:.6e}  "
          f"(rel {rel_fwd:.2e}, Re_t={re_t:.2f}, vs Stokes {v_stokes:.4e} "
          f"=> SN corr {100 * (1 - fwd['vterm'] / v_stokes):.0f}%)")
    rerun = sim.run(grad_of="vterm")
    rep = abs(fwd["grad_sn_a"] - rerun["grad_sn_a"]) / max(abs(fwd["grad_sn_a"]),
                                                           1e-30)
    print(f"  tape d(v_term)/d(SN_a)={fwd['grad_sn_a']:+.4e}  "
          f"d/d(SN_b)={fwd['grad_sn_b']:+.4e}  (rerun rel diff {rep:.1e}; "
          f"sign<0 = more drag -> slower: {fwd['grad_sn_a'] < 0})")
    # coefficient gradient is structurally floor-safe in monotonic settling
    # (the urel prefactor zeroes the SN-coeff adjoint at the only exact
    # zero-crossing, t=0); the §2.1 trap lives on the STATE/velocity Jacobian:
    j_on = g4_force_jacobian(SPEED_FLOOR)
    j_off = g4_force_jacobian(0.0)
    trap_on_state = not math.isfinite(j_off)
    print(f"  G-4 state-Jacobian d(F_y)/d(v_y) at u_rel=0: floor ON={j_on:+.4e} "
          f"(finite), floor OFF={j_off} (NaN/inf={trap_on_state})")
    print(f"  -> §2.1 trap real on state grad; C's SPEED_FLOOR resolves it "
          f"(load-bearing for two-way coupling, not for 1-way coeff calib)")
    ok = (rel_fwd < 1e-2 and math.isfinite(fwd["grad_sn_a"])
          and fwd["grad_sn_a"] < 0.0          # more drag (bigger a) -> slower
          and rep < 1e-6                       # CPU determinism
          and math.isfinite(j_on))             # the G-4 fix keeps state grad finite
    out["machinery"] = {"steps": sim.steps, "v_term": fwd["vterm"],
                        "v_sn_bisection": v_ref, "rel_fwd": rel_fwd,
                        "re_t": re_t, "grad_sn_a": fwd["grad_sn_a"],
                        "grad_sn_b": fwd["grad_sn_b"], "rerun_rel_diff": rep,
                        "g4_state_jac_floor_on": j_on,
                        "g4_state_jac_floor_off": j_off,
                        "g4_trap_on_state_grad": trap_on_state, "pass": bool(ok)}
    print(f"  gate machinery -> {'PASS' if ok else 'FAIL'}")
    return ok


def gate_a(out):
    print("\n== gate A: SN tape vs central-FD scan (smooth-param contrast) ==")
    fd_report, src = get_fd_report()
    print(f"  comparator: {src}")
    sim = SNSettle()
    rows, n_ok = [], 0
    for leaf, name, x0 in (("a", "SN_a(0.15)", SN_A0), ("b", "SN_b(0.687)", SN_B0)):
        rt = sim.run(grad_of="vterm")
        tape_g = rt["grad_sn_a"] if leaf == "a" else rt["grad_sn_b"]
        if leaf == "a":
            rep = fd_report(lambda a: sim.run(sn_a=a)["vterm"], x0)
        else:
            rep = fd_report(lambda b: sim.run(sn_b=b)["vterm"], x0)
        spread = rep.get("rel_spread")
        if spread is None:                       # codex_E01 nests it in best_pair
            spread = rep.get("best_pair", {}).get("rel_spread", float("nan"))
        rel = abs(tape_g - rep["value"]) / max(abs(tape_g), abs(rep["value"]), 1e-30)
        # smooth map: demand FD-consistent across step sizes AND tight tape match
        agree = bool(rep["consistent"] and rel < 0.02)
        n_ok += agree
        rows.append({"leaf": name, "tape": tape_g, "fd_value": rep["value"],
                     "fd_consistent": rep["consistent"], "fd_rel_spread": spread,
                     "rel_diff_tape_vs_fd": rel, "agree": agree})
        print(f"  d(v_term)/d({name}): tape={tape_g:+.4e}  "
              f"FD={rep['value']:+.4e} (consistent={rep['consistent']}, "
              f"spread={spread:.1e})  rel diff={rel:.1e} "
              f"-> {'agree' if agree else 'DISAGREE'}")
    print("  (contrast PoC-2: contact gradients needed windowing + had FD "
          "inconsistency; smooth drag params are FD-tight across all h)")
    ok = n_ok == 2
    out["gate_a"] = {"comparator": src, "points": rows, "pass": bool(ok)}
    print(f"  gate A ({n_ok}/2 leaves agree) -> {'PASS' if ok else 'FAIL'}")
    return ok


def gate_b(out, a_star=SN_A0, a_init=0.40):
    print(f"\n== gate B: calibrate SN coeff from {a_init} to match target ==")
    sim = SNSettle()
    v_star = sim.run(sn_a=a_star)["vterm"]       # self-consistent target
    print(f"  target v_term={v_star:.6e} (generated at SN_a={a_star})")
    a, hist, n_sims, converged = a_init, [], 1, False
    for it in range(8):
        r = sim.run(sn_a=a, grad_of="vterm", v_target=v_star)
        n_sims += 1
        resid = r["vterm"] - v_star
        hist.append({"it": it, "sn_a": a, "v_term": r["vterm"],
                     "resid": resid, "grad": r["grad_sn_a"]})
        if abs(resid) < 1e-4 * v_star:
            converged = True
            break
        if not r["grad_sn_a"]:
            break
        a = float(np.clip(a - resid / r["grad_sn_a"], 0.01, 1.0))
    err = abs(a - a_star)
    print(f"  Newton: SN_a -> {a:.5f} after {n_sims} sims (|err|={err:.5f})")
    # bisection baseline (v_term monotone decreasing in SN_a)
    lo, hi, bis_sims, bis_a = 0.01, 1.0, 0, None
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        vm = sim.run(sn_a=mid)["vterm"]; bis_sims += 1
        if abs(vm - v_star) < 1e-4 * v_star:
            bis_a = mid
            break
        # v_term decreases as SN_a increases
        if vm > v_star:
            lo = mid
        else:
            hi = mid
    bis_a = bis_a if bis_a is not None else 0.5 * (lo + hi)
    print(f"  bisection baseline: SN_a -> {bis_a:.5f} after {bis_sims} sims")
    # correctness = converged to the true coefficient; efficiency = beats the
    # gradient-free baseline (for ONE param the margin is modest, as PoC-2
    # noted -- the decisive adjoint win is multi-param, gate C)
    ok = converged and err < 1e-3 and n_sims <= bis_sims
    out["gate_b"] = {"a_star": a_star, "a_init": a_init, "v_target": v_star,
                     "newton": {"history": hist, "a_final": a, "abs_err": err,
                                "n_sims": n_sims, "converged": converged},
                     "bisection": {"a_final": bis_a, "n_sims": bis_sims},
                     "pass": bool(ok)}
    print(f"  gate B -> {'PASS' if ok else 'FAIL'}")
    return ok


def gate_c(out):
    print("\n== gate C: Ergun (150,1.75) two-param Gauss-Newton inversion ==")
    bed = ErgunBed()
    d = bed.d
    # operating points span the regimes: low u_s viscous-dominated (150 leverage),
    # high u_s inertial-dominated (1.75 leverage) -> (150,1.75) identifiable
    u_list = [0.005, 0.02, 0.05, 0.10]
    u_cross = ERGUN_VISC0 * MU_F * (1 - bed.eps) / (ERGUN_INER0 * RHO_F * d)
    print(f"  eps={bed.eps:.4f}  L={bed.length:.4e}m  d={d:g}  "
          f"visc=inert crossover u_s={u_cross:.3f}m/s")
    # self-consistent targets at true (150,1.75); verify vs analytic Ergun
    targets, jac_check = [], []
    for u in u_list:
        dp = bed.run(u)["dp"]
        dp_analytic = ergun_dp_dl_host(u, bed.eps, d) * bed.length
        targets.append(dp)
        # tape Jacobian row vs analytic linear coefficients (dp = visc*A+iner*B)
        gj = bed.run(u, grad_of="dp")
        A = MU_F * (1 - bed.eps) ** 2 * u / (bed.eps ** 3 * d * d) * bed.length
        B = RHO_F * (1 - bed.eps) * u * u / (bed.eps ** 3 * d) * bed.length
        jac_check.append({"u_s": u, "dp": dp, "dp_analytic": dp_analytic,
                          "rel_fwd": abs(dp - dp_analytic) / dp_analytic,
                          "grad_visc_tape": gj["grad_visc"], "grad_visc_exact": A,
                          "grad_iner_tape": gj["grad_iner"], "grad_iner_exact": B,
                          "rel_grad_visc": abs(gj["grad_visc"] - A) / abs(A),
                          "rel_grad_iner": abs(gj["grad_iner"] - B) / abs(B)})
        print(f"  u_s={u:.3f}: dp={dp:.3f}Pa (Ergun {dp_analytic:.3f}, "
              f"rel {jac_check[-1]['rel_fwd']:.1e})  "
              f"grad_visc tape/exact rel={jac_check[-1]['rel_grad_visc']:.1e}  "
              f"grad_iner rel={jac_check[-1]['rel_grad_iner']:.1e}")
    targets = np.array(targets)
    # Gauss-Newton from wrong init; dp linear in (visc,iner) -> 1 step exact
    visc, iner, hist = 100.0, 1.0, []
    for it in range(4):
        res, J = [], []
        for k, u in enumerate(u_list):
            g = bed.run(u, visc=visc, iner=iner, grad_of="dp")
            res.append(g["dp"] - targets[k])
            J.append([g["grad_visc"], g["grad_iner"]])
        res, J = np.array(res), np.array(J)
        rms = float(np.sqrt(np.mean(res ** 2)))
        hist.append({"it": it, "visc": visc, "iner": iner, "rms_resid": rms})
        print(f"  GN it{it}: visc={visc:.4f} iner={iner:.4f}  rms_resid={rms:.3e}Pa")
        if rms < 1e-6 * float(targets.mean()):
            break
        step = np.linalg.solve(J.T @ J, -J.T @ res)     # one backward/point = full row
        visc = float(np.clip(visc + step[0], 1.0, 1000.0))
        iner = float(np.clip(iner + step[1], 0.01, 20.0))
    err_visc, err_iner = abs(visc - ERGUN_VISC0), abs(iner - ERGUN_INER0)
    print(f"  recovered (visc,iner)=({visc:.4f},{iner:.4f})  "
          f"true=(150,1.75)  err=({err_visc:.3e},{err_iner:.3e})")
    grad_tight = all(j["rel_grad_visc"] < 1e-4 and j["rel_grad_iner"] < 1e-4
                     for j in jac_check)
    ok = bool(err_visc < 0.1 and err_iner < 0.01 and grad_tight
              and all(j["rel_fwd"] < 5e-3 for j in jac_check))
    out["gate_c"] = {"eps": bed.eps, "u_list": u_list, "u_crossover": u_cross,
                     "jacobian_check": jac_check, "gn_history": hist,
                     "recovered_visc": visc, "recovered_iner": iner,
                     "err_visc": err_visc, "err_iner": err_iner,
                     "grad_matches_analytic": grad_tight,
                     "note": "dp linear in both leaves -> convex inverse, one "
                             "GN step exact; one tape backward/point yields the "
                             "full (d/d150, d/d1.75) Jacobian row (adjoint "
                             "advantage: FD costs 2 evals per parameter).",
                     "pass": ok}
    print(f"  gate C -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="all",
                    choices=["machinery", "A", "B", "C", "all"])
    args = ap.parse_args()
    os.makedirs(RES_DIR, exist_ok=True)
    out = {"setup": {"g": G, "rho_f": RHO_F, "rho_p": RHO_P, "mu_f": MU_F,
                     "speed_floor": SPEED_FLOOR, "r_sn": R_SN, "r_bed": R_BED,
                     "sn_true": [SN_A0, SN_B0], "ergun_true": [ERGUN_VISC0,
                     ERGUN_INER0], "dtype": "fp32", "device": str(wp.get_device()),
                     "mirrors": "coupling/particle_fluid.py + porous_drag.py "
                                "@ origin/main (C, merged)"}}

    def checkpoint():
        with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(_clean(out), fh, indent=2)

    results = []
    if args.gate in ("machinery", "all"):
        results.append(("machinery", gate_machinery(out))); checkpoint()
    if args.gate in ("A", "all"):
        results.append(("A", gate_a(out))); checkpoint()
    if args.gate in ("B", "all"):
        results.append(("B", gate_b(out))); checkpoint()
    if args.gate in ("C", "all"):
        results.append(("C", gate_c(out))); checkpoint()
    out["verdict"] = {k: bool(v) for k, v in results}
    out["verdict"]["all_pass"] = all(v for _, v in results)
    checkpoint()
    print("\nGATES: " + "  ".join(f"{k}={'PASS' if v else 'FAIL'}"
                                  for k, v in results) + f"\n-> {RESULTS_PATH}")
    return 0 if out["verdict"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
