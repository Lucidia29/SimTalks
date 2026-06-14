_ROOT = __file__.replace("\\", "/").rsplit("/loop/work/fd_reference_gmg.py", 1)[0]
__import__("sys").path.insert(0, _ROOT)

import numpy as np
import warp as wp

from simtalks.fluid.poisson_gmg import PoissonGMGVar3D


N = 16
H = 1.0 / N
THETA0 = 0.3
DEVICE = "cpu"
DEFAULT_H_RELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
_EPS = 1.0e-30

_SOLVER = PoissonGMGVar3D(n=N, h=H, device=DEVICE, top_open=True)
_AXIS = (np.arange(N, dtype=np.float64) + 0.5) / N


def _coefficient(theta):
    c_line = 1.0 + float(theta) * np.cos(np.pi * _AXIS)
    return np.broadcast_to(c_line[:, None, None], (N, N, N)).copy()


def _rhs():
    x = _AXIS[:, None, None]
    y = _AXIS[None, :, None]
    vals = np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.broadcast_to(vals, (N, N, N)).copy()


def _solve_with_info(theta):
    c_np = _coefficient(theta)
    b_np = _rhs()
    c_wp = wp.array(c_np, dtype=wp.float64, device=DEVICE)
    b_wp = wp.array(b_np, dtype=wp.float64, device=DEVICE)
    _SOLVER.set_coefficients(c_wp)
    p_wp, info = _SOLVER.solve(b_wp, tol=1e-12, max_cycles=60)
    return p_wp.numpy().copy(), info


def solve_forward(theta):
    p, _ = _solve_with_info(theta)
    return p


def objective(theta):
    p = solve_forward(theta)
    return float(np.sum(p * p) * H**3)


def _as_float(value):
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(f"expected scalar value, got shape {arr.shape}")
    out = float(arr)
    if not np.isfinite(out):
        raise ValueError(f"expected finite value, got {out!r}")
    return out


def _rel_diff(a, b):
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("inf")
    return float(abs(a - b) / max(abs(a), abs(b), _EPS))


def fd_report(f, theta, h_rels=DEFAULT_H_RELS, tol=0.05):
    theta = float(theta)
    tol = float(tol)
    if not np.isfinite(theta):
        raise ValueError(f"theta must be finite, got {theta!r}")
    if theta == 0.0:
        raise ValueError("theta must be nonzero for relative steps")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be positive and finite, got {tol!r}")

    estimates = []
    n_evals = 0
    for h_rel in h_rels:
        h_rel = float(h_rel)
        if not np.isfinite(h_rel) or h_rel <= 0.0:
            raise ValueError(f"h_rel must be positive and finite, got {h_rel!r}")
        h = h_rel * abs(theta)
        fp = _as_float(f(theta + h))
        fm = _as_float(f(theta - h))
        n_evals += 2
        estimates.append((fp - fm) / (2.0 * h))

    if len(estimates) < 2:
        raise ValueError("at least two step sizes are required")

    best_idx = 0
    best_rel = float("inf")
    for idx in range(len(estimates) - 1):
        rel = _rel_diff(estimates[idx], estimates[idx + 1])
        if rel < best_rel:
            best_idx = idx
            best_rel = rel

    a = float(estimates[best_idx])
    b = float(estimates[best_idx + 1])
    return {
        "value": float(0.5 * (a + b)),
        "uncertainty": float(0.5 * abs(a - b)),
        "consistent": bool(best_rel < tol),
        "n_evals": int(n_evals),
    }


def gradient(theta):
    return {"dL_dtheta": fd_report(objective, theta)}


def _gate_forward():
    p, info = _solve_with_info(THETA0)
    val = float(np.sum(p * p) * H**3)
    ok_main = bool(info["converged"]) and np.isfinite(val) and val > 0.0

    p0, info0 = _solve_with_info(0.0)
    val0 = float(np.sum(p0 * p0) * H**3)
    ok_zero = bool(info0["converged"]) and np.isfinite(val0) and val0 > 0.0

    ok = bool(ok_main and ok_zero)
    print(
        "gate-forward: "
        f"{'PASS' if ok else 'FAIL'} "
        f"theta={THETA0:.6g} L={val:.16e} cycles={info['cycles']} "
        f"converged={info['converged']} "
        f"theta0_L={val0:.16e} theta0_cycles={info0['cycles']} "
        f"theta0_converged={info0['converged']}"
    )
    return ok


def _gate_grad():
    report = gradient(THETA0)["dL_dtheta"]
    ok = bool(report["consistent"])
    print(
        "gate-grad: "
        f"{'PASS' if ok else 'FAIL'} "
        f"value={report['value']:.16e} "
        f"uncertainty={report['uncertainty']:.3e} "
        f"consistent={report['consistent']} "
        f"n_evals={report['n_evals']}"
    )
    return ok, report


def main():
    ok_forward = _gate_forward()
    ok_grad, report = _gate_grad()
    ok = bool(ok_forward and ok_grad)
    print(f"ALL: {'PASS' if ok else 'FAIL'}")
    if ok:
        print(f"CODEX_L1_DONE dL/dtheta={report['value']:.16e}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

# codex_L1 done
