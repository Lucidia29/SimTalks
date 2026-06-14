"""G0 gate — Calibration schema + declarative fluidbed scene + forward observable.

Three checks:
  (1) CalibrationSpec validates and round-trips through JSON (dump -> reparse equal).
  (2) The declarative forward (simtalks.calibration.evaluate_observables) reproduces
      the steady excess Δp of the PROVEN, independent L2b code path
      (loop/work/adjoint_steady._make_solver) — same physics, two codebases.
  (3) If a Codex double-blind golden exists (gate/golden_G0_forward.json), the
      forward also matches it.  (Deferred when Codex quota is exhausted; check (2)
      is itself an independent cross-check via separate proven code.)

Run:  python loop_agent/gate/check_G0.py    (exit 0 = PASS)
"""
import json
import os
import sys

import numpy as np
import warp as wp

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, _MAIN)                                   # simtalks (production)
sys.path.insert(0, os.path.join(_MAIN, "loop", "work"))    # adjoint_steady (L2b ref)

wp.init()

from simtalks.calibration import (CalibrationSpec, FluidbedScene,             # noqa: E402
                                 CalibrationParameter, Observable, OperatingPoint,
                                 evaluate_observables, json_schema)

U_S_LIST = [0.015, 0.025, 0.035]
GOLDEN = os.path.join(_HERE, "golden_G0_forward.json")


def default_spec() -> CalibrationSpec:
    """Spec whose fluidbed defaults reproduce the L2b (adjoint_step) tiny config."""
    return CalibrationSpec(
        description="Case 4b fluidised-bed Gidaspow calibration (G-line default)",
        fluidbed=FluidbedScene(),     # defaults: N=4, ROW=8, LAYERS=4, R=5e-4, SPC=2.1
        parameters=[
            CalibrationParameter(name="Ergun viscous", target="gidaspow_viscous",
                                 init=150.0, lower=50.0, upper=300.0),
            CalibrationParameter(name="Ergun inertial", target="gidaspow_inertial",
                                 init=1.75, lower=0.5, upper=5.0),
        ],
        observables=[
            Observable(name="excess_dp", type="fluidbed_excess_dp",
                       operating_points=[OperatingPoint(u_s=u) for u in U_S_LIST]),
        ],
    )


def check_roundtrip(spec) -> bool:
    dumped = spec.model_dump_json()
    reparsed = CalibrationSpec.model_validate_json(dumped)
    ok = reparsed.model_dump() == spec.model_dump()
    # schema must be machine-discoverable
    sch = json_schema()
    ok = ok and isinstance(sch, dict) and "properties" in sch
    print(f"(1) schema round-trip + json_schema(): {'OK' if ok else 'FAIL'}")
    return ok


def reference_excess(u_s: float) -> float:
    """Independent forward excess from the proven L2b code (separate codebase)."""
    from adjoint_steady import _make_solver
    _, excess, _ = _make_solver(150.0, 1.75, u_s=u_s)
    return float(excess)


def main():
    spec = default_spec()
    ok1 = check_roundtrip(spec)

    fwd = evaluate_observables(spec)["excess_dp"]
    mine = np.array(fwd["value"])
    ref = np.array([reference_excess(u) for u in U_S_LIST])
    rel = np.abs(mine - ref) / (np.abs(ref) + 1e-300)
    print("(2) declarative forward vs L2b adjoint_steady (independent code):")
    for u, m, r, e in zip(U_S_LIST, mine, ref, rel):
        print(f"    u_s={u:.3f}  calibration={m:.10e}  adjoint_steady={r:.10e}  rel={e:.2e}")
    mono = bool(np.all(np.diff(mine) > 0))
    ok2 = bool(np.all(rel < 1e-10)) and mono and bool(np.all(np.isfinite(mine)))
    print(f"    monotone-in-u_s={mono}  -> {'OK' if ok2 else 'FAIL'}")

    ok3 = True
    if os.path.exists(GOLDEN):
        g = json.load(open(GOLDEN))
        gold = np.array(g["excess"])
        relg = np.abs(mine - gold) / (np.abs(gold) + 1e-300)
        print("(3) Codex double-blind golden:")
        for u, m, gg, e in zip(U_S_LIST, mine, gold, relg):
            print(f"    u_s={u:.3f}  calibration={m:.10e}  codex_golden={gg:.10e}  rel={e:.2e}")
        ok3 = bool(np.all(relg < 1e-8))
        print(f"    -> {'OK' if ok3 else 'FAIL'}")
    else:
        print("(3) Codex golden absent (quota-deferred) — skipped; check (2) holds the line.")

    ok = ok1 and ok2 and ok3
    print(f"\nG0 GATE {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
