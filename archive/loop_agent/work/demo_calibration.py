"""G3 — agent-native differentiable calibration, end to end through the MCP layer.

The story this demonstrates: a natural-language calibration request becomes a
declarative CalibrationSpec, the agent inspects EXACT sensitivities via the
differentiable surface (not black-box probing), then closes the loop with one
inverse solve — measured observations in, calibrated coefficients out.

Every step goes through the real MCP tool functions in simtalks.mcp_server
(get_calibration_schema / compute_gradient / run_calibration), the same code an
agent calls over stdio.

Reproducibility note: the "measured" excess-Δp targets are generated once from
the true coefficients (150, 1.75) so the demo is deterministic.  In real use the
targets are lab/plant measurements; nothing else changes.

Run:  python loop_agent/work/demo_calibration.py
"""
import json
import os
import sys

import warp as wp

_MAIN = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _MAIN)
wp.init()

from simtalks import mcp_server as srv                                       # noqa: E402
from simtalks.calibration import (CalibrationSpec, FluidbedScene,           # noqa: E402
                                 CalibrationParameter, Observable, OperatingPoint,
                                 evaluate_observables)

U_S_LIST = [0.015, 0.025, 0.035]
TRUE = (150.0, 1.75)
INIT = (120.0, 2.2)

NL_REQUEST = (
    "我有一组流化床稳态实验：在表观气速 0.015 / 0.025 / 0.035 m/s 下测得超额压降\n"
    "（扣除静水头后的入口压降）。颗粒床、流体、几何已知。请帮我反求 Ergun/Gidaspow\n"
    "曳力闭合的两个系数（黏性项 ~150、惯性项 ~1.75），使模型重现实测压降。")


def line(c="-"):
    print(c * 72)


def main():
    line("=")
    print("STEP 0 — 自然语言标定请求（实验员视角）")
    line("=")
    print(NL_REQUEST)

    # STEP 1 — agent discovers the inverse-problem input space
    line()
    print("STEP 1 — agent 调 get_calibration_schema() 学习可声明的反问题结构")
    line()
    sch = srv.get_calibration_schema()
    print(f"  schema title: {sch.get('title')}   top-level fields: "
          f"{list(sch.get('properties', {}))}")

    # (offline) synthesise the 'measured' targets from the true coefficients
    truth_spec = CalibrationSpec(
        fluidbed=FluidbedScene(),
        parameters=[CalibrationParameter(name="v", target="gidaspow_viscous", init=TRUE[0]),
                    CalibrationParameter(name="i", target="gidaspow_inertial", init=TRUE[1])],
        observables=[Observable(name="excess_dp", type="fluidbed_excess_dp",
                                operating_points=[OperatingPoint(u_s=u) for u in U_S_LIST])])
    measured = evaluate_observables(truth_spec)["excess_dp"]["value"]
    print("  实测超额压降 [Pa]:", "  ".join(f"{u}->{m:.3f}" for u, m in zip(U_S_LIST, measured)))

    # STEP 2 — agent writes the CalibrationSpec (wrong initial guess + measured targets)
    line()
    print("STEP 2 — agent 生成 CalibrationSpec（错初值 (120, 2.2) + 实测 targets）")
    line()
    spec = CalibrationSpec(
        description="流化床 Gidaspow 曳力系数反求（excess Δp 标定）",
        fluidbed=FluidbedScene(),
        parameters=[
            CalibrationParameter(name="Ergun viscous", target="gidaspow_viscous",
                                 init=INIT[0], lower=50.0, upper=300.0),
            CalibrationParameter(name="Ergun inertial", target="gidaspow_inertial",
                                 init=INIT[1], lower=0.5, upper=5.0)],
        observables=[Observable(name="excess_dp", type="fluidbed_excess_dp",
                                operating_points=[OperatingPoint(u_s=u, target=m)
                                                  for u, m in zip(U_S_LIST, measured)])])
    spec_json = spec.model_dump_json()
    print(f"  CalibrationSpec JSON ({len(spec_json)} chars) — validated by pydantic on parse.")

    # STEP 3 — differentiable inspection: exact sensitivities, not black-box probing
    line()
    print("STEP 3 — agent 调 compute_gradient()：拿到精确灵敏度（伴随，非有限差分）")
    line()
    grad = srv.compute_gradient(spec_json)["excess_dp"]
    print(f"  {'u_s':>7} {'predicted':>11} {'measured':>11} {'∂/∂viscous':>13} {'∂/∂inertial':>13}")
    for k, u in enumerate(U_S_LIST):
        jr = grad["jacobian"][k]
        print(f"  {u:>7.3f} {grad['value'][k]:>11.4f} {grad['target'][k]:>11.4f}"
              f" {jr[0]:>13.4e} {jr[1]:>13.4e}")
    print("  → 模型当前预测偏离实测；灵敏度告诉 agent 每个系数该往哪走（可微护城河）。")

    # STEP 4 — close the loop: one differentiable inverse solve
    line()
    print("STEP 4 — agent 调 run_calibration()：端到端可微反解（Gauss-Newton over adjoint）")
    line()
    out = srv.run_calibration(spec_json)
    for h in out["history"]:
        print(f"  iter {h['iter']}: θ=({h['theta'][0]:.5f}, {h['theta'][1]:.5f})  "
              f"|r|={h['residual_norm']:.3e}")
    f0, f1 = out["fitted"]
    print(f"\n  标定结果: viscous={f0:.5f}  inertial={f1:.5f}   "
          f"(真值 {TRUE[0]}, {TRUE[1]})")
    print(f"  converged={out['converged']}  iterations={out['iterations']}  "
          f"final |r|={out['residual_norm']:.2e}")

    # STEP 5 — forward verification: fitted coefficients reproduce the measurements
    line()
    print("STEP 5 — 前向校核：用标定系数重算压降，与实测对比")
    line()
    fit_spec = CalibrationSpec(
        fluidbed=FluidbedScene(),
        parameters=[CalibrationParameter(name="v", target="gidaspow_viscous", init=f0),
                    CalibrationParameter(name="i", target="gidaspow_inertial", init=f1)],
        observables=[Observable(name="excess_dp", type="fluidbed_excess_dp",
                                operating_points=[OperatingPoint(u_s=u) for u in U_S_LIST])])
    repred = evaluate_observables(fit_spec)["excess_dp"]["value"]
    maxerr = max(abs(a - b) for a, b in zip(repred, measured))
    for u, m, p in zip(U_S_LIST, measured, repred):
        print(f"  u_s={u:.3f}  measured={m:.4f}  refit={p:.4f}  |Δ|={abs(p - m):.2e}")
    line("=")
    ok = out["converged"] and abs(f0 - TRUE[0]) < 1e-2 and abs(f1 - TRUE[1]) < 1e-2
    print(f"闭环{'成功' if ok else '失败'}：自然语言目标 → 声明式 Scene → 可微梯度 → 反解收敛 "
          f"(max refit error {maxerr:.2e} Pa)")
    line("=")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
