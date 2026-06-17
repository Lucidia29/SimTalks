# Loop LEDGER — G-line 里程碑 / 验收 / 升级记录

> G-line 目标：把 Case 4b 不动点伴随（主线 L2b 已证，双盲 rel ~1e-6）暴露到 agent 层。

## G0 — Calibration schema + 声明式 fluidbed scene + 前向观测　🟢 gate PASS
- **日期**：2026-06-13
- **结论**：声明式 CalibrationSpec（parameters/observables/targets）+ FluidbedScene（原始量推导
  几何/孔隙度）+ 注册表（PARAM_TARGETS / OBSERVABLE_TYPES）+ 前向 `evaluate_observables` 出 excess Δp。
- **对账**：声明式前向 vs 已证 L2b 代码 `adjoint_steady._make_solver`（独立代码路径）3 工况
  **逐位一致 rel 0.00e+00**，且 excess 随 u_s 单调增。schema validate + dump 往返合法 + json_schema 可发现。
- **Codex 双盲（已补完，配额恢复 2026-06-13）**：Codex 独立驱动 TwoPhaseFluid3D 产出
  `golden_G0_forward.json`，calibration 前向 vs Codex 金标准 3 工况 **rel 0.00e+00（位级一致）**。
  check (2) L2b 独立代码 + (3) Codex 双盲，双独立守门，非自证。
- **产出**：`simtalks/calibration.py`（schema+forward）· `loop_agent/gate/check_G0.py` ·
  `loop_agent/tasks/codex_G0_forward.md` · `loop_agent/work/codex_forward_golden.py`（Codex）·
  `loop_agent/gate/golden_G0_forward.json`（Codex 金标准）。

## G1 — compute_gradient MCP（keystone：agent 取精确梯度）　🟢 gate PASS
- **日期**：2026-06-13
- **结论**：`compute_jacobian`（agent 面，即 compute_gradient MCP 工具底层）经不动点伴随返回精确
  d(excess)/d(param)。几何守卫：越验证床显式 NotImplementedError，不给静默错梯度。
- **对账**：(A) agent 面伴随梯度 vs 独立中心差分，3 工况×2 参数 **rel 1e-9~1e-6**；
  (B) vs Codex L2b 双盲金标准 @u_s=0.025（dp0=6.597366e-2、dp1=1.830387e0）**rel 2.5e-7 / 4.2e-6**。
  value/forward 一致性 OK。
- **诚实**：新鲜 3 工况 Codex 金标准待配额恢复重派；(A) 独立方法（FD vs 伴随）已逐点守住。
- **产出**：`simtalks/calibration.py`（adjoint bridge）· `simtalks/mcp_server.py`（get_calibration_schema /
  compute_gradient）· `loop_agent/gate/check_G1.py`。

## G2 — run_calibration MCP（GN 端到端反解）　🟢 gate PASS
- **日期**：2026-06-13
- **结论**：`run_calibration` 包列缩放 Gauss-Newton（case4b_invert 泛化读 spec 的 params/observables/targets）。
- **对账**：自洽 targets（真值 150,1.75 生成）→ 错初值 (120,2.2) 反解回 **(149.99999, 1.75000)**，
  abs_err (-6.8e-6, 1.0e-8)，converged，3 iter（一步有效 GN + 确认）。欠定守卫（残差<参数报错）。
- **产出**：`simtalks/calibration.py`（run_calibration）· `simtalks/mcp_server.py`（run_calibration）·
  `loop_agent/gate/check_G2.py`。

## G3 — 自然语言端到端 demo + showcase/report 写入　🟢 gate PASS
- **日期**：2026-06-13
- **结论**：`demo_calibration.py` 走**真 MCP 工具层**（srv.get_calibration_schema / compute_gradient /
  run_calibration）演示完整闭环：自然语言请求 → CalibrationSpec → 灵敏度谱 → 反解 → 前向校核。
  错初值反解回真值，前向重算压降与实测 **max error 0.00e+00 Pa**。
- **回归**：`tests/test_calibration_tools.py`（4 测：schema/梯度符号有限性/反解回真值/越界几何报错）
  并入 V&V gate，与既有 test_mcp_tools.py 共 7 测全绿（49.6s）。
- **文档**：`docs/showcase_feng.md`（案例 4 延伸 + 三句话 ③ 升级）· `docs/platform_report/report{,_en}.html`
  （§4.4 新增 4c + §1 摘要表 4c 行 + 架构图 6→9 工具）· 重生成 platform_report{,_en}.pdf。
- **产出**：`loop_agent/work/demo_calibration.py` · `loop_agent/gate/check_G3.py`。

## G-line 收口
**Case 4b 可微能力已暴露到 agent 层**——agent 不再黑盒试错，声明目标即可取精确梯度、一步反解。
follow-up（非阻塞）：几何泛化伴随、纯 GPU BiCGStab、伴随提升进 simtalks/fluid。
