# Loop STATE — Agent-Gradient 闭环线（G-line，A 维护）

updated: 2026-06-13（G0–G3 全绿 — agent-native 可微闭环完成）

## 当前阶段
**G0–G3 全绿 — Case 4b 可微能力已暴露到 agent 层。** 自然语言标定目标 → 声明式
CalibrationSpec → compute_gradient 取精确梯度 → run_calibration 端到端反解 → 前向校核，
全程走真 MCP 工具层。可微护城河第一次对 agent 可见可调。

## 进度总览
| 级 | 内容 | 状态 | 对账 |
|---|---|---|---|
| G0 | Calibration schema + 声明式 fluidbed scene + 前向观测 | ✅ gate PASS | 声明式 forward vs L2b 独立代码 **逐位一致 rel 0**（3 工况）+ **Codex 双盲金标准 rel 0**（已补完）|
| G1 | `compute_gradient` MCP（keystone：agent 取梯度） | ✅ gate PASS | agent 面梯度 vs 独立中心差分 rel 1e-9~1e-6；vs Codex L2b 双盲金标准 @0.025 rel ~1e-6 |
| G2 | `run_calibration` MCP（GN 端到端反解） | ✅ gate PASS | 错初值 (120,2.2)→(150,1.75) abs_err ~1e-6，converged |
| G3 | 自然语言 demo + showcase/report 写入 | ✅ gate PASS | MCP 工具层 demo 复现闭环；并入 V&V 回归（4 测全绿）|

## 产出
- 生产：`simtalks/calibration.py`（schema + forward + adjoint bridge + GN）·
  `simtalks/mcp_server.py`（+3 工具：get_calibration_schema / compute_gradient / run_calibration）。
- 线内：`loop_agent/gate/check_G0–G3.py` · `loop_agent/work/demo_calibration.py` ·
  `loop_agent/tasks/codex_G0_forward.md`。
- 回归：`tests/test_calibration_tools.py`（4 测）并入 V&V gate。
- 文档：`docs/showcase_feng.md`（案例 4 延伸）+ `docs/platform_report/report{,_en}.html`（§4.4 4c + §1 表 4c + 架构图 9 工具）+ 重生成 PDF。

## 验收命令（Rui，约 2 分钟）
```
.venv/Scripts/python loop_agent/gate/check_G0.py   # G0 GATE PASS（rel 0）
.venv/Scripts/python loop_agent/gate/check_G1.py   # G1 GATE PASS（梯度 keystone）
.venv/Scripts/python loop_agent/gate/check_G2.py   # G2 GATE PASS（反解回真值）
.venv/Scripts/python loop_agent/work/demo_calibration.py   # 端到端闭环叙事
```

## 升级/阻塞 + follow-up
- **Codex G0 双盲已补完**（配额恢复 2026-06-13）：golden_G0_forward.json，calibration vs Codex rel 0。无阻塞。
- follow-up（非阻塞）：几何泛化伴随（当前限验证床，越界显式报错）；纯 GPU BiCGStab；
  把伴随从 loop/work 提升进 simtalks/fluid（去耦 scratch 目录）。
