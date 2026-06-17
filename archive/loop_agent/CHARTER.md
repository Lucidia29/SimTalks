# Loop Charter — Agent-Gradient 闭环线（G-line）

> 立宪日期 2026-06-13。沿用主线 CHARTER 的双模型对抗环；本文件只记 G-line 的差异。

## 0. 目标
把已证实的可微能力（Case 4b 不动点伴随，L2b 双盲 rel ~1e-6）**暴露到 agent 层**。
现状：MCP 6 工具只能 run/query/render，Scene schema 只能描述前向；agent 请求不到梯度，
只能黑盒搜索 → 可微护城河在顶层不可见。G-line 补这条缝。

**端到端闭环**：自然语言标定目标 → agent 生成 Calibration Scene → `compute_gradient` 取梯度
→ `run_calibration` 反解 → 收敛报告。

## 1. 诚实的能力边界（写死，禁止过度宣称）
- 可微闭环**当前只覆盖两相 CFD-DEM 流化床（Case 4b）**：以稳态超额压降 (excess Δp) 为
  观测、标定 Gidaspow/Ergun 系数 (params[0]=150 黏性, params[1]=1.75 惯性)。
- **不覆盖任意 DEM 场景**：DemSim 路径尚不可微。Calibration block 设计成**可扩展**
  （observable/parameter 走注册表），但 G-line 首发只挂一族已证观测。
- 任何"agent 可微标定"的对外措辞必须带上这个边界。**Gate 是唯一真相**：没挂 gate 不算绿。

## 2. 角色（同主线）
| 角色 | 谁 | 职责 |
|---|---|---|
| Orchestrator/Architect/攻坚/终审 | **A** = Claude Opus 4.8（难点升 Max/Ultra） | 接口设计、核心 wiring、维护 STATE/LEDGER、里程碑摘要 |
| Implementer/对抗审/金标准 | **Codex** = gpt-5.5 @ xhigh（Bash 直驱） | 双盲 FD/前向金标准、对抗审 schema 与 MCP wiring、GN 收敛审 |
| 验收/不可逆 | **Rui** | G0–G3 里程碑各验收一次、merge to main、对外发布 |

## 3. 阶梯（每个独立可验收）
- **G0** Calibration schema + 声明式 fluidbed scene + 前向观测 —— scene 能声明
  parameters/observables/targets；前向 evaluate 出 excess Δp，与 `steady_adjoint_grad(...)[2]`
  对齐；Codex 双盲独立前向金标准。
- **G1** `compute_gradient` MCP 工具（**keystone**）—— agent 给 calibration scene，返回
  dObservable/dParameter（Jacobian），底层接 `steady_adjoint_grad`。Gate：MCP 梯度 ==
  直调 == Codex FD 金标准（L2b 双盲透过 agent 面再确认）。
- **G2** `run_calibration` MCP 工具 —— 包 GN 反解（case4b_invert 泛化读 scene），返回
  拟合参数 + 收敛史 + 残差。Gate：错初值 (120,2.2) 反解回 (150,1.75)，abs_err ~1e-6；
  Codex 对抗审 GN/收敛判据。
- **G3** 自然语言端到端 demo + 写入 showcase/platform_report —— NL 目标 → CalibrationSpec
  JSON → validate → run_calibration → 收敛报告（可复现脚本）。Gate：demo 可复现、数字溯源 LEDGER。

## 4. Rui 介入点
启动一次（"听从你的建议"已授权）· G0/G1/G2/G3 各验收一次 · merge to main · 对外发布 ·
卡死升级。其余 loop 内自转。

## 5. 产出落位
- 生产代码：`simtalks/calibration.py`（schema）+ `simtalks/mcp_server.py`（+2 工具）。
- 线内：`loop_agent/{STATE,LEDGER}.md` · `loop_agent/work/` · `loop_agent/gate/` · `loop_agent/tasks/`（Codex 简报）。

## 6. Codex 调用语法（同主线）
```bash
codex exec --cd C:/_Projects/SimTalks/main --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" \
  "阅读并严格执行 <brief 路径>。验收命令自己跑，迭代到绿。" < /dev/null
```
