# Loop Charter — 双模型对抗环（simtalks adjoint 主线）

> 立宪日期 2026-06-12。本文件是 loop 的最高约定；改它需 Rui 批准。

## 0. 目标
单线深攻 **adjoint-at-convergence → Case 4b**：让梯度链穿过迭代流体求解器，
实现端到端可微的两相 CFD-DEM 闭合系数反解。阶梯 L0→L1→L2（见 spec/）。

## 1. 角色（两个强模型 + Rui）
| 角色 | 谁 | 职责 |
|---|---|---|
| Orchestrator / Architect / 攻坚 / 终审 | **A** = Claude（Opus 4.8；难点升 4.8 Max / Ultra） | 任务分解、收敛点接口设计、核心数值 kernel 攻坚、架构+物理终审、调度整个 loop、维护 STATE/LEDGER、写里程碑摘要给 Rui |

> 注（2026-06-13）：Fable 5 因政策原因停用。原计划"难点切 Fable"改为"难点升 Opus 4.8 Max / Ultra"。L0 已证 Opus 4.8 足以攻原理验证；L1/L2 的硬数学按需升 Max/Ultra。
| Implementer / 对抗审 / 金标准 / 第二意见 | **Codex** = gpt-5.5 @ xhigh（CLI，A 用 Bash 直驱） | 标准件实现、独立 FD 金标准对照、对抗审 A 写的代码、数值方法独立第二意见 |
| 验收 / 不可逆决策 | **Rui** | 里程碑验收（L0/L1/L2 各一次）、merge to main、花钱跑 GPU、对外发布、卡死升级仲裁 |

## 2. 分工铁律（沿用 CODEX_DOCTRINE，9 天实践验证）
**派 Codex**：按 spec 的独立模块、测试资产/自检 gate、后处理/诊断工具、文档、
**对 A 的 kernel 的对抗审**、独立 FD 金标准。
**不派 Codex**：核心物理/数值 kernel（正确性风险集中 → A 写、A 守门）、需联网的任务
（codex 沙箱无网）、跨文件大重构（它无全局架构史）。

## 3. loop 内循环（每个工作单元 L* 走同一环）
```
A 写 spec(范围+验收判据+接口契约)
  → [A/Fable 攻核心数值 kernel] ∥ [Codex 做金标准/标准件/测试]   并行(双盲更佳)
  → A 合草稿 → 对抗审(Codex 审 A + A 审 Codex + A 做 G 守则/物理审)
  → 实现者 fix —— 内循环自动迭代到 review clean
  → Gate 脚本(adjoint vs FD 金标准 < tol? 回归绿? G-lint?)
  → 绿:A 写里程碑摘要 → Rui 5 分钟验收(只看绿+物理 sanity)
  → 红:回 fix;连续两轮无进展 → 升级 Rui
```

## 4. Rui 介入点（全程仅这些）
启动一次 · L0/L1/L2 各验收一次 · 任何 merge to main / 花钱 / 对外发布 ·
卡死升级。**其余一律 loop 内自转。**

## 5. 裁决与质量
- **Gate 是唯一真相**：能力主张必须挂 gate（数值对照/回归/lint），不挂 gate 不算绿。
- **争议走 judge panel 一次定**：A 与 Codex 方案冲突时，各出一版，A 对比择优 + 记 LEDGER，不反复扯皮。
- **双盲优先**：金标准（Codex）与核心实现（A）独立编写、互不看，殊途同归才可信。
- **对抗审默认敌意**：审查方预设"被审代码有错"，主动找数值/边界/G 守则漏洞。

## 6. 现实约束（诚实记录）
- Codex 经 codex CLI 调用，**可并发多个任务**（CLI 无"同时只能 1 个"的硬限制）——主线与 FEM 线的 Codex 任务可并行跑；仅在真撞 API 速率（429/quota）时退避重派。
- **登录可能失效**（session terminated）→ 需 Rui 跑一次 `codex login`（浏览器交互，只有他能做）。这是少数会打断"零参与"的点。
- codex 沙箱**无网络** → 文献查证由 A 用 WebSearch 做，不派 Codex。
- 物理 sanity 最终仍需 Rui 点头 —— 对抗审+gate 替代过程审查，不替代最终物理判断。

## 7. Codex 调用语法（A 用，Bash）
```bash
codex exec --cd <worktree绝对路径> --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" \
  "阅读并严格执行 <brief 路径> 中的任务简报。验收命令自己跑，迭代到绿。" < /dev/null
```
（`< /dev/null` 关 stdin 必须，否则挂起；brief 自包含放 loop/tasks/，按 BRIEF 格式。）

## 8. 总线文件
- `CHARTER.md` 本文件（宪法）· `STATE.md` 当前阶段+worker 状态+下一步（A 维护）
- `spec/L*.md` 工作单元规格（A 写，Codex/A 读）· `tasks/codex_*.md` Codex 简报
- `work/` 实现产出+双向 review · `gate/` gate 脚本+结果日志 · `LEDGER.md` 里程碑+验收+升级记录
