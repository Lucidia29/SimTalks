# Loop Charter — FEM 线（显式动力学求解器 + DEM-FEM 单向耦合）

> 立宪 2026-06-13。FEM 线在**独立 worktree** `C:\_Projects\SimTalks\fem`（分支 feat/solid），
> 与 adjoint 主线（main worktree 的 loop/）git 完全隔离、并行跑，同为「双模型对抗环」。
> FEM session 启动后先读：本文件 → docs/ARCHITECTURE.md → simtalks/core/couplers.py（Coupler 接口）
> → docs/provenance_register.md 头部（clean-room）。（loop 范式见下文 §3，自包含，无需读主线 loop/。）

## 0. 目标
补 simtalks 唯一的框架级物理域缺口：**显式动力学 FEM**（Tet4 线弹性）+ **DEM→FEM 单向耦合**。
让 DEM+CFD+MBD+热+FEM 五域覆盖 DEM 工业耦合主场景。

## 1. 角色（两个强模型 + Rui + 主线 A）
| 角色 | 谁 | 职责 |
|---|---|---|
| FEM Orchestrator / 架构 / 核心攻坚 / 终审 | **FEM-S** = 这个 Claude session（Opus 4.8；硬点升 Max/Ultra） | 拆任务、写 spec、FEM 单元/积分器核心 kernel、对抗审、调度本线 loop、维护 loop_fem/STATE+LEDGER、写里程碑摘要给 Rui、**commit 到 feat/solid** |
| Implementer / 双盲金标准 / 对抗审 | **Codex** = gpt-5.5 @ xhigh（CLI，FEM-S 用 Bash 直驱，**可与主线 Codex 并发**，CLI 无"只能 1 个"硬限制） | 标准件实现（装配/节点力分配/IO/测试脚手架）、独立解析/FD 金标准、对抗审 FEM-S 的 kernel |
| 验收 / 不可逆决策 | **Rui** | 里程碑验收（F0/F1）、是否 merge 到 main、是否启 F2 |
| **全仓架构 + merge gatekeeper** | **主线 A** = Rui 的另一个 session（main worktree 跑 adjoint） | FemCoupler 接口把关、provenance 编号协调、F2 的 sim.py 写窗口协调、**把 feat/solid merge 到 main**。FEM-S 自己 commit feat/solid，但**不直接 merge main**——gate 绿后报 A 统一 merge |

## 2. 分工铁律（沿用主线 CODEX_DOCTRINE）
**派 Codex**：按 spec 的独立模块、测试资产/自检 gate、后处理/诊断、文档、**对 FEM-S kernel 的对抗审**、独立解析/FD 金标准。
**不派 Codex**：核心物理 kernel（FEM 单元/积分器，FEM-S 自己写 + 守门）、需联网、跨文件大重构。

## 3. loop 内循环（每个子阶梯 F* 同一环；这就是 loop 范式，自包含）
```
FEM-S 写 spec（范围+验收判据+接口契约）
  → [FEM-S 攻核心 kernel] ∥ [Codex 双盲金标准/标准件/测试]   并行（双盲更佳）
  → 合草稿 → 对抗审（Codex 审 FEM-S + FEM-S 审 Codex + FEM-S 做 G 守则/物理审）
  → 实现者 fix —— 内循环自动迭代到 review clean
  → Gate 脚本（FEM 量 vs 解析/FD 金标准 < tol；patch test 机器精度）
  → 绿：FEM-S commit feat/solid + 写里程碑摘要 → Rui 5 分钟验收（绿 + 物理 sanity）
  → 红：回 fix；连续两轮无进展 → 升级 Rui
```
**Gate 是唯一真相**；**双盲优先**（金标准与核心实现独立编写、互不看）；**对抗审默认敌意**（审查方预设被审代码有错）。

## 4. 子阶梯（每个独立可验收里程碑，不让 Rui 认知掉队）
- **F0 — 纯显式 FEM 求解器最小原型**（不碰 DEM）。`simtalks/solid/fem_explicit.py`：Tet4（4 节点线性四面体）+ 线弹性（Hooke）+ lumped mass（对角）+ central difference（leapfrog）。最小 kernel：`compute_internal_force`（per-element BᵀσVₑ，Tet4 的 B 为常数，一次性算）、`assemble_lumped_mass`（ρVₑ/4 分 4 节点，one-shot）、`integrate_central_diff`（per-node v+=dt·f/m；x+=dt·v）。
  **验收（双盲）**：① **patch test**（施加常应变位移场，单元精确再现应力到机器精度 —— 必过，验 B 矩阵/装配）；② 一个**弹性动力学锚**：弹性杆纵波速 c=√(E/ρ)（测波前 vs c·t）或**准静态**悬臂梁尖端挠度 vs Euler-Bernoulli δ=FL³/(3EI)（缓慢加载/阻尼到静态）。**⚠️ 禁用"球撞板 vs Timoshenko 静态解"——动态冲击对不齐静态解析。**
- **F1 — FemCoupler 单向耦合（DEM→FEM）**。`core/couplers.py` 加 `FemCoupler`（继承 Coupler，register+update）；`coupling/particle_fem.py`：颗粒-三角面接触力 → FEM 表面节点力（重心/面积坐标分到 3 节点），**atomic-free**（镜像 MBD wrench 的槽位 staging + 定序 gather）。**单向**：FEM 受力变形，但**变形不反馈给 DEM 接触**（DEM 仍看原 mesh）→ **避开 sim.py mesh 核心**。
  **验收（双盲）**：DEM 颗粒压在 FEM 弹性板/梁上，**准静态**挠度 vs 解析；+ 力传递守恒（Σ节点力 = Σ颗粒接触力）。
- **F2 — 双向（留后，碰核心）**：FEM 变形 mesh 驱动 DEM 接触（改 sim.py `advance_mesh_points` 加逐顶点变形 + BVH 重建）。需 sim.py 写窗口（主线 adjoint 不碰 mesh，错峰易）。**主线收口后 + Rui 拍板再启。**

## 5. 红线（强制）
- **域边界**：FEM 只在 `simtalks/solid/`（新建）+ `simtalks/coupling/particle_fem.py` + `simtalks/core/couplers.py`（FemCoupler）。F0/F1 **不碰 sim.py 核心**（单向避开）；F2 才碰，须经主线 A 协调 sim.py 写窗口。
- **G 守则**：central diff 是线性（v+=dt·a；x+=dt·v）天然可微友好——保持 G-1（零 host readback）/ G-3（读旧写新，x/v 双缓冲）/ G-4（线弹性 σ=C:ε 连续；弹塑性屈服面不连续须标注）/ G-6（无除法重构）。新 kernel FEM-S 自审 + Codex 对抗审。
- **验证基准**：弹性动力学 / 准静态解析锚（patch test / 波速 / Euler-Bernoulli）。**禁** Timoshenko 静态对动态冲击。
- **clean-room provenance**：Tet4 / 线弹性 / central difference / lumped mass 是公开教科书，登记 docs/provenance_register.md（编号经主线 A 协调，避免与主线撞号）。
- **git**：在 feat/solid 分支 commit（独立 worktree，与 main 隔离，不打架）；**不直接 merge main**——gate 绿报主线 A 统一 merge。

## 6. Codex 调用语法（FEM-S 用，Bash；--cd 指 fem worktree）
```bash
codex exec --cd C:/_Projects/SimTalks/fem --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" \
  "阅读并严格执行 loop_fem/tasks/<brief>.md 中的任务简报。验收命令自己跑，迭代到绿。" < /dev/null
```
（`< /dev/null` 关 stdin 必须；brief 自包含放 loop_fem/tasks/，编号带 F 前缀：codex_F0_xxx.md。后台跑用 run_in_background。双盲 brief 须含禁用 token 清单。）

## 7. 总线文件（fem worktree 的 loop_fem/）
- `CHARTER.md` 本文件 · `STATE.md` 当前阶段+worker 状态+下一步（FEM-S 维护）
- `spec/F*.md` 子阶梯规格 · `tasks/codex_F*.md` Codex 简报
- `work/` 实现产出+双向 review · `gate/` gate 脚本+结果 · `LEDGER.md` 里程碑+验收+升级

## 8. Rui 介入点（全程仅这些）
启动一次 · F0/F1 各验收一次 · 是否 merge / 是否启 F2 · 卡死升级。其余 loop 内自转。

## 9. 与主线协调
- 主线 A 在 main worktree 跑 adjoint（fluid/two_phase + loop/）；FEM 在 fem worktree（feat/solid）的 solid/+coupling/particle_fem+core/couplers+loop_fem/。**独立 worktree + 独立分支 → git 完全隔离、代码冲突面 ≈ 0。**
- FEM 里程碑 gate 绿 → FEM-S commit feat/solid + 报 Rui 验收 + 报主线 A 准备 merge feat/solid→main。
- provenance 编号、FemCoupler 接口契约、F2 的 sim.py 写窗口 —— 经主线 A 协调（A 是全仓 gatekeeper）。
