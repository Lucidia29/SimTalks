# Loop Charter — 可微 DEM-FEM 线（D-line）

> 立宪 2026-06-13。沿用主线/G-line 双模型对抗环;本文件记 D-line 差异。**这是三流协同线**。

## 0. 目标
**#1 可微 DEM-FEM** —— 让梯度穿过 DEM 接触 → FEM 求解器 → 观测量,实现端到端可微的
颗粒-结构耦合反解。是 case4b（可微 × CFD-DEM）的 **FEM 版**,也是 G-line 的**第二个 observable
family**:把 agent-native 可微标定从单域（CFD-DEM）扩到双域（+DEM-FEM）。

**终点 demo**：声明式 SolidScene → `compute_gradient`/`run_calibration` 从目标 deflection
反求 FEM 杨氏模量（GN）。挂进 [[loop_agent]] 的 calibration MCP。

## 1. 诚实能力边界（写死）
- 梯度走 **given-contact-set**：在收敛态冻结活动接触集、对"给定接触下的力"求导;**不穿接触检测**
  （不连续点,E 流 E-14/diff_feasibility 已证套路）。任何"可微 DEM-FEM"措辞带此边界。
- 首发标定族：FEM 线弹性材料（杨氏模量 E、泊松比 ν）对静态 deflection。塑性/大变形/动态接触梯度 = 后续。
- Gate 是唯一真相。

## 2. 角色（三流 + Codex + Rui）
| 角色 | 谁 | 职责 / 落位 |
|---|---|---|
| Orchestrator/架构/adjoint 接口/G-line 接入/终审 | **A**=Claude Opus 4.8 | adjoint 接口设计、`simtalks/calibration.py` 第二 family、merge 守门、维护 D-line 治理 |
| FEM 侧 autodiff + 耦合 | **FEM-S**（feat/solid worktree） | autodiff-ready FEM forward + 收敛态/step 暴露;**不碰** calibration.py / sim.py 核心 |
| 可微 harness + 不连续套路 | **E**（feat/diff worktree） | 不动点伴随脚手架 + given-contact-set 冻结 + 线性化审;**不拥有**生产 calibration |
| 双盲金标准 + 对抗审 | **Codex** gpt-5.5 xhigh | 独立 FD 金标准、对抗审 adjoint |
| 验收/不可逆 | **Rui** | D1/D2/D3 各验收一次、merge to main、对外 |

## 3. 阶梯（各自独立验收 + Codex 双盲）
- **D1 可微 FEM-only**：deflection 对 E 的梯度 vs Codex FD（无 DEM）。机制 = 不动点伴随
  （run-to-rest → x* → (I−Jᵀ)λ=−∂L/∂x，**FEM K 对称→CG**；dL/dθ=−λᵀ∂step/∂θ）。复用 L2b 机器。
- **D2 梯度穿耦合**：DEM 接触力→一致节点载荷(F1)→FEM 解→deflection,given-contact-set 下穿过 vs FD 双盲。
- **D3 反解 demo + 挂 G-line**：GN 从目标 deflection 反求 E;`simtalks/calibration.py` 加
  `fem_deflection` observable + `youngs_modulus`/`poisson_ratio` 参数 + `SolidScene`。

## 4. 协调铁律（防三流撞车）
- **接口契约先行**：见 `CONTRACT.md`。三流各自只动自己 owns 的文件（§2 落位列）。
- A 是唯一 merge 到 main 的人。FEM-S 在 feat/solid、E 在 feat/diff,各自 commit 后报 A,A 守门合并。
- 跨流接缝（FEM forward 签名 / harness 签名 / 注册表项）改动须先过 A + 对方,不单方改。
- 物理 sanity 最终 Rui 点头。

## 5. Rui 介入点
启动一次（本次）· D1/D2/D3 各验收 · merge to main · 对外 · 卡死升级。其余 loop 内自转。

## 6. Codex 调用（同主线，Bash）
```bash
codex exec --cd <worktree> --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" "执行 <brief>。验收自己跑,迭代到绿。" < /dev/null
```
