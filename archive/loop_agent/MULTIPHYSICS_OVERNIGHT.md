# 多物理可微标定 — 过夜 S1-prep 计划（B/C/D 三流，loop 形式）

> A 立，2026-06-13 夜。目标：把 agent-native 可微标定（[[loop_agent]] G-line）从 2 域（case4b CFD-DEM、
> D-line DEM-FEM）扩到 B/C/D 的物理域。**约束**：可微伴随瓶颈是 E（在 D-line）→ 过夜各流做**自主 S1-prep**
> （前向可微就绪 + 参数叶子 + 观测量 + Codex FD 金标准，**不需 E**），伴随排队给 E 后续接。

## 共享 S1-prep 契约（三流统一，A 后续接 G-line family）
每流交付一个 G-line 兼容的 S1 包（镜像 D-line 的 `simtalks/solid/fem_diff.py`）：
1. **参数叶子**：待标定物理参数做成可标定 `wp.array`（`requires_grad` 可置），**别硬编码进 kernel**（否则 θ 进不了未来伴随）。
2. **前向 observable**：`forward(scene, θ) -> 标量观测量`，确定、G 守则、暴露收敛态/step 供未来伴随。
3. **Codex 双盲 FD 金标准**：中心 FD of observable w.r.t. 每个 θ，多步长 consistent，落 golden JSON。Codex 不读流的前向内部。
4. **gate**：前向确定（双跑一致）+ FD golden 落地 + 参数敏感性符号物理合理。
- **不碰** `simtalks/calibration.py`（A 的 G-line）、`simtalks/sim.py` 核心（A）。E 后续接伴随，A 接 G-line family（新 observable type + 参数 target + Scene 块）。

## 流 B（DEM）— DEM 接触标定 S1-prep
- **目标 family**：颗粒尺度接触参数（滑动摩擦 μ、滚动摩擦 μ_r、恢复系数 e）从宏观体观测反求——**工业 DEM 第一痛点**。泛化 case4a（E 的休止角→μ_r PoC）。
- **本 rung（B + Codex）**：接触参数叶子 + 宏观观测前向（休止角 / 配位数 / packing fraction——选鲁棒的；休止角对观测量定义敏感，case4a 教训，note 之）+ Codex FD 金标准。
- **落位**：`simtalks/`（dem_diff 前向 + 参数叶子）。E 后续接伴随（穿接触不连续，dissipative-window/given-contact-set 套路）。
- **gate**：双跑前向 bitwise + FD golden + ∂(观测)/∂(μ_r)≈4×∂/∂μ_s 等符号合理（case4a 敏感性谱对照）。

## 流 C（CFD）— 纯 GPU 确定性流体（消 fp-atomic 漂移）
- **目标**：变系数 GMG 残差的 float-atomic 归约 → 确定性树形/定序归约（同 DEM atomic-free gather 风格），消除 n=16 GPU 实测末位漂移 → **GPU 端到端位级确定** + 为纯 GPU BiCGStab（case4b 伴随提速）铺路。**closes 报告 §7 诚实标注的 GPU 无速度优势 + 末位漂移 gap**。
- **本 rung（C + Codex，GPU）**：树形归约替 GMG 残差 atomic + Codex 双盲对照 + 对抗审归约。
- **落位**：`simtalks/fluid/poisson_gmg.py`（C）。不碰 case4b 伴随（A 后续接纯 GPU）。
- **gate**：GPU 双跑 bitwise 一致 + CPU/GPU parity rel<1e-12（当前 n=16 rel ~1e-6）+ MMS 二阶不退化。

## 流 D（MBD）— terramechanics 标定 S1-prep
- **目标 family**：从轮-地宏观观测（牵引-滑转率、沉陷-载荷）反求地面/接触参数——车辆-地面工业用例。泛化 case3（D 的单轮）。
- **本 rung（D + Codex）**：地面/接触参数叶子 + terramechanics 观测前向（case3 单轮：牵引力 vs 滑转率斜率 / 沉陷 vs 载荷）+ Codex FD 金标准。
- **落位**：`simtalks/`（mbd_diff 前向 + 参数叶子）。E 后续接耦合伴随——**穿 DEM-MBD 接触 = 同 D-line D2 的 given-contact-set 套路，复用 `loop_dfem/spec/D2_preresearch.md`**。
- **gate**：双跑前向 + FD golden + 敏感性符号对标 Bekker/Wong 趋势。

## 诚实约束（写死）
- 这是 **S1-prep（前向 + FD 金标准），非完整可微线**——伴随（B/D 穿接触不连续）是 E 的后续活，排在 D-line 之后。C 的是 solver 确定性（无伴随，自洽）。
- **Codex 配额**：三流 + D-line 同时打 Codex 过夜可能撞配额（今天撞过一次，~6:10 重置）→ 错峰或接受退避重派；不必同时全开。
- **merge 队列**：产出 A（我）守门合并；物理 disjoint → 低冲突，逐个落 main。
- **不过度建**：每流一个 bounded rung，别一夜铺整 family。
