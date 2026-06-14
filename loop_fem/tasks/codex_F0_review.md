# Codex Brief — F0 对抗审（敌意 review FEM-S 的核心 kernel）

> 双盲构建期已结束（你的 numpy 金标准 + gate + 测试已锁定并全绿）。
> 现在切换角色：**对抗审查者，默认敌意 —— 预设 FEM-S 的 Warp kernel 有 bug，主动找。**
> worktree `C:\_Projects\SimTalks\fem`，分支 `feat/solid`。

## 审查对象
`simtalks/solid/fem_explicit.py`（FEM-S 写的显式动力学 Tet4 求解器核心）。
现在**允许并要求你通读它**。对照 `loop_fem/spec/F0.md` 的契约与 G 守则。

## 已知现状（不要重复验证，聚焦找新问题）
- gate 全绿：patch P1/P2 fp32 机器精度、波速 2%、能量同步漂移、rigid、
  FemSolid-vs-numpy 瞬态对账 5.67e-4。所以"明显数值错"基本被排除。
- 你要找的是 gate **没覆盖到**的隐患。

## 敌意审查清单（逐条找反例 / 写最小复现）
1. **确定性 / atomic-free**：`_gather_node_force` 经 CSR（ne_ptr/ne_elem/ne_local）
   定序累加，声称位级确定、无 atomic。真的吗？CSR 构建顺序是否真的固定升序？
   多次运行 f_int 是否位级一致？有没有隐藏的非确定性？
2. **G-3 读旧写新 / 双缓冲**：`step()` 里 K1 读 `x`、K3 读 `x,v` 写 `x_new,v_new`
   后 swap。有没有 read-after-write 冒险？swap 后 `f_int`/`fe` 缓冲状态对吗？
   连续多步有没有缓冲串味（stale）？
3. **BC 逻辑**：`free_mask`（fixed/driven=0）。`set_velocity`（整场，零 fixed）、
   `set_displacement`、`set_driven_velocity`（mask 置 0）三者**交叉调用**顺序敏感性？
   driven 节点 x 是否真按 v0 平推、fixed 节点是否真不动？构造反例。
4. **fp32 隐患**：大坐标 / 远离原点的 mesh、刚度悬殊、薄长单元下，
   B/应力/内力的 fp32 抵消误差会不会爆？patch test 在偏移坐标系下还成立吗？
   （试 nodes += [1e3,1e3,1e3] 再跑 patch。）
5. **stable_dt / CFL**：`min 高/c_d` 估计在极扁单元、近退化单元下是否仍安全？
   有没有能让 0.9·dt_crit 仍失稳的网格？
6. **退化/边界输入**：孤儿节点、重复节点、零体积、单元索引越界、
   n_elem=1、负定向单元（abs 体积处理对吗？∇N 符号对吗？）。
7. **能量诊断**：`total_energy_sync` 的半步同步公式 v^n=v^{n+½}+½dt·a(x^n) 符号对吗？
   与你 numpy 参考的 `kinetic_energy_centered` 是否一致口径？

## 交付
- 发现的问题写进 `loop_fem/work/codex_F0_kernel_review.md`：每条 = 严重度（blocker/
  major/minor/nit）+ 最小复现/论证 + 建议修法。**找不到 blocker 也要明说"审了哪些、为何认为稳"。**
- ⚠️ **只读审查 + 写 review 文档**。**不要改** `simtalks/solid/fem_explicit.py`（核心归 FEM-S，
  修法由 FEM-S 定夺）。可写你自己的最小复现脚本到 `loop_fem/work/`。
