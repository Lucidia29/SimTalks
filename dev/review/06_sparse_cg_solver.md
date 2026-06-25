# Review Packet ⑥ — matrix-free CG 解 for FEM/topopt

> 自主 loop 产出（numerical 双盲），待 Rui 工程校验。**结论：GATE GREEN。** 分支 `auto/06-sparse-solver`（基于 main）。

## 做了什么

解除 ② 拓扑优化的 **dense-only 规模限制**。`direct_static_solve`（dense K + `np.linalg.solve`，O(n²) 内存）只能跑小网格。新增 **matrix-free CG**：

- `simtalks/solid/topopt.py`：`cg_static_solve(...)`（签名/返回镜像 dense，drop-in）——matvec `K·x = Σ_e E_e·(k0_e·x_e)`（不组装全局 K）+ Jacobi 对角预条件 + warm-start + 固定 DOF 清零（自由-DOF 子空间）。**纯 numpy，无新依赖**（scipy 未装、装依赖不在授权内）。`SimpTopOpt` 加 `solver="cg"` 选项（`direct` 仍默认/小网格交叉验证）。
- `tests/test_topopt.py`：+6 个 cg 回归测试（match-dense / 高对比度 / cg 灵敏度 FD / warm-start / cg-loop 收敛）。

## Gate 证据（三重独立）

| gate | 结果 |
|---|---|
| **Codex 跨模型盲验**（`</dev/null` 修复后）| cg vs dense：位移 rel **1.356e-14**、柔度 rel **7.31e-15**（CG 155 iter 收敛 res 9.2e-13）；cg 灵敏度 FD worst rel **2.15e-8**；实现审 PASS（matrix-free、scatter/BC 正确、独立确认 Kff 对称 + min eig 1.24e-5>0 **SPD**、cond 1.5e4）。Codex 自写对比，未用作者 helper。|
| **全量 pytest**（我）| **439 passed, 2 skipped**（441 collected = 基线 433 + 8 新 cg 测试；零回归）。|
| **scale 演示**（worker）| **10800 单元**悬臂 cg 跑 20 OC：柔度 6.9×↓、0/19 非单调、体积锁 0.4；**cg vs dense @2304 单元：快 3.6× / 峰值内存少 14.6×**（dense 51MB→cg 3.5MB）。|
| 三方交叉 | worker/我/Codex 的 match-dense rel 与 dense 柔度 1057.7384106262543 逐位一致。|

## 人工工程校验清单（给 Rui）

- [ ] `solver="cg"` 目前 opt-in、`direct` 仍默认——是否把大网格默认切 cg（或按规模自动选）。
- [ ] 高对比度行为（worker 实测，与预期相反的好消息）：`E_min=1e-9` 下 **Jacobi 预条件够用**、CG 迭代数几乎不随对比度涨（1e2→1e9 仅 +12%），因为模量是逐单元乘性、正好被 diag(K) 捕获。真正驱动迭代数的是**网格尺寸**（~1/h²）。**更大网格（≫12k）或更极端载荷下 Jacobi 是否仍够，未测到那么远**——若 ⑦ 上更大 benchmark 需留意，可能要更强预条件。
- [ ] warm-start：机制正确（同系统回灌=0 iter 已测），但点载荷悬臂上跨设计**实测省不了几个迭代**（worker 诚实，未在测试断言它快，保留无害）。要真省需 Krylov subspace recycling/deflation。
- [ ] CG tol：match/FD 测试用 1e-12，loop/scale 用 1e-8。tol vs FD-gate：worker 实测即便 cg_tol=1e-4 灵敏度 FD 仍过（两个收敛到同 tol 的解残差相关、抵消）。

## 注

- 这条**解除了 ② 的规模瓶颈**，是 ⑦（拓扑 benchmark 套件，需更大网格对标文献）的前置。
- `np.add.at` scatter 正确但非最快（纯性能项，非正确性）；要更快可换 bincount-based。
