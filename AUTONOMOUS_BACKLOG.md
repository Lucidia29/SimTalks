# Autonomous Backlog — Claude + Codex 双盲 loop 任务队列

> Rui 离线（上班/睡觉）时，由 **Claude（worker）∥ Codex（independent verifier，codex-cli）** 按 loop 方法论
> （`~/.claude/skills/loop-plan` + `loop-execute`）自主推进。

## 铁律（不可破）

1. **gate 机器/双盲可判**：每条任务的"对不对"不依赖 Rui 的判断；否则不入队，改为"备决策包"。
2. **绝不自动并 main**：产出落分支 + review packet，Rui 严格把关 + 人工工程校验后才合并。
3. **IP 边界 clean-room**：Rui 守；对外内容保持 research/judgment register。
4. **verifier 默认真 Codex**（cross-model 双盲）；Codex 不可用才退化为独立 Claude 子代理（弱一档，需注明）。

**review packet** = ① diff/产出 ② gate 证据（双盲数值 rel / 测试全绿 / 红队 rubric）③ 给 Rui 的人工校验清单 ④ 实际 worker/verifier 配置。

依赖序：**① 先**（其余建立在重定位后的包结构上）→ **③、②** → **⑤ 独立，可并行**。

---

## ① adjoint 后端进包 — profile: software/numerical（先跑，验证流程本身）

- **目标**：4 个 adjoint 后端从 `loop*/work/` scratch 移入包内（建议 `simtalks/adjoint/`）；`calibration.py` 的 sys.path 注入改为干净包 import。
- **依据**：BACKLOG g；`calibration.py:334-342,394-400,463-466,531-534`。
- **gate（双盲）**：移动前后 **4 family 梯度 bitwise 不变**（Codex 盲跑前后对比代表点）；`pytest tests/` 全绿（含 test_calibration_tools 4/4 + fem_diff/dem_diff/mbd_diff 切片）；`grep` 无 sys.path 注入残留；`pip install -e .` 后从干净 import 能跑标定。
- **人工校验**：import 图无环、包结构合理、无 scratch 残留引用。

## ③ 几何泛化 fluidbed adjoint — profile: numerical

- **目标**：解除 `_require_validated_geometry` 硬锁，fluidbed steady adjoint 对任意 bed 几何成立（对标 fem adjoint 已泛化）。
- **依据**：BACKLOG f；`calibration.py:316-331`。
- **gate（双盲）**：≥3 个新几何（不同 n_cells/rows/layers）上 Codex 盲写中心 FD 金标准，adjoint dL/dθ 对得上 `rel<1e-3`；原验证床仍 bitwise 不变（回归）。
- **人工校验**：抽一新几何手验梯度量级合理、FD 步长收敛。
- **起点/难点（今夜分析）**：`simtalks/adjoint/adjoint_steady.py` 与 `adjoint_step.py` 把 bed 几何常数（`N`、`L`、`H`、`EPS_BED`、`ROW/LAYERS`…）硬编码为**模块级常量**（从验证床烘焙）。几何泛化 = 把这些参数化为按 scene 计算 + 保证验证床 `bitwise` 不变（回归锚）。这是实质数值重构（非改 import），建议留给有充足时间的窗口或 Rui 在场时跑。

## ② 拓扑优化 MVP — profile: numerical（起步 setup Rui 扫一眼再放手）

- **目标**：SIMP 柔度最小化，复用 `fem_deflection` 对称-K adjoint（~90%）。变现层 + 公众号素材。
- **gate（双盲）**：MBB beam / 悬臂梁 benchmark 柔度收敛到文献值（容差待定）；体积约束满足；density filter 后无棋盘格（Codex 盲写 benchmark 金标准 + 棋盘格检测）。
- **人工校验**：拓扑形态物理合理；灵敏度滤波/连续性方案 Rui 认可。
- **注**：problem setup（边界/载荷/滤波半径）Rui 起步扫一眼。

## ⑤ 公众号"可微边界地图"草稿 — profile: document（独立可并行）

- **目标**：把"可微标定在哪能用/不能用"的 4 域边界地图写成公众号/知乎初稿。
- **gate（独立红队 rubric）**：4 域结论与 `docs/PLATFORM_STATE_2026-06-14.md` §3/§4 一致（数据事实核对）；受众=AI+CAE 同行；IP 合规（clean-room、无中望机密、research register）；结构完整。
- **人工校验**：Rui 定稿语气、取舍、对外尺度。

---

## 进度

| 任务 | 状态 | 分支 | review packet |
|---|---|---|---|
| ① adjoint 进包 | **GATE GREEN** | `auto/01-adjoint-into-pkg` (442d7c5) | `review_packets/01_adjoint_into_pkg.md` |
| ⑤ 边界地图草稿 | **GATE GREEN**（1 轮 repair）| `auto/01-adjoint-into-pkg` | `review_packets/05_boundary_map_article.md` |
| ③ 几何泛化 fluidbed | **GATE GREEN** | `auto/03-geo-fluidbed` | `review_packets/03_geo_fluidbed.md` |
| ② 拓扑优化 MVP | **GATE GREEN**（setup 待 Rui 认可）| `auto/02-topology` | `review_packets/02_topology.md` |
| ⑥ 稀疏/CG 解 | **GATE GREEN** | `auto/06-sparse-solver` | `review_packets/06_sparse_cg_solver.md` |
| ⑦ 拓扑 benchmark+Heaviside | **GATE GREEN** | `auto/07-topo-benchmarks` | `review_packets/07_topo_benchmarks_heaviside.md` |
