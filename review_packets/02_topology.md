# Review Packet ② — SIMP 拓扑优化 MVP

> 自主 loop 产出（numerical 双盲），待 Rui 工程校验 + setup 认可。**结论：GATE GREEN。** 分支 `auto/02-topology`（基于 auto/03，含 ①③⑤）。

## 做了什么（变现层 / 公众号素材）

可微 moat 的"变现层"首件：在现有 Tet4 FEM 上的 **SIMP 柔度最小化拓扑优化 MVP**。

- 新增 `simtalks/solid/topopt.py`：设计变量 per-element 密度；SIMP `E=E_min+ρ^p(E0−E_min)`；**闭式灵敏度** `dc/dρ=−p·ρ^(p−1)(E0−E_min)·uᵀk0u`（self-adjoint）；Sigmund 灵敏度滤波；OC + 体积二分；direct 静力求解 + 绘图。
- `simtalks/solid/fem_diff.py`：**最小扩展 per-element 模量**（新增 `_diff_internal_force_pe` kernel + `E_elem` 可选入参 + `update_E_elem`/`reset_state`）。**原单-(E,nu) 路径与 kernel 完全不动 → `adjoint_fem`（②线）不受影响**。
- `simtalks/solid/__init__.py`：导出 topopt API。
- `scripts/topopt_simp_gate.py`：自测脚本（5 项）。

## Gate 证据（三重独立）

| gate | 结果 |
|---|---|
| **Codex 跨模型盲写灵敏度 FD golden** | 8 个随机单元 闭式灵敏度 vs Codex **自写** 中心 FD，worst rel **1.57e-7 ≪ 1e-3**；Codex 独立跑优化：柔度单调降、终态体积 **0.400000005**。Codex 未用作者的 FD helper。|
| **视觉**（我）| `out/topopt_cantilever.png`：经典悬臂——上下弦受力带 + 中间挖空 + 根部固支端实心，3D 体素连通。形态正确。|
| **全量 pytest** | **431 passed, 2 skipped**，零回归（现有 `test_fem_diff`/`test_fem_explicit` 8 测试全过；legacy `fem_forward` 的 `L∝1/E` 仍精确）。|
| 收敛/体积（worker + Codex 双报）| 柔度 2329→387（39 iter，38/38 单调）；终态体积分数 0.4000。|

## 人工工程校验清单（给 Rui）

- [ ] **起步 setup（你要扫一眼）**：网格 24×12×3 hex×6 = 5184 Tet4，box 2.0×1.0×0.25；BC x=0 整面固支；载荷自由端中高 −y 总 F=1；vol_frac=0.4，p=3，r_min=1.5×elem。是否认可。
- [ ] **关键决策（worker 诚实标，需你认可）**：优化循环用 **direct dense 求解**（非 `run_to_rest`）——显式松弛解静态太慢（216 单元 ~15s/次）；两者柔度已验证一致到 **1.71e-10**。dense 仅适合小网格，更大网格需稀疏/迭代解。
- [ ] 灵敏度滤波（非密度滤波）是否认可：worker 选它因对单 ρ_e 严格可 FD（便于双盲）；标准做法但属启发式正则。
- [ ] **回归保护 gap（建议优先补）**：topopt 自测在 `scripts/`（非 `tests/`），**无 pytest 持续覆盖**。建议把 `scripts/topopt_simp_gate.py` 的灵敏度-FD + 收敛 sanity 收成 `tests/test_topopt.py`（快版小网格）作持续 gate——可作下一条 backlog。
- [ ] MVP 限制（worker 标）：Tet4 shear locking（形态对、绝对柔度偏刚）；无 Heaviside projection（末态有中间灰度，0/1 不锐）；dense 解不 scale。

## 注

- `out/topopt_*.png` + `out/topopt_summary.json` 是产物（`out/` gitignored，不入库）。
- 分支链：`auto/02`(②) ← `auto/03`(③) ← `auto/01`(①⑤) ← `feat/calib-lm-and-guide`。merge auto/02 即带全部 4 条。
