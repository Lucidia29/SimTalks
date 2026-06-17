# Codex Brief — F2 双盲金标准（双向 DEM⇄FEM：耦合平衡参考 + V&V）

> FEM 线 F2（双向耦合，终）。FEM-S 已实现 FemCoupler 双向模式（owned-mesh 写回 + refit，
> 零 sim.py 改动）并 spike 验证机制（writeback 2.3e-9、mesh 每步追踪 FEM、力守恒）。
> 你做独立 fp64 金标准 + V&V。worktree `C:\_Projects\SimTalks\fem`，分支 feat/solid。

## 先读
- `loop_fem/spec/F2.md` —— F2 契约（双向设计、验收判据、v1 限制）。**以它为准。**
- `scripts/fem_ref.py` + `scripts/fem_coupling_ref.py` —— 你 F0/F1 的 numpy fp64 参考，**复用**。
- `tests/test_coupling_particle_fem.py`、`test_couplers.py` —— 场景范例。
- 公开教科书：耦合准静态不动点、梁/柱接触刚度。

## 🚫 双盲禁用
- ❌ 不得读 `simtalks/coupling/particle_fem.py` 的**双向（bidirectional/_fem_to_skin）**部分。
- ❌ numpy 参考禁 warp；从理论独立推导耦合平衡。
- ✅ 可读：F2.md、你自己的 fem_ref/fem_coupling_ref、test_couplers.py、文献。

## F2 与 F1 的关键差异（验收要抓这个）
- F1 单向：mesh 不动，颗粒停在**原始**表面高度。
- F2 双向：mesh 随 FEM 下沉，**颗粒跟随变形面下沉**。准静态平衡不动点：接触力=mg，
  表面挠度 δ=mg/k_eff，颗粒沉降≈δ（骑着变形面下去），颗粒底贴合变形后 mesh（不穿透/不悬空）。

## 交付
### A. `scripts/fem_coupling_ref.py` 扩展（或新增函数）—— fp64 numpy 金标准
- **双向准静态平衡参考**：颗粒压 FEM 弹性柱/梁，求耦合不动点 —— 接触力 F、表面挠度 δ、
  颗粒沉降。可用「FEM 在 F 下静态挠度 δ(F) + Hertz 接触 F(overlap) + 颗粒位置 = 表面 + overlap」
  联立（numpy 迭代/二分到不动点）。复用 NumpyTet4Solver 求 δ(F)。
- **F1 vs F2 差异参考量**：F2 颗粒沉降 ≈ δ；F1 颗粒沉降 ≈ 0（mesh 不动）。

### B. 自验金标准（不依赖 FemCoupler，先绿）
不动点求解自洽、δ=mg/k_eff 与 NumpyTet4Solver 静态挠度一致 <2%。

### C. `tests/test_coupling_fem_bidirectional.py` —— pytest V&V（对 FemCoupler(bidirectional=True)）
- **双向几何一致性**（spec §3.1）：DEM 颗粒压 FEM 柱，F2 模式准静态 → 颗粒跟随变形面下沉，
  沉降 ≈ FEM 接触处挠度 δ（<10%，conditioning 允许放宽）；力平衡 F≈mg。
- **mesh 回写正确性**（§3.2）：`sim.meshes[mi].points` == FEM 节点绝对坐标 <1e-5。
- **F1 vs F2 差异**（§3.1）：同场景 bidirectional=False（mesh 字节不变）vs True（mesh 变形）。
- **力守恒**（§3.3 沿用）：Σ节点力=Σ接触反作用。
- **单向回退**（§3.4）：bidirectional=False 行为与 F1 一致。
- API：`FemCoupler(fem, bidirectional=True)`；`bind(sim, mesh_index, vertex_to_node=)`；
  `sim.register_coupler`；F2 下 `coupler.owned_meshes==(mesh_index,)`。
  **conditioning 提示**（fp32）：单颗粒微载荷 δ 难表示，用**较重颗粒（大 R/密度，F~0.1-10N）+
  较软柱（E）+ 近临界阻尼 + 足够步数**让 δ 远超 fp32 噪声且能弛豫到位（同 F1 经验）。
  device='cpu'，--basetemp。FemCoupler 双向已实现，应能跑（非 skip）。

### D. `loop_fem/gate/F2_gate.py` + `F2_result.md` —— 聚合 gate
打印锚对账表，红则 sys.exit(1)。

## 边界
- 只动 `scripts/fem_coupling_ref.py`、`tests/test_coupling_fem_bidirectional.py`、
  `loop_fem/gate/F2_gate.py`、`F2_result.md`、`loop_fem/work/`。
- **不碰** `simtalks/coupling/particle_fem.py`、`simtalks/solid/`、`core/couplers.py`、sim.py。
- 完成写 `loop_fem/work/codex_F2_report.md`（做了什么、自检数字、对 spec 疑点）。
- 验收：`python scripts/fem_coupling_ref.py`（含 F2 自检）、
  `python -m pytest -q tests/test_coupling_fem_bidirectional.py --basetemp=.pytest_tmp`、
  `python loop_fem/gate/F2_gate.py`。本机系统 python（无 .venv）。
