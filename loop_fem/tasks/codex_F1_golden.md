# Codex Brief — F1 双盲金标准（DEM→FEM 单向耦合：重心分配 + 压缩沉降参考 + V&V）

> 你是 FEM 线 Implementer / 双盲金标准 worker（gpt-5.5 @ xhigh）。
> worktree `C:\_Projects\SimTalks\fem`，分支 `feat/solid`。严格执行本简报，验收命令自己跑迭代到绿。

## 任务目标
为 F1（FemCoupler 单向 DEM→FEM）提供**独立 fp64 金标准** + V&V：颗粒接触力经重心坐标
分配到 FEM 表面节点、FEM 准静态压缩沉降。你的参考与 FEM-S 的 FemCoupler/particle_fem
Warp 实现**互不相看**（双盲），最后 gate 三角对账。

## 先读（仅这些 + 教科书）
- `loop_fem/spec/F1.md` —— F1 完整契约（数据路径、FemCoupler API §3、验收判据、容差）。**以它为准。**
- `scripts/fem_ref.py` —— 你 F0 写的 numpy fp64 Tet4 求解器（**复用 NumpyTet4Solver / slender_bar**）。
- `tests/test_couplers.py` —— 仓库现有「球停在 mesh 板上」场景范例（MeshReactionProbe，
  DemSim + meshes + global_damping 松弛到静止接触）—— F1 的 DEM-on-FEM 场景照此搭。
- 公开教科书：consistent nodal load / 面载荷形函数加权分配（Hughes）；轴向压缩静力 δ=FL/(EA)。

## 🚫 双盲禁用 token 清单（铁律）
- ❌ **不得读** `simtalks/core/couplers.py` 的 **FemCoupler** 部分、`simtalks/coupling/particle_fem.py`
  （FEM-S 的 Warp 耦合实现）。可读 couplers.py 的 Coupler base / MeshReactionProbe（已有公共接口）。
- ❌ numpy 参考**禁 warp**：重心分配 + 压缩静力从理论独立推导，纯 numpy fp64。
- ❌ 不照搬 FEM-S 变量名/结构。
- ✅ 可读：F1.md、fem_ref.py（你自己的）、test_couplers.py、公开文献。

## 交付物

### A. `scripts/fem_coupling_ref.py` —— fp64 numpy 金标准
1. **重心分配参考**：给定三角网格（verts, faces）+ 一组接触 (point_on_face, force)，独立计算
   每点的重心坐标 (w0,w1,w2) → 分配 w_j·force 到该面 3 顶点 → 组装全顶点节点力。
   自检：Σ节点力==Σforce（机器精度）、合力矩关于任意点 == Σ(point×force)（重心插值保力矩）。
2. **压缩沉降参考**：FEM 弹性柱（[A_x, A_y, H] 块，Tet4 网格；复用 fem_ref 的网格生成思路或
   新写 `column_mesh()`），底面固定，顶面施加总轴向力 F（向下）。
   - 闭式锚：δ = F·H/(E·A)（A=横截面积，单轴压缩，ν 任意但用 ν=0 避免侧向耦合最干净）。
   - 数值参考：用 `NumpyTet4Solver`（fem_ref）加全局阻尼松弛到静止，测顶面平均沉降 vs 闭式。
3. **DEM-on-FEM 场景 builder**：`column_with_particles()` —— 一根 FEM 柱（顶面 = DEM 接触 mesh）
   + 若干颗粒压在顶面。给 V&V 用。

### B. 自验金标准（先自洽到绿，不依赖 FemCoupler）
`scripts/fem_coupling_ref.py` 跑 `__main__` 自检：重心分配守恒/保矩机器精度（fp64 <1e-12）；
压缩沉降 numpy 松弛 vs 闭式 δ=FH/(EA) <2%。绿了才有资格当对账基准。

### C. `tests/test_coupling_particle_fem.py` —— pytest V&V（对 FemCoupler API）
按 F1.md §3 的 `FemCoupler` API（`__init__(fem)`、`bind(sim, mesh_index, vertex_to_node=None)`、
`register`、`update`；sim.register_coupler 驱动）写测试，覆盖 §5.1–5.5：
- **5.1 力守恒**：DEM 颗粒压 FEM 柱顶 → Σ(FEM f_ext) == Σ(mw 接触反作用) <1e-5。
- **5.2 重心分配**：已知单点力在三角内 → 3 节点分得正确（合力+合力矩机器精度）。
- **5.3 压缩沉降**：颗粒压 FEM 柱准静态 → 顶面沉降 vs δ=FH/(EA) <5%（locking-free）。
- **5.4 单向 sanity**：跑后 `sim.meshes[mi].points.numpy()` 与初始**逐字节不变**；FEM 位移非零。
- **5.5 numpy 交叉**：同一接触集，FemCoupler 分配的 f_ext vs `fem_coupling_ref` numpy 分配 <1e-3。
- 本机 `device='cpu'`，受限环境 pytest 加 `--basetemp`。FemCoupler 由 FEM-S 实现，可能尚未存在
  → 用 `pytest.importorskip`/容错；A/B（金标准本身）先做到绿。
- DEM-on-FEM 场景参考 test_couplers.py：DemSim(meshes=[FEM 柱顶面三角], global_damping, beta) +
  颗粒初始压入微量过盈 → 松弛到稳定接触；FemSolid 用同一套表面节点。

### D. `loop_fem/gate/F1_gate.py` —— 聚合 gate
跑全部锚打印「锚|实测|金标准|误差|PASS/FAIL」对账表 → `loop_fem/gate/F1_result.md`，红则 sys.exit(1)。

## 验收命令（自己跑迭代到绿；本机用系统 python，.venv 不存在）
```
python scripts/fem_coupling_ref.py                                  # B 自检绿
python -m pytest -q tests/test_coupling_particle_fem.py --basetemp=.pytest_tmp   # C（FemCoupler 落地后）
python loop_fem/gate/F1_gate.py                                     # D 对账
```
> A/B 现在就能独立迭代到绿（不依赖 FemCoupler）。C/D 涉及 FemCoupler 的断言在 FEM-S 实现
> 落地前会 skip/importorskip —— 先把 A/B 做到绿，C/D 脚手架与对账逻辑写好。

## 边界（红线）
- 只动 `scripts/fem_coupling_ref.py`、`tests/test_coupling_particle_fem.py`、`loop_fem/gate/F1_gate.py`、
  `loop_fem/gate/F1_result.md`。可写最小复现到 `loop_fem/work/`。
- **不碰** `core/couplers.py` 的 FemCoupler、`coupling/particle_fem.py`、`simtalks/solid/`、sim.py、其它模块。
- 完成把要点写 `loop_fem/work/codex_F1_report.md`（做了什么、自检数字、对 spec 的疑点）。
