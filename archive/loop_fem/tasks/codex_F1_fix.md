# Codex Brief — F1 V&V 收敛（coupler 已就位，迭代测试到绿）

> 继续 F1。FEM-S 的 `FemCoupler`（`simtalks/coupling/particle_fem.py`）已实现且核心正确。
> 现在迭代你的 `tests/test_coupling_particle_fem.py` 到全绿（不再 skip）。
> worktree `C:\_Projects\SimTalks\fem`，分支 feat/solid。

## 现状（FEM-S 已验证）
当前 `python -m pytest -q tests/test_coupling_particle_fem.py`：**4 passed, 2 failed**。
- ✅ PASS：reference_barycentric、reference_compression、**force_conservation**（精确）、
  **matches_numpy_distribution（rel 3.6e-8）** —— 你的 numpy 分配与 FemCoupler 逐节点一致。
  （双盲交叉腿抓到并已修一个真 bug：FemCoupler 原先误用 Warp mesh_query 的 (u,v) 当
  (1-u-v,u,v) 重心，实际约定不符；已改为用 cp+三角顶点显式算重心，与你的 numpy 公式同源。）
- ❌ FAIL：`test_fem_coupler_one_way_mesh_is_bitwise_unchanged`、
  `test_fem_coupler_dem_static_compression_anchor`。

## 失败根因（FEM-S 已诊断，精确）
两个失败都因 **FEM 在耦合场景里没弛豫到可表示/可对齐的位移**：
1. **过阻尼**：`_make_fem_solid` 用 `global_damping=1000`，对该软轻柱（E=1e5、ρ=1000、
   m_node~1.6e-3）是 ~1600× 过阻尼（临界 ~0.6）→ 弛豫时间 ~16s。
2. **实时太短**：`_run_coupled_scene(steps=800, dt=2e-6)` = 1.6ms 实时 ≈ FEM 基频周期
   （~32ms）的 1/20 → 几乎不动。
3. **fp32 尺度**：4 颗粒微载荷 ~4e-4 N → δ=F·H/(E·A)~2e-7 m，在坐标 ~0.04 的 fp32
   分辨率 ~5e-9 附近（~40 ulp，弛豫到位才表示得出）。
   （注：FemCoupler 会按 FEM 稳定步长子循环 FEM，但子循环不增加实时，弛豫仍需足够 DEM 实时。）

## 要做（收敛到绿，二选一或都做）
**(A) one_way 测试**：mesh 逐字节不变这一半已正确通过；失败的是 `assert ‖disp‖>0`。
   改判据为「耦合确实生效」更稳：断言 `‖fem.f_ext‖>0`（载荷已分配到 FEM），或在重新调好
   工况后断言弛豫位移 >0。**别把 disp>0 建立在不可靠的微弛豫上。**

**(B) compression 锚**：让定量沉降 vs δ=F·H/(E·A) 可达 <5%。fp32 下要兼顾「可表示 δ」
   与「可弛豫」需**更大载荷 + 更硬柱 + 近临界阻尼 + 足够步数**。两条路任选：
   - **B1（推荐，快）**：把定量沉降做成 **FemSolid-only 快测**（直接对 FemSolid 顶面施加
     consistent 载荷 `consistent_surface_load`，近临界阻尼弛豫到静止，δ vs 闭式 <5%；
     locking-free，ν=0 干净）。DEM-coupled 测试只留**耦合正确性**（force_conservation +
     matches_numpy + one-way bytes + FEM 在较重载荷下确有可表示形变）。
   - **B2**：调 DEM-coupled 场景到可定量：更重载荷（F~1–10N，加大/加密颗粒或加密度）+
     更硬柱（E~1e8，周期短弛豫快）+ 近临界 FEM 阻尼 + 足够 steps，使 δ 既可表示又能弛豫到位。
     注意 DEM dt 与 FEM 稳定性（FemCoupler 已子循环，但 DEM 实时要够）。
   - 控制测试耗时：单测尽量 < 30s（避免 5万+步的慢测）。B1 通常更省。

## 边界
- 只动 `tests/test_coupling_particle_fem.py`、`loop_fem/gate/F1_gate.py`、`F1_result.md`、
  `scripts/fem_coupling_ref.py`（如需 FEM-only 锚的 numpy 侧）。
- **不碰** `simtalks/coupling/particle_fem.py`、`simtalks/solid/`、`core/couplers.py`、sim.py。
- 验收：`python -m pytest -q tests/test_coupling_particle_fem.py --basetemp=.pytest_tmp` 全绿（0 skip 理想，
  FEM-only 锚不需 skip）；`python loop_fem/gate/F1_gate.py` exit 0。更新 `loop_fem/work/codex_F1_report.md`。
