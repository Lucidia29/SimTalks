# FEM 线 STATE（Rui 远程盯这个）

> worktree `C:\_Projects\SimTalks\fem` · 分支 `feat/solid` · FEM-S = Claude Opus 4.8

## 当前阶段
**F0 — 纯显式动力学 FEM 求解器**（Tet4 + 线弹性 + lumped mass + central diff）

## 状态：🟢 Rui 放行 → F0 实现中
- ✅ 已读宪章 / 架构 / Coupler 接口 / provenance 分级
- ✅ 已核对仓库现状（`simtalks/solid/` 待建；测试在 `./tests/`；本机 cpu）
- ✅ 已写 `loop_fem/spec/F0.md`（Rui 过目放行，§9 四判断确认）
- ✅ 已写 `loop_fem/tasks/codex_F0_golden.md`（双盲 brief + 禁用 token 清单）
- 🔨 Codex 后台跑金标准 ∥ FEM-S 攻 Warp kernel

## Worker 状态
- FEM-S：✅ `simtalks/solid/fem_explicit.py` 实现完 + **自审全绿**（见下）
- Codex：后台跑 `scripts/fem_ref.py`（numpy fp64 金标准）+ harness + 网格 + gate

## FEM-S 自审（`loop_fem/work/fems_selfcheck.py`，独立于 Codex）✅ ALL GREEN
- patch P1 = 2.35e-6 / P2 = 2.96e-6（fp32 机器精度）
- rigid：f_int=0、能量漂移 5.7e-7、速度精确保持
- energy（同步速度）= 6.92e-4
- wave c=97.93 vs 100（2.07%，偏低=lumped mass 特征，方向正确）

## 状态：🟢 F0 已 commit feat/solid（`103cd79`），**待 Rui 验收 + 主线 A merge**

## 进度（全部 ✅）
1. FEM-S 核心 kernel + 自审 ALL GREEN
2. Codex 金标准（`scripts/fem_ref.py`）自检绿 + 双盲完整（未读我的实现）
3. 联合 gate 全绿：FemSolid(fp32) vs numpy(fp64) 瞬态 **3.29e-4** < 1e-3；闭式锚全过
4. pytest **17 passed**（4 V&V + 13 回归）；全仓 339 tests 收齐无回归
5. 双向对抗审：FEM-S 审 Codex 参考 clean；Codex 敌意审 FEM-S kernel → **5 findings 全修**
   - blocker：stable_dt 改元素特征值真界（原 h/c_d 启发式 safety=0.9 会炸）
   - major×3：BC 状态机分离 fixed/driven、大刚体平移 fp32 伪应变（u0 扣除）、材料 fail-fast
   - minor：退化单元统一 ValueError
   - 全部回归固化进 `tests/test_fem_review_fixes.py`
6. fp32 两道防护：重心化（远原点）+ u0 扣除（大刚体平移，纯平移现精确 0 应力）
7. 文档：LEDGER 里程碑、F0 spec §11 增补、provenance #33-#36（编号待主线 A）

---

## F1 — FemCoupler 单向耦合（DEM→FEM）：⏸ spec 写好，待 Rui/A 过目
- ✅ F0 Rui 验收通过、commit 103cd79、报 A（progress/SESSION_S_status.md）
- ✅ 读透接口：sim.mw_force/mw_point（A 55d3a79 staging）、ParticleMbdCoupling 范式、
  wp.mesh_query_point_no_sign（复用 DEM 最近点+重心查询）
- ✅ 写 `loop_fem/spec/F1.md`：FemCoupler 单向，读接触反作用→mesh_query→重心坐标分 3 节点
  →FEM f_ext→fem.step，atomic-free 镜像 MBD wrench，**owned_meshes=() 不写 sim.py mesh**
- ⏸ **STOP — 待 Rui 过目 F1 范围 + A 过目 FemCoupler 接口契约（§3/§9）**，再启 Codex + 实现

## F1 进度
1. ✅ 写 `loop_fem/tasks/codex_F1_golden.md` 双盲 brief
2. ✅ FEM-S 攻核心：`simtalks/coupling/particle_fem.py`（FemCoupler + 2 kernel，
   镜像 ParticleMbdCoupling，atomic-free stage/reduce）—— **不改 core/couplers.py**
   （只 import Coupler base；放 coupling/ 与 D 流 particle_mbd 一致，已报 A 此偏离）
3. ✅ FEM-S 自审 ALL GREEN（`loop_fem/work/fem_coupler_selfcheck.py`）：
   - 力守恒 **0 误差**（Σ节点力==Σ接触反作用，重心 Σw=1）
   - 单向：DEM mesh points 逐字节不变
   - f_ext 正确靶向表面节点；隔离测 FEM 受载压缩 ratio 0.73（Tet4 比 1D 偏刚，合理）
4. ✅ 顺手修：`stable_dt` 加阻尼稳定限（dt<2·m_node/c），原只算无阻尼 CFL→高阻尼会炸
5. ✅ Codex F1 金标准（`scripts/fem_coupling_ref.py`）：numpy fp64 重心分配（守恒 1e-16）+
   压缩沉降参考（vs 解析 1.46e-6）+ DEM-on-FEM 场景，双盲完整
6. ✅ **双盲交叉腿抓到并修了一个真 bug**：FemCoupler 原误用 Warp mesh_query 的 (u,v) 当
   (1-u-v,u,v) 重心 —— Warp 约定不符。改为用 cp+三角顶点**显式算重心**（与 numpy 同源）。
   matches_numpy 从 rel 0.63 → **3.6e-8**。
7. ✅ 顺手加：FemCoupler 子循环 FEM（FEM/DEM 时标错位，按 FEM 稳定步长 subcycle，
   docs/ARCHITECTURE scheduler 范式）；FemSolid 暴露 f_ext/displacement 诊断属性
8. ✅ Codex 收敛 V&V（`bz1ecdzj2`）→ `pytest test_coupling_particle_fem.py` **6 passed**：
   force_conservation(精确) + matches_numpy(3.6e-8) + one_way(mesh字节不变+f_ext生效) +
   2 numpy 锚 + **compression 改 FEM-only 快锚**（1m 柱 ν=0 均布 10N，δ vs FH/EA <5%，locking-free）。
   F1 gate 全 PASS。收敛合理（非改空断言）。
9. ✅ provenance #37 登记（FemCoupler 一致节点载荷），代码加注释
10. ✅ 全仓回归 **345 passed, 1 skipped**（F0/F1 基线，零回归）
11. ✅ Codex 对抗审 FemCoupler `bcfiblu9m`：7 findings（5 major+2 minor，均 gate 外边界）
    **全修 + 回归固化**（`tests/test_coupling_fem_review_fixes.py` 6 项）：变步长 n_sub 重算、
    单 owner guard、退化面拒绝、clamp 重心、surface-compact staging、late-motion 校验、单射 v2n
12. ✅ 全 FEM+coupling **29 passed**；全仓收齐 351
13. ✅ **F1 已 commit feat/solid（`41fd9e3`），待 Rui 验收 + 主线 A merge**

## feat/solid 现状
- F0 `103cd79`（验收过）+ F1 `41fd9e3`（验收过）；全仓回归 345 passed,1 skipped

---

## F2 — 双向耦合（DEM⇄FEM）：🔨 实现中（Rui 已启动）
- ✅ **关键发现**：F2 **零 sim.py 改动** —— `_advance_meshes` 跳过 driven mesh，coupler
  用 owned-mesh 机制（A 为 MBD 建的）自己写 `msh.points`+`refit()`。**不需 sim.py 写窗口、
  不需与 B 错峰**。改变 charter 假设，已报 A。
- ✅ 写 `loop_fem/spec/F2.md`
- ✅ FemCoupler 加 `bidirectional=True` 模式：owned_meshes=(bound,) + `_fem_to_skin` kernel
  （msh.points[j]=fem.x[v2n[j]]+origin，device-only G-1）+ refit
- ✅ **spike 验证机制**（`loop_fem/work/fem_f2_spike.py`）：writeback 2.3e-9、mesh 每步追踪
  FEM 4.5e-10、力守恒 0、owned-mesh 跑通、零 sim.py
- ✅ Codex F2 金标准（`b8q0aowig`）+ V&V：双向准静态平衡参考；F2 gate 全 PASS
- ✅ F2 V&V：F2−F1 颗粒沉降=表面挠度 δ（rel 0）、力=mg、mesh 回写<1e-5、F1/F2 差异、
  力守恒、单向回退、**sim.py 零 diff**。pytest 10 passed（5 双向 + 5 回归）
- ✅ Codex 对抗审 F2 delta（`bjrqrq8dq`）：2 fixes（大坐标 fp64 writeback、模式切换 owned_meshes
  重置）+ 1 known-limit（表面速度=0）全修+固化
- ✅ 全仓回归 **356 passed, 1 skipped**；收齐 361
- ✅ **F2 已 commit feat/solid（`daf0a3c`），待 Rui 验收**
- v1 限制：表面变形速度反馈近似 0（仅准静态/低速，不承诺动态）；大坐标 fp32 mesh 精度

---

## 🎉 FEM 线 F0→F1→F2 全线收口 + 全部 Rui 验收通过（feat/solid）
- F0 `103cd79`（验收过）· F1 `41fd9e3`（验收过）· F2 `daf0a3c`（**验收过 06-13**）
- 全仓回归 356 passed,1 skipped；FEM+coupling 44 测试；provenance #33-#38
- **全程零 sim.py 核心改动**（F0/F1 单向避开；F2 用 owned-mesh 机制）
- 已报主线 A：feat/solid 就绪 merge（无 sim.py 写窗口，provenance 编号协调）

## F3 — 双向动态耦合（per-vertex 表面速度反馈）：✅ coupler 收尾完，待 commit + A merge
- 分工：**A 写 sim.py 消费侧（hook 6eecdc1，已验 43 passed）；FEM-S 写 coupler 侧速度写回**。
- ✅ sync 到 main HEAD（拿 F3 hook + loop_dfem/）。
- ✅ FemCoupler 加 `dynamic=True`：`_fem_vel_to_skin` 写 `vv[off+j]=fem_v[v2n[j]]`（无 origin）；
  register 时 mark_mesh_deformable + 缓存 offset；每步 re-fetch vv 写回。F1/F2（dynamic=False）字节不变。
- ✅ V&V（`tests/test_coupling_fem_dynamic.py` 4 项 + spike）：弹性 ~2v；运动墙 F3 命中 (1+e)v
  （e≈0.539→0.7697，实测 0.7698 rel 0.000）；F3≠F2；dynamic 需 bidirectional。23 passed（含 A hook 回归）。
- ⏳ commit feat/solid → 报 A merge → 转 D1。

## backlog（SolidWorks 跌落分析级，FEM-solver 大建设，待 Rui 拍方向）
FEM-rigid-floor 接触 · J2 塑性 · 大变形/corotational · Tet10/locking-fix · mass scaling ·
加速度/时程输出 · fp64 路径。详见给 Rui 的 gap 分析。

## 待 Rui 拍板（见 spec §9）
- primary 动力学锚选「弹性杆纵波速 ν=0」而非悬臂梁（Tet4 locking 理由）
- patch test 用「常应力自平衡」代数恒等式形态
