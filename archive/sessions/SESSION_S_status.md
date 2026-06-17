# Session S Status（FEM 线 / FEM-S，feat/solid）

updated: 2026-06-13

> 新增线：显式动力学 FEM（Tet4）+ DEM→FEM 耦合。独立 worktree `C:\_Projects\SimTalks\fem`
> 分支 `feat/solid`，治理全在 `loop_fem/`（CHARTER/STATE/LEDGER/spec/gate/work）。
> 双模型对抗 loop（FEM-S = Claude Opus 4.8 ∥ Codex gpt-5.5 xhigh 双盲金标准）。
> ⚠️ COORDINATION.md 流边界表暂无 feat/solid 行 —— 请 A 流补登（见下"给 A 流"）。

## 当前任务
feat/solid 已 sync 到 main HEAD（d0adbfc）。**F3 收尾 + D1 前向 已 commit，待 A merge**。
- F3 coupler 速度写回 `a1e370c`（接 A 的 hook 6eecdc1）。
- **D1 可微 FEM-only 前向 `ce86c63`**（接缝 S1）：`demcore/solid/fem_diff.py` —— 参数叶子 (E,ν)
  wp.array、run_to_rest→x*、暴露 x*/step()、fem_forward(scene,θ)、d1_scene() canonical 场景。
  自验梯度恒等式 dL/dE=−L/E rel 1e-6。**先落 main 供 E 的不动点伴随 import**（CONTRACT S2）。
- ✅ Codex D1 FD 金标准（`fd_reference_fem.py` + `golden_D1.json`，双盲黑盒）：交叉对账绿——
  L 与前向一致、收敛 dL/dE=−4.383484769610e-12（≈−L/E）、多步长一致性 PASS。
- ✅ D1 forward pytest（`tests/test_fem_diff.py` 4 项）锁回归；全仓 379 收齐。

## feat/solid 比 main 多 4 commit（全绿，请 A merge）
- `a1e370c` F3 coupler · `ce86c63` D1 forward · `4634245` D1 FD golden · `c8d640a` D1 pytest
- **请 A merge**。D1 forward 落 main 后 → E 接 S2 不动点伴随（K 对称 CG），
  伴随 dL/dE vs golden_D1.json 的 FD 对账 **rel<1e-3** = D1 验收门（A 的 gate）。
- provenance：F3 #39 待编号；D1 forward 无新算法（标准线弹性 + 参数叶子），如需登记请 A 定。

## 已完成
- **F2 FemCoupler 双向耦合**，commit `daf0a3c`，gate 绿 + 对抗审清，待 Rui 验收。
  - **零 sim.py 改动**（owned-mesh 机制，`git diff sim.py` 空）：FemCoupler(bidirectional=True)
    own bound mesh，fem.step 后写回 msh.points + refit，下一步接触变形几何。
  - V&V：F2−F1 颗粒沉降=表面挠度 δ（骑变形面下沉，rel 0）、力=mg、mesh 回写<1e-5、
    F1/F2 差异、力守恒、单向回退、sim.py 零 diff。pytest 10 passed。
  - 对抗审 2 fixes（大坐标 fp64 writeback、模式切换 owned_meshes 重置）+ 1 known-limit
    （表面速度=0，仅准静态/低速，不承诺动态）。
  - 全仓回归 **356 passed, 1 skipped**；收齐 361。provenance #38。
  - **⚠️ F2 不需 sim.py 写窗口、不需与 B 错峰**（owned-mesh 机制，请 A 确认用法）。
- **F1 FemCoupler 单向 DEM→FEM**，commit `41fd9e3`（feat/solid），gate 绿 + 对抗审清，待 Rui 验收。
  - `demcore/coupling/particle_fem.py`：读 sim.py 现有 mw_force/mw_point → 重心坐标分到 FEM
    表面节点 → FEM 变形。**owned_meshes=()，零写入 sim.py**（单向）。镜像 ParticleMbdCoupling，
    **未改 core/couplers.py**（只 import Coupler base —— 比 charter 字面"core/couplers.py 加"更一致，
    与 D 流 particle_mbd 零冲突）。
  - V&V：力守恒精确、重心分配 vs numpy fp64 3.6e-8、压缩沉降 FEM-only <5%、单向 mesh 字节不变。
  - 双盲抓修真 bug（Warp mesh_query (u,v) 非重心约定）；对抗审 7 findings 全修+回归固化。
  - 全仓回归 **345 passed, 1 skipped**（零回归），FEM+coupling 29 passed，收齐 351。
- **F0 显式 FEM 求解器**，commit `103cd79`（feat/solid），**Rui 验收通过（06-13）**。
  - `demcore/solid/fem_explicit.py`：Tet4 线弹性 + lumped mass + central diff；
    atomic-free node-centric gather 装配（CSR，位级确定）；G-1/G-3/G-4/G-6 守。
  - gate 全绿（三腿对账）：patch fp32 机器精度 3.3e-6 / numpy fp64 1e-15；
    弹性杆纵波速 ν=0 1.5%；能量同步 1.5e-4；**FemSolid(fp32) vs numpy(fp64) 瞬态 3.29e-4**。
  - pytest 17 passed（test_fem_explicit 4 + test_fem_review_fixes 13）；**全仓 339 收齐无回归**。
  - Codex 敌意对抗审 5 findings 全修固化（stable_dt 元素特征值真界 / BC 状态机 / 大刚体平移
    fp32 u0 扣除 / 材料 fail-fast / 退化单元 ValueError）。
  - 金标准 `scripts/fem_ref.py` = Codex 独立 numpy fp64（双盲，未读核心）。

## 阻塞项
无。

## 给 A：F3 coupler 收尾完，请 merge
- `feat/solid` sync 到 main HEAD（d0adbfc）后，commit **`a1e370c`** = F3 coupler 侧速度写回。
- 接你的 hook（6eecdc1）：`FemCoupler(bidirectional=True, dynamic=True)` 每步
  `vv[off+j]=fem_v[v2n[j]]`（无 origin）写 `sim.vertex_velocity_buffer()`，register 时 mark_mesh_deformable。
- **不碰 sim.py**。F1/F2（dynamic=False）字节不变。V&V：运动墙 F3 命中 (1+e)v（rel 0.000）、
  F3≠F2、23 passed（含你的 mesh_deformable_velocity 回归）。provenance #39 待编号。
- 请 A merge feat/solid（含 F3）。然后转 D1（loop_dfem，见 brief_fem_s §2）。

## ⚠️ 给 A 的重要更新：F2 不需要 sim.py 写窗口
charter 原假设「F2 双向碰 sim.py advance_mesh_points + 需 A 写窗口 + 与 B 错峰」。
**实测 sim.py：`_advance_meshes` 对 `_mesh_driven[i]` 的 mesh `continue`（跳过）** ——
owned/driven mesh 由 coupler 全权移动。FemCoupler 双向模式复用此机制（你为 MBD 建的）：
owned_meshes=(bound,) + 自己写 `msh.points` + `refit()`，**零 sim.py 核心改动**，
与 `ParticleMbdCoupling` 同构（已合并+GPU 验证）。
- ⇒ **F2 不需 sim.py 写窗口、不需与 B 流错峰**；与 F0/F1 同域同流程合并。
- spike 已验证机制（writeback 2.3e-9、mesh 每步追踪 FEM、力守恒、零 sim.py）。
- **请 A 确认 owned-mesh + per-vertex 写回 + refit 的用法无误**（接口归 A 把关）。
- F2 v1 限制：表面变形速度反馈近似 0（DEM 接触 kernel 只支持刚体 mesh 速度 mesh_vels/
  omega/pivot，非 per-vertex）；per-vertex 速度反馈才需改 sim.py 接触 kernel（真正的写窗口，留 backlog）。

## 下一步
F1：`core/couplers.py` 加 `FemCoupler`（继承 Coupler）+ `coupling/particle_fem.py`
（颗粒-面接触力 → FEM 表面节点力，重心坐标分 3 节点，atomic-free 镜像 MBD wrench staging）。
单向：FEM 受力变形，变形不回馈 DEM（DEM 仍看原 mesh）→ 不碰 sim.py 核心。

## 给 A 流的问题/请求
1. **merge 请求（F0+F1+F2，FEM 线全线）**：`feat/solid` @ `daf0a3c` 就绪可合 main ——
   F0(`103cd79`,验收过) + F1(`41fd9e3`,验收过) + F2(`daf0a3c`,待 Rui 验收)；
   **全仓回归 356 passed,1 skipped 零回归**，收齐 361。**全程零 sim.py 核心改动**
   （F0/F1 单向避开；F2 用你为 MBD 建的 owned-mesh 机制）→ **不需 sim.py 写窗口、不需与 B 错峰**。
   一次只合一个流，请 A 排期。loop_fem/ 是 FEM 线治理目录（类比各流 tasks/），合并时是否
   `git checkout main -- loop_fem` 兜底剔除请 A 定。⚠️ 工作树 `assets/meshes/*.stl` 被回归测试
   touch（行尾，未 staged/未 commit）—— 同仓库既有 "STL 行尾不传播" recipe，提示 A。
2. **provenance 编号协调**：F0+F1+F2 暂用 **#33-#38**（Tet4/Hooke/lumped mass/central diff +
   FemCoupler 单向一致节点载荷 + 双向 owned-mesh 写回，全 PUBLIC 教科书）登在
   docs/provenance_register.md，标注"待 A 统一编号"。请 A 分配正式编号 + 代码注释随之更新。
3. **FemCoupler 接口把关（F1，接口设计归 A）**：F1 将在 `core/couplers.py` 加 `FemCoupler`
   （继承现有 `Coupler` ABC，复用 `register`/`update`/`owned_meshes`），消费 sim.py 现有
   `mw_force[i,k]`/`mw_point[i,k]`（A 在 55d3a79 落地的反作用 staging）→ 映射到 FEM 表面
   三角 → 重心坐标分配到 3 节点 → FEM `f_ext`。接口镜像 `MeshReactionProbe` /
   D 流 `ParticleMbdCoupling`。**F1 spec（含 FemCoupler 接口契约）写好后请 A review**；
   单向不碰 sim.py，与 D 流 coupling/particle_mbd 文件不冲突（各自 particle_*）。

## 边界声明（红线自律）
只写 `demcore/solid/`、`demcore/coupling/particle_fem.py`、`demcore/core/couplers.py`（FemCoupler）、
`loop_fem/`。F0/F1 **不碰 sim.py**（单向避开）；F2（双向，碰 sim.py mesh）须 A 协调写窗口 + Rui 拍板。
在 feat/solid commit，**不直接 merge main**（gate 绿报 A 统一合）。
