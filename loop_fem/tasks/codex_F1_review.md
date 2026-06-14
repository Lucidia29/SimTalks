# Codex Brief — F1 对抗审（敌意 review FemCoupler）

> 双盲构建/收敛已结束（V&V 6 passed，gate 绿）。切换角色：**对抗审查者，默认敌意**，
> 预设 `simtalks/coupling/particle_fem.py` 的 FemCoupler 有 bug，主动找。
> worktree `C:\_Projects\SimTalks\fem`，分支 feat/solid。

## 审查对象
`simtalks/coupling/particle_fem.py`（FEM-S 写的 DEM→FEM 单向耦合）。**通读它**，对照
`loop_fem/spec/F1.md` 契约 + G 守则 + `simtalks/coupling/particle_mbd.py`（同构范例）。

## 已知现状（不重复，找新隐患）
- V&V 全绿：力守恒精确、matches_numpy 3.6e-8、one-way mesh 字节不变、压缩沉降 FEM-only <5%。
- 双盲交叉腿已抓修一个真 bug（原误用 Warp mesh_query (u,v) 当重心；已改显式重心）。
- 找 gate **没覆盖**的隐患。

## 敌意清单（逐条找反例/最小复现）
1. **确定性/atomic-free**：`_fem_stage_force`（per particle own-row）+ `_fem_reduce_force`
   （per node 定序）。多次跑 f_ext 是否位级一致？stage_f.zero_() + own-row 写有无隐藏 race？
   两接触落同一节点（同粒子不同 slot、或不同粒子）累加序是否确定？
2. **重心/几何**：`_barycentric` 的 denom 退化（细长/退化三角）守卫？接触点在三角外
   （fp32 投影到面外）时权重出负/>1 是否仍守恒、是否该钳位？mesh_query 选错面的边界情形？
3. **子循环**：`_n_sub = ceil(dt/fem.stable_dt(0.5))` 惰性算一次后固定 —— 若 dt 跨 update
   变化会失稳吗？fem.stable_dt 为 0/inf 的退化？n_sub 极大（>1e4）时的静默性能塌方有无告警？
4. **单向铁律**：确证 owned_meshes=()、不写 sim.meshes.points、不 refit；任何路径会动 DEM mesh 吗？
5. **bind/映射**：vertex_to_node 坐标匹配（tol）在重合/近重合节点下的歧义；mesh 顶点≠FEM 节点
   时是否响亮失败；mesh_indices/mesh_points 取自 sim.meshes[mi]，与 v2n 索引空间是否一致（局部 vs 全局）？
6. **f_ext 寿命/别名**：FemCoupler 持有 _fem_fext，fem.step 存 self.f_ext=该数组；多耦合器/
   多次 register 会互相覆盖吗？reduce 每步 overwrite 是否漏清（无接触的节点是否归零）？
7. **设备护栏**：bind 的 wp.get_device 比较；cross-device launch（GPU 上 fem 与 sim 异设备）。

## 交付
- `loop_fem/work/codex_F1_kernel_review.md`：每条 = 严重度（blocker/major/minor/nit）+ 最小复现/论证
  + 建议修法。找不到 blocker 也明说审了哪些、为何认为稳。
- ⚠️ **只读审 + 写 review 文档 + 可写最小复现到 loop_fem/work/**。
  **不改** `simtalks/coupling/particle_fem.py` / `simtalks/solid/` / sim.py（修法由 FEM-S 定夺）。
