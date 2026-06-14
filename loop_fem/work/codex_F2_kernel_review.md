# Codex F2 对抗审 — FemCoupler bidirectional delta

审查对象：`simtalks/coupling/particle_fem.py` 的 F2 bidirectional 路径，对照
`loop_fem/spec/F2.md`、`simtalks/coupling/particle_mbd.py`、G 守则。

结论：未找到会推翻当前低坐标、准静态 F2 gate 的 blocker；找到 2 个应修边界 bug，
以及 1 个 spec 已承认但必须继续标红的动态限制。官方 F2 V&V/gate 仍全绿，说明这些是
现有 gate 没覆盖的敌意边界。

## 复现命令

```powershell
python loop_fem/work/codex_F2_review_repros.py
python -m pytest -q tests/test_coupling_fem_bidirectional.py --basetemp=.pytest_tmp_f2_review
python loop_fem/gate/F2_gate.py
git diff -- simtalks/sim.py
```

实测摘要：

```text
[origin_precision_zero_deformation]
base=0e+00 max_drift_vs_initial=1.86264515e-09 max_err_vs_fem_positions=7.71284113e-10
base=1e+03 max_drift_vs_initial=6.10351562e-05 max_err_vs_fem_positions=4.43949787e-05
base=1e+04 max_drift_vs_initial=0.0009765625 max_err_vs_fem_positions=0.000791562054
base=1e+05 max_drift_vs_initial=0.0078125 max_err_vs_fem_positions=0.00669000047

[mode_switch_rebind]
after_f2_bind owned_meshes=(0,)
after_toggle_false_rebind bidirectional=False owned_meshes=(0,)
mesh_driven_after_register=True

[surface_velocity_table]
finite_difference_skin_velocity=[ 6.208817e-07 -2.499970e-01 -6.208817e-07]
sim_mesh_velocity_row=[0. 0. 0.]

[late_motion_guard]
set_mesh_motion_after_register=rejected:ValueError
set_mesh_motion_before_register_then_register=rejected:ValueError

[deterministic_writeback_refit]
five_repeated_outputs_bitwise_identical=True
```

F2 pytest：`5 passed in 8.63s`。F2 gate：全部 PASS，`sim.py zero diff | clean`。
`git diff -- simtalks/sim.py` 输出为空。

## Findings

### 1. high — 大坐标下零变形 F2 writeback 也会移动 mesh，违反“回写机器精度/重心化”预期

代码点：`_fem_to_skin()` 写 `points[j] = fem_x[v2n[j]] + origin`
（`simtalks/coupling/particle_fem.py:149`），`bind()` 中
`self._origin_vec = wp.vec3(float(o[0]), ...)`（`particle_fem.py:285`）。
`FemSolid` 本身把参考坐标重心化（`simtalks/solid/fem_explicit.py:428`），但 F2 回写把
fp64 `_origin` 先压成 fp32，再与 fp32 centroid-frame `fem.x` 相加。

敌意复现：`loop_fem/work/codex_F2_review_repros.py:70` 构造 float64 大坐标 FEM/mesh，
不施加任何位移，直接运行 `_fem_to_skin`。结果在 `base=1e5` 时 mesh 被写动
`7.8125e-3`，接近 F2 V&V 颗粒半径量级；即使 `base=1e4` 也有 `9.77e-4`。
这不是物理变形，是舍入路径差异：

- 初始 DEM mesh：`np.float32(absolute_vertex)`。
- F2 回写：`np.float32(np.float32(relative_vertex) + np.float32(origin))`。

用 numpy 模拟“一次性 fp64 加完再 cast fp32”，同一批数据的 `drift_vs_initial` 为 0；
说明至少可以消掉额外的一次舍入 drift。但绝对坐标 `wp.Mesh.points` 仍是 fp32，
所以大坐标下最终接触几何仍受 fp32 ULP 限制。

建议修法：

1. 最小修：`_origin_vec` 改成 fp64 origin（例如 `wp.vec3d` 或 device array vec3d），
   kernel 内把 `fem_x` 分量转 fp64 后与 origin 相加，最后写入 fp32 `points`，做到
   “final store 才舍入一次”。同时新增大坐标零变形回归：`_fem_to_skin` 不应改变初始 mesh bytes
   或至少应等于 `np.float32(fem.positions()[v2n])`。
2. 工程级修：若要真正支持 CAD/CAE 常见大坐标 + mm 级变形，DEM mesh 也需要共享局部坐标原点
   或等效 floating-origin；否则 final `wp.Mesh.points` fp32 仍会吃掉小变形。这个超出 F2 小修，
   但必须在 spec/已知限制中直说。

### 2. medium — 同一 coupler 从 F2 切回 F1 后重复 bind，`owned_meshes` 残留导致 False 模式仍驱动 mesh

代码点：`__init__` 初始化 `owned_meshes=()`（`particle_fem.py:193`），但 `bind()` 只在
`self.bidirectional` 为真时设置 `self.owned_meshes = (mesh_index,)`
（`particle_fem.py:286`），没有 `else: self.owned_meshes = ()`。

敌意复现：`loop_fem/work/codex_F2_review_repros.py:90`：

```text
after_f2_bind owned_meshes=(0,)
after_toggle_false_rebind bidirectional=False owned_meshes=(0,)
mesh_driven_after_register=True
```

这会造成 `bidirectional=False` 但 `register_coupler()` 仍把 mesh 标成 driven
（`simtalks/sim.py:1372`），`_advance_meshes()` 跳过它（`simtalks/sim.py:1658`），而
`FemCoupler.update()` 又因为 `self.bidirectional` 为 False 不写回（`particle_fem.py:356`）。
结果是一个“F1 模式但 mesh 被锁成 coupler-driven”的半状态。

常规 API `FemCoupler(fem, bidirectional=False)` 是安全的；问题来自 public mutable
`bidirectional` 或重复 bind 的状态残留。敌意 review 下这算应修 API 状态 bug。

建议修法：

- 在 `bind()` 中无条件按当前模式重置：
  `self.owned_meshes = (int(mesh_index),) if self.bidirectional else ()`。
- 更稳：把 `bidirectional` 视为构造后不可变，或提供显式 `set_bidirectional()`，切换时同步
  `owned_meshes` 并禁止 registered 后切换。
- 增加回归：F2 bind 后切到 False 再 bind/register，`owned_meshes == ()` 且
  `sim._mesh_driven[mesh] is False`。

### 3. accepted-risk / high for dynamics — F2 几何在动，但 DEM surface velocity 表仍为 0

代码点：MBD 在 skin update 后还会更新 `_mesh_vels/_mesh_omegas/_mesh_pivots`
（`simtalks/coupling/particle_mbd.py` 的 `_surface_motion_update`）；F2 只写 points + `refit()`
（`particle_fem.py:356`），不更新 `sim._mesh_vels`。

敌意复现：`loop_fem/work/codex_F2_review_repros.py:104` 给 FEM surface nodes prescribed velocity，
执行一次 F2 update：

```text
finite_difference_skin_velocity=[ 6.208817e-07 -2.499970e-01 -6.208817e-07]
sim_mesh_velocity_row=[0. 0. 0.]
```

这与 spec §1 的 v1 限制一致，不是隐藏实现 bug；但动态工况下不是“小误差”：
DEM mesh contact kernel 用 `mesh_vels + omega x (cp-pivot)` 参与法向阻尼、切向历史更新。
当 FEM skin 以约 `0.25 m/s` 运动而 velocity row 为 0，阻尼和切向相对速度方向/幅值都错。
准静态沉降 gate 可接受；动态冲击、快速弹性回弹、强阻尼接触下可能注入或移除非物理能量，
显式交错稳定性会被进一步削弱。

建议修法：

- F2 v1 文档继续标红：只验准静态/低速，不承诺动态冲击。
- 如果要推进 F2 dynamic：至少需要 per-vertex surface velocity 或面片插值 velocity；
  现有 per-mesh rigid velocity row 无法表达 deforming surface。不要用单一 mesh velocity
  伪装 deforming velocity。
- 增加一个 xfail/known-limit 测试：驱动 FEM skin 非零速度时，证明 `_mesh_vels` 仍为 0，
  防止团队误以为 F2 已有速度反馈。

## 敌意清单逐条结论

1. 双缓冲时序：通过。`FemSolid.step()` 每个 substep 后执行
   `self.x, self.x_new = self.x_new, self.x`（`fem_explicit.py:481`），所以 update 末尾读到的是最后
   一个 substep 的新位置缓冲。
2. owned-mesh / refit 时序：通过当前设计。`Coupler.update` 在 `_advance_meshes` 前
   （`simtalks/sim.py:1804`），owned mesh 被 `_advance_meshes` 跳过（`sim.py:1658`），F2 自己每步
   `refit()`（`particle_fem.py:360`）。这实现 spec 的一步显式交错延迟：本步 contact 用上步
   deformed mesh，本步 FEM step 后写回给下一步。`mesh_advance_every>1` 不会节流 owned mesh 的 F2
   refit。
3. `_origin_vec`：有 high finding，见 #1。
4. 模式切换 / instance vs class `owned_meshes`：常规构造安全；重复 bind + public 模式切换有
   medium finding，见 #2。
5. late-motion guard 与 owned mesh：通过。`sim.set_mesh_motion()` 在 register 后直接拒绝
   coupler-driven mesh；register 前设置 motion 会被 `register_coupler()` 拒绝。未发现 F2 下
   `_mesh_motion` 检查误伤正常 owned mesh。
6. mesh 速度反馈缺失：是已知 v1 限制，但动态风险真实，见 #3。
7. 确定性：简单 writeback + `refit()` 5 次重复输出 bitwise identical；官方 F2 gate 也 PASS。
   未复现 refit 非确定性。

## 审过认为稳的点

- `bidirectional=False` 新构造路径仍是 F1：`owned_meshes=()`，不写 `msh.points`，现有 F2 pytest 覆盖。
- `register_coupler()` 对 owned mesh 的 double-write guard 有效；late prescribed motion 两种顺序都拒绝。
- F2 对 `simtalks/sim.py` 零改动成立；本次 `git diff -- simtalks/sim.py` 为空。
- 当前低坐标准静态 V&V 全绿：`tests/test_coupling_fem_bidirectional.py` 5 passed，`F2_gate.py` 全 PASS。
