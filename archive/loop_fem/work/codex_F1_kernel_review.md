# Codex F1 Kernel Review — FemCoupler 对抗审

审查对象：`simtalks/coupling/particle_fem.py`，对照 `loop_fem/spec/F1.md`、G 守则、`simtalks/coupling/particle_mbd.py`。

基线我已复跑：

- `python -m pytest -q tests/test_coupling_particle_fem.py --basetemp=.pytest_tmp` -> `6 passed`
- `python loop_fem/gate/F1_gate.py` -> 全锚 PASS；但写 `loop_fem/gate/F1_result.md` 遇到 `PermissionError`
- `python loop_fem/work/codex_F1_kernel_repros.py` -> 预期返回 1；它是敌意复现脚本，命中下列边界问题
- `python -m pytest -q -x` -> pytest 默认 temp 目录无权限；改 `--basetemp=.pytest_tmp_all` 后 180s 超时，已跑到 57 个点未见 failure

## Findings

### 1. major — `_n_sub` 只按第一次 `dt` 计算，变步长会绕过 FEM CFL

位置：`particle_fem.py:161`, `particle_fem.py:243-248`

`FemCoupler.update()` 第一次进来才算：

```python
if self._n_sub is None:
    fem_dt = self.fem.stable_dt(safety=0.5)
    self._n_sub = max(1, int(np.ceil(dt / fem_dt))) if fem_dt > 0 else 1
sub_dt = dt / self._n_sub
```

这默认后续 `dt` 不变。DEM API 允许每次 `sim.step(dt)` 传不同 `dt`，所以第一次小步长会把 `_n_sub` 固定成 1，后续大步长直接拿超 CFL 的 `sub_dt` 推 FEM。

最小复现：`python loop_fem/work/codex_F1_kernel_repros.py`

关键输出：

```text
[subcycle]
variable_dt_step_dts=[0.005, 0.025]
variable_dt_stale_violation=True
```

其中 fake FEM 的 `stable_dt()` 固定为 `0.01`。第二次 update 的 FEM 实际步长 `0.025 > 0.01`。

建议修法：每个 update 都基于当前 `dt` 重算 `n_sub`，并对 `stable_dt` 做 `isfinite && >0` 校验。加 `max_subcycles` 或至少 warning/raise；否则极小 FEM dt 会静默性能塌方。

### 2. major — 多 FemCoupler / 重复注册同一 FemSolid 会在一个 DEM step 内多次推进 FEM

位置：`particle_fem.py:217-248`, `sim.py:1371`, `sim.py:1803`, `fem_explicit.py:467`

`DemSim.register_coupler()` 只 append coupler，不防重复，也不防多个 FemCoupler 共享同一 `FemSolid`。每个 FemCoupler 都各自 `fem.step(sub_dt, f_ext=self._fem_fext)`。结果是同一个 DEM step 内 FEM 被推进多次；同时 `FemSolid.step()` 把 `self.f_ext` 设为最后一个 coupler 的数组，诊断只看到最后一个载荷源。

最小复现输出：

```text
[multi_coupler]
step_calls_one_dem_step=2
step_dts=[0.1, 0.1]
f_ext_is_first=False f_ext_is_second=True
```

这不是线性叠加等价：两个载荷源应先合成一个 nodal `f_ext`，然后 FEM 走一次 `dt`；现在是顺序走两次 `dt`。

建议修法：F1 最小闭环可以先加 owner guard：一个 `FemSolid` 只能被一个 active `FemCoupler` 注册，重复注册同一对象也 fail loud。更完整的修法是让一个 FemCoupler 支持多 mesh binding，所有 binding reduce 到同一个 `_fem_fext` 后只调用一次 `fem.step()`。

### 3. major — 退化/极小三角没有 bind-time guard，query miss 会静默丢力

位置：`particle_fem.py:54-69`, `particle_fem.py:99-109`

`_barycentric()` 对 `denom` 没守卫；更糟的是，如果 `wp.mesh_query_point_no_sign()` 对退化三角返回 `q.result=False`，当前代码直接跳过该接触，导致 bound mesh 上已经 staging 的接触反作用完全丢失。

最小复现输出：

```text
[geometry]
degenerate_has_nonfinite=False
degenerate_force_error=3.741657e+00
degenerate_nodal=
[[0. 0. 0.]
 [0. 0. 0.]
 [0. 0. 0.]]
```

输入 force 是 `[1, 2, 3]`，误差 `sqrt(14)`，即整条接触力被丢掉。当前 gate 的规则网格不会覆盖这个面质量问题。

建议修法：`bind()` 时用 host fp64 扫 `mesh.indices`，按 mesh extent 相对阈值拒绝零面积/极小面积三角；显式 `vertex_to_node` 后也检查映射到 FEM node 的 face 不退化。kernel 内对 `q.result=False` 加 device counter，至少让调试/gate 能发现 bound contact miss，不要静默守恒失败。

### 4. major — 使用原始 `cp` 算重心，面外/三角外点会产生非物理力分配

位置：`particle_fem.py:99-109`

代码用 mesh query 只拿 face，再用原始 `cp` 对该 face 算投影重心。若 `cp` 因 fp32 或边界情形不在该三角面内：

- 面外：合力守恒，但只用面节点力无法保原始 `cp` 的力矩。
- 三角外：会出现负权重或 >1 权重，合力和仿射力矩可守，但节点载荷非物理。

最小复现输出：

```text
off_plane_force_error=0.000000e+00
off_plane_moment_error=[ 0.  -0.2  0. ]
outside_nodal_z=[-1.20000005  3.60000014  0.60000002]
outside_has_negative=True
```

建议修法：明确策略二选一：

- 严格模式：要求 `cp` 到选中三角平面距离和 barycentric 越界都在 tolerance 内，否则计数并 fail loud。
- 鲁棒模式：对 `cp` 做 triangle closest-point/clamped barycentric，再分配到表面点；这会代表投影点载荷，不代表面外原始点力矩。若要保面外力矩，需要额外 nodal couple/traction 模型，F1 当前没有。

不要直接把 raw `cp` 的 unclamped 权重送进 FEM。

### 5. major — staging 按 `sim.n * fem.n_node` 分配，生产规模会 OOM

位置：`particle_fem.py:220-221`

`_stage_f = wp.zeros((sim.n, self.fem.n_node), dtype=wp.vec3)` 用的是全部 FEM node，不是 F1 spec 里讨论的 surface/compact target。内存是：

```text
12 bytes * n_particles * n_fem_node
```

例：`50k particles * 50k nodes * vec3 fp32 ~= 30 GB`。gate 规模太小，不会暴露。对真实 DEM-FEM 接触，这个会比 kernel 算法正确性更早成为不可用点。

建议修法：F1 可先做 surface-node compact id：`mesh vertex -> compact surface column -> FEM node`，stage shape 变 `(n, n_surface)`；更稳的是按 F1 spec backlog 的 per-contact compact staging `(n, k_slots, 3)` + deterministic reduce。

### 6. minor — `owned_meshes=()` 正确，但 late `set_mesh_motion()` 可破坏 one-way 静态 mesh 假设

位置：`particle_fem.py:148`, `particle_fem.py:177-183`, `sim.py:1624-1676`

FemCoupler 自己不写 `sim.meshes[*].points`、不 `refit()`，这一点成立。但因为 `owned_meshes=()`，`sim.register_coupler()` 不会把 bound mesh 标成 driven。`bind()` 只检查当时 `_mesh_motion` 为 0；bind/register 后用户仍可调用 `sim.set_mesh_motion(index=bound_mesh, velocity=...)`，sim 会在 `_advance_meshes()` 移动 mesh 并 refit。

真实 `DemSim` 复现输出：

```text
[late_mesh_motion]
set_mesh_motion_accepted=True
mesh_delta_norm=1.732051e-01
```

这不是 FemCoupler 主动写 mesh，但它绕开了 F1 “bound mesh static / DEM mesh bytes unchanged” 的使用前提。

建议修法：在 FemCoupler.update() 低成本检查 bound mesh `_mesh_motion` 仍为零，发现 late prescribed motion 直接 raise。或者在 sim 层增加 observer lock；不要用 `owned_meshes` 解决，因为那会误导 `_advance_meshes` 路径并改变 F1 单向语义。

### 7. minor — 显式 `vertex_to_node` 接受 per-face collapsed mapping

位置：`particle_fem.py:198-202`

默认坐标匹配对重复/缺失节点会 loud fail，复现输出：

```text
default_duplicate_loud=True
default_missing_loud=True
```

但显式 map 只检查 shape/range。`vertex_to_node=[0,0,2]` 对单三角被接受：

```text
explicit_duplicate_accepted=True
```

这会把一个非退化 DEM triangle 映射成 FEM 上的退化载荷面，力可守恒但力矩/载荷位置错。

建议修法：对每个 mesh face 检查 `vertex_to_node[face]` 三个 node 至少在该 face 内互异，并且对应 FEM reference/current coordinates 面积 > tol。全局 seam duplicate 可以允许，但同一 face collapse 不应静默接受。

## 审过认为稳的点

- 确定性/atomic-free：CPU 上同一输入重复 8 次，`f_ext` bytes 位级一致；同粒子多 slot、不同粒子同节点都走 own-row staging + fixed ascending reduce。复现输出 `bitwise_repeat=True`。`force_error=1.46e-07` 是 fp32 累加量级，不是非确定性。
- `stage_f.zero_()` + reduce overwrite：当前路径每步 reduce 覆盖全部 `f_ext[node]`；无接触节点会归零，没有 stale force 泄漏。
- 单向主路径：`particle_fem.py` 没有 `msh.points[...] = ...`，没有 `refit()`；正常静态 bound mesh 下 gate 的 one-way byte check 已过。
- bind 默认映射：坐标重复或缺失会响亮失败；`mesh_indices` 是 `sim.meshes[mi]` 的局部 vertex index，`v2n` 长度也是同一 mesh 的 local vertex 数，局部/全局索引空间没有看出错配。
- 设备护栏：`bind()` 和 base `Coupler.register()` 都比较 `wp.get_device(self.device)` 与 `sim.device`。本机无 CUDA driver，未能实测 cross-device GPU launch，但代码路径比 MBD 少不了关键 guard。

## 结论

没抓到当前 F1 gate 内的 blocker；正常 CPU、小网格、固定 dt、单 coupler、接触点严格在合法三角内时实现能过。真正的风险在 gate 外：变步长、多个载荷源/重复注册、坏面/边界点、生产规模 staging 内存。这些都应在 F1 合入前至少加 fail-loud guard；否则后续 F2 或真实 DEM-FEM 场景会把错误表现成“仿真不稳/不收敛”，定位成本高。
