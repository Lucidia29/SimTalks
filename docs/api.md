# simtalks API 简明参考

本文只整理当前仓库已有接口。更细的字段约束以 docstring、Pydantic schema 和测试为准。

## simtalks.particle

### `DEMSolver`

> canonical 导入：`from simtalks.particle import DEMSolver`。`DemSim` 是 legacy 别名（将于 R5b-7 移除，新代码用 `DEMSolver`）。

命令式 DEM 求解器，支持球形颗粒、线性或 Hertz 接触、切向/滚动历史、多材料、可选 STL mesh boundary、基础 PBC、BPM bond、checkpoint。

构造函数：

```python
DEMSolver(
    n, radius, mass, box_lo, box_hi, model="linear",
    kn=0.0, cn=0.0, kt=None, ct=0.0,
    e_star=0.0, g_star=None, nu=0.3, beta=0.0,
    mu=0.0, mu_r=0.0,
    materials=None, mat=None, wall_material=0, pair_overrides=None,
    mesh_vertices=None, mesh_faces=None, mesh_material=None,
    periodic=(False, False, False),
    bond_kn=0.0, bond_ks=None, bond_sigma_c=1e30,
    bond_tau_c=1e30, bond_lambda=1.0, kb_slots=8,
    global_damping=0.0,
    gravity=(0.0, -9.81, 0.0), device=None, k_slots=16,
)
```

常用方法：

| 方法 | 说明 |
|---|---|
| `set_state(x, v, w=None, flags=None)` | 设置位置、速度、角速度和 flags。 |
| `get_state()` | 返回 `(x, v)` numpy 数组。 |
| `get_rotation()` | 返回角速度 `w` numpy 数组。 |
| `step(dt)` | 推进一步，更新接触、bond、积分、mesh motion。 |
| `synchronize()` | 同步 Warp device。 |
| `energy()` | 返回 `ke`、`pe_contact`、`pe_gravity`、`total`。当前不含 bond 弹性能。 |
| `momentum()` | 返回线动量和关于 COM 的角动量。 |
| `bond_particles(gap_factor=0.05, pairs=None)` | 给邻近颗粒或显式 pair 创建 BPM bond，返回 bond 数。 |
| `bond_count()` | 返回 intact bond 数，每条 bond 只计一次。 |
| `set_mesh_motion(velocity, omega, pivot)` | 设置 mesh boundary 刚体平移和绕 pivot 旋转。 |
| `save(path)` | 写 npz restart checkpoint。 |
| `DEMSolver.load(path, device=None)` | 从 `save()` 写出的 checkpoint 重建求解器。 |

### `stable_timestep`

```python
stable_timestep(
    model, radius, mass=None, density=None,
    kn=None, shear_modulus=None, nu=0.3, safety=0.2,
)
```

返回显式 DEM 推荐时间步。`linear` 使用接触半周期；`hertz` 使用 Rayleigh 面波判据。多分散系统应传最小半径/质量和最大刚度一侧的保守参数。

导出常量：`MODEL_LINEAR`、`MODEL_HERTZ`、`FIX_TRANSLATION`、`FIX_ROTATION`。

## simtalks.schema

### `Scene`

完整声明式仿真描述，版本 `schema_version="0.1"`。主要字段：

| 字段 | 类型/含义 |
|---|---|
| `description` | 场景描述。 |
| `contact_model` | `{"type": "linear"}` 或 `{"type": "hertz"}`。 |
| `materials` | `Material` 列表。linear 需要 `kn`；hertz 需要 `young`。 |
| `domain` | `lo`、`hi`、`periodic`、`wall_material`。 |
| `mesh_boundaries` | `MeshBoundary` 列表；forward v1 只支持一个 mesh。 |
| `particles` | `ExplicitParticles`、`PackedBed` 或 `PourInjector`。 |
| `bonds` | 可选 `Bonds`。 |
| `solver` | `duration`、`dt` 或 `"auto"`、`gravity`、`global_damping`、`device`。 |
| `output` | `directory`、`frame_interval`、`formats`，格式为 `"vtp"` 或 `"h5"`。 |

### 组件模型

| 类 | 用途 |
|---|---|
| `Material` | 密度、接触参数、摩擦、滚阻。 |
| `Domain` | 轴对齐盒域；周期轴 v1 为 wrap-only 普通接触。 |
| `MeshBoundary` | STL boundary，含 translate、velocity、omega、pivot。 |
| `ExplicitParticles` | 显式 positions 和可选 velocities。 |
| `PackedBed` | 调用 `particle.generate.pack_box` 做半径生长填充。 |
| `PourInjector` | 圆盘源注入颗粒。 |
| `Bonds` | BPM bond 网络参数。 |
| `Solver` | 时间步、时长、重力、阻尼和设备。 |
| `Output` | 输出目录、帧间隔和格式。 |

### `json_schema`

```python
json_schema() -> dict
```

返回 `Scene.model_json_schema()`，供 agent 学习输入空间。

## simtalks.forward

| 函数 | 说明 |
|---|---|
| `build(scene)` | 从已验证 `Scene` 构造 `(DEMSolver, injectors)`。 |
| `run(scene, progress=None, return_sim=False)` | 执行 `Scene`，返回机器可读 report；`return_sim=True` 时返回 `(report, sim)`。 |
| `run_json(scene_json, progress=None)` | 接收 JSON 文本或 dict，验证后运行，是 agent 最短入口。 |

`run()` report 的关键字段：

| 字段 | 含义 |
|---|---|
| `scene` | 描述文本。 |
| `n_particles` / `n_active` | 总颗粒数和 active 颗粒数。 |
| `steps` / `dt` / `duration` | 步数、时间步和实际物理时长。 |
| `bonds_intact` | 有 bond 时返回 intact bond 数。 |
| `final` | `ke`、`pe_contact`、`max_speed`、`finite`。 |
| `frames` | 输出帧索引和时间。 |
| `energy_history` | 每输出帧的能量记录。 |
| `output_dir` | 有输出时的目录，否则为 `None`。 |
| `warnings` | 可选，注入器饱和等非静默告警。 |

## simtalks.io.h5io

### `H5Writer`

```python
H5Writer(path, sim, description="", created_unix=0)
```

append-only 写入 `docs/result_format_spec.md` v0.1 的 HDF5 结果文件。支持 context manager：

```python
with H5Writer("out/result.h5", sim, description="case") as writer:
    writer.write_frame(sim)
```

属性/方法：

| 方法 | 说明 |
|---|---|
| `write_frame(sim)` | 写一帧 position、velocity、angular_vel、active mask 和 history。 |
| `n_frames` | 已写帧数。 |
| `close()` | 关闭 HDF5 文件。 |

### `H5Reader`

```python
H5Reader(path)
```

读取 simtalks HDF5 文件，支持 context manager。

| 方法 | 说明 |
|---|---|
| `info()` | 返回根属性 dict。 |
| `n_frames` | 帧数。 |
| `frame(i)` | 读取第 `i` 帧；支持负索引。 |
| `history()` | 返回 history 各字段数组。 |
| `topology()` | 返回 radius、mass、material、particle_id 等拓扑数组。 |
| `close()` | 关闭文件。 |

## simtalks.mcp_server

启动：

```powershell
.\.venv\Scripts\python.exe -m simtalks.mcp_server
```

工具：

| 工具 | 参数 | 返回 |
|---|---|---|
| `get_scene_schema()` | 无 | Scene JSON Schema。 |
| `validate_scene(scene_json)` | JSON 字符串 | `{valid, errors}`。 |
| `run_scene(scene_json)` | JSON 字符串 | forward report；最终状态保留给后续 query/render。 |
| `query_state(what="summary")` | `"summary"`、`"energy"`、`"bounds"` | 最后一次运行的概要、能量或 active bbox。 |
| `render_snapshot(png_path="", view="side")` | PNG 文件名、`"side"`/`"top"`/`"iso"` | 临时目录中的 PNG 路径、渲染颗粒数和视角。 |
| `run_vv_gate(scope="fast")` | `"fast"` 或 `"full"` | `{green, exit_code, summary}`。 |
| `get_calibration_schema()` | 无 | 反演 CalibrationSpec JSON Schema。 |
| `compute_gradient(calibration_json)` | JSON 字符串 | 反演目标对参数的梯度。 |
| `run_calibration(calibration_json)` | JSON 字符串 | 反演结果（拟合参数 + 收敛信息）。 |

资源限制通过环境变量控制：`DEMCORE_MCP_MAX_PARTICLES` 和 `DEMCORE_MCP_MAX_STEPS`。

## simtalks.particle.generate

| 接口 | 说明 |
|---|---|
| `packing_fraction(x, radius, lo, hi, margin=None)` | 计算内部盒区 solid fraction。 |
| `pack_box(n, box_lo, box_hi, target_radius=None, target_phi=0.64, seed=0, device=None, max_macro=120, relax_steps=200, grow_rate=1.03, max_overlap=0.02, verbose=False)` | 半径生长填充，返回 `(positions, radius_final)`。 |
| `pack_poly(radii, box_lo, box_hi, seed=0, device=None, max_macro=200, relax_steps=200, grow_rate=1.03, max_overlap=0.02, verbose=False)` | 多分散指定半径填充（比例生长至 s=1）；jamming/不适配时响亮报错，返回 `positions`。 |
| `park_inactive(sim, indices, anchor=None)` | 将颗粒停泊到域外并置为 `INACTIVE`。 |
| `DiskInjector(sim, center, radius, direction=(0,-1,0), speed=1.0, rate=None, mass_rate=None, particle_radius=None, spacing_factor=1.1, seed=0, start_time=0.0, end_time=None, recycle=False)` | 圆盘源工厂；`rate`(个/s) 与 `mass_rate`(kg/s) 二选一；`[start_time, end_time]` 内开启；`recycle=True` 回收本源经开放面删除的颗粒（稳态输送）。调用 `update(t, dt)` 激活停泊颗粒。 |

## simtalks.io.meshio 与 simtalks.io.viz

| 接口 | 说明 |
|---|---|
| `meshio.load_stl(path)` | 读取 ASCII 或 binary STL，返回去重顶点和面索引。 |
| `viz.dump_frame(path, x, radius, v=None)` | 写 VTP 帧。 |
| `viz.view(frame_dir, point_size=7.0)` | 查看帧目录。 |
| `viz.snapshot(frame_file, png, point_size=7.0, cpos=None)` | 从 VTP 生成 PNG 快照。 |
