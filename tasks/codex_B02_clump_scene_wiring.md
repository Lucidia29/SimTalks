# 任务编号: codex_B02_clump_scene_wiring

## 目标
让**多球团簇**可以在声明式 Scene JSON 里声明：在 `simtalks/schema.py` 增加团簇模板定义
与团簇颗粒源，在 `simtalks/runner.py` 把它们展开成 member 球并刚化（调用已写好的
`stamp_clumps` / `assemble_clump_sources` / `DemSim.bind_clumps`），补 schema 往返 +
runner 集成测试 + 一个示例场景。**纯接线 + 测试，不碰任何刚体/几何算法。**

## 上下文
simtalks 是 Python 系统层 + NVIDIA Warp kernel 的 DEM 内核，工作目录（本流 worktree）：
`C:\_Projects\SimTalks\particle`（分支 feat/particle）。运行 python 用全局解释器
（`python -m pytest ...`；Warp 1.14，CPU 可跑全部测试）。

团簇刚体动力学（自由翻滚守恒、落地、碰撞、checkpoint）与**模板/盖章几何层都已写好且 V&V
全绿**（`tests/test_clumps.py`、`tests/test_clumps_template.py`，勿改）。你只把已就绪的
Python API 暴露给 Scene JSON。

### 已就绪的 API（你接到这里，不要改它们）
`simtalks/generate.py`：
```python
class ClumpTemplate:
    # body 系、COM 居中的刚性多球形状
    def __init__(self, offsets, radii, name="")        # 显式 (k,3) offsets + (k,) radii
    @classmethod dumbbell(radius, separation=None, name=...)     # 2 球
    @classmethod linear(radius, n, overlap=0.0, name=None)      # n 球一字排
    @classmethod triangle(radius, name=...)                      # 3 球等边
    @classmethod tetrahedron(radius, name=...)                   # 4 球正四面体
    n_spheres, bounding_radius                                   # 只读属性

def stamp_clumps(template, positions, orientations=None, rng=None):
    # positions: (K,3) 每个副本的 COM 世界坐标
    # orientations: None=全单位姿态 / "random"(需 rng) / (K,4) 四元数(x,y,z,w)
    # 返回 (member_xyz (M,3), member_radii (M,), clump_id (M,))，clump_id ∈ 0..K-1

def assemble_clump_sources(sources):
    # sources: [(member_xyz, member_radii, clump_id_local), ...]
    # 返回拼接后的 (member_xyz, member_radii, clump_id_global)，全局唯一 id
```
`simtalks/sim.py`：`DemSim.bind_clumps(clump_ids)` —— 传**长度 = n 的 per-particle 数组**
（-1=自由球，否则 0..C-1 团簇号），从当前粒子状态算 COM/惯量并刚化。**构造 DemSim 后、
set_state 放好坐标后再调用**（参考 `tests/test_clumps_template.py::_build`）。

### 我设计的 Scene 形状（照此实现，不要自创别的结构）
1. `Scene` 加字段 `clump_templates: List[ClumpTemplateSpec] = []`。
   `ClumpTemplateSpec`（判别式 union，仿 schema.py 里 `SizeDistribution` 的 discriminator 写法）：
   - 内置形状：`{"name": <str 唯一>, "shape": "dumbbell"|"linear"|"triangle"|"tetrahedron",
     "radius": <float>, "separation"?: float(仅 dumbbell), "n"?: int(仅 linear),
     "overlap"?: float(仅 linear)}`
   - 显式：`{"name": <str>, "shape": "explicit", "offsets": [[x,y,z],...],
     "radii": [r,...]}`
2. 新增团簇颗粒源 kind `"clump"`，并入 `ParticleSource` union：
   `{"kind": "clump", "template": <模板 name>, "material": <name>,
     "positions": [[x,y,z],...], "orientations"?: "random" | [[x,y,z,w],...],
     "seed"?: int}`
   —— `positions` 给每个团簇副本的 COM；`orientations` 缺省单位姿态。

### runner 接线（`simtalks/runner.py` `build()`）
固定 n 设计：所有粒子数在构造 `DemSim` 前必须先数清（见现有 injector 的处理，
第 104–121 行把 injector 粒子追加进 `x/v/r/m/mt`）。团簇照同样套路：
1. 先按 name 建模板字典：`{spec.name: ClumpTemplate.<shape>(...) 或 ClumpTemplate(offsets,radii)}`。
2. 对每个 `kind=="clump"` 源：`stamp_clumps(template, positions, orientations, rng=default_rng(seed))`
   → (member_xyz, member_r, cid_local)；记下该源的 material。
3. 用 `assemble_clump_sources([...])` 合并所有团簇源 → 全局 member_xyz/r/cid。
   把这些 member 当普通粒子追加进 `x/v/r/m/mt`（material 按源展开到每个 member；
   质量 = 4/3 π r³ ρ，与现有写法一致）。
4. 构造 `DemSim(...)`、`sim.set_state(x=x, v=v)` 之后，构造一个**长度 = 总 n** 的
   per-particle clump_id 数组（非团簇粒子填 -1，团簇 member 填其全局 cid），调用
   `sim.bind_clumps(that_array)`。注意 cid 要再加上「团簇 member 在总数组里的起始偏移」
   无关——bind_clumps 要的是 clump 编号本身全局唯一即可；member 在数组里的位置由你放置。
   （最稳妥：团簇 member 紧挨着放，记录它们在总数组的 index 段，构造 per-particle 数组。）

## 交付物
1. `simtalks/schema.py`：`ClumpTemplateSpec`（判别式 union）+ `kind="clump"` 源 + 并入
   `ParticleSource` + `Scene.clump_templates`；含单位/描述；必要的引用校验
   （clump 源的 `template` 必须在 `clump_templates` 里、`material` 必须存在——仿
   现有 `Scene._check_refs`）。
2. `simtalks/runner.py`：`build()` 展开团簇源 + 构造后 `bind_clumps`。
3. `tests/test_clump_scene.py`（新文件）：
   - schema 往返（含内置形状与 explicit 两种模板）；`json_schema()` 含 `clump_templates`；
   - 非法拒绝：未知 template 名、未知 material、linear 缺 n 等；
   - **runner 集成**：一个含 2 个哑铃团簇的 Scene，`run(return_sim=True)`，断言
     `sim.n_clumps == 2`、`report["final"]["finite"]`、团簇刚性（两 member 距离
     在若干步后仍等于模板 separation，tol 1e-5）。
4. `examples/scenes/`：加 `NN_clump_*.json`（几个团簇落在盒子里 settle，开 gravity），
   `tests/test_examples.py` 用 glob 自动发现 `examples/scenes/*.json`，**无需改 test_examples**。

## 红线
- **禁改** `simtalks/generate.py` 的 ClumpTemplate/stamp_clumps/assemble_clump_sources、
  `simtalks/sim.py`、`tests/test_clumps.py`、`tests/test_clumps_template.py`、
  `docs/provenance_register.md`。
- 不自创 schema 结构——照上面「我设计的 Scene 形状」实现。
- **EDEM 多球模板导入不在本任务**（缺真实多球 deck 验证字段名，禁止凭空猜测/编造字段）。
- 不碰 `fluid*/fields*/fem*`。示例/文档数字只准出自仓库内实跑。既有门禁须保持绿。

## 验收标准
- `python -m pytest tests/ -q` **全绿**。
- `python -c "from simtalks.schema import json_schema; assert 'clump_templates' in str(json_schema())"` 通过。
- 示例可跑：`python -c "from simtalks.runner import run_json; print(run_json(open('examples/scenes/<你的文件>.json',encoding='utf-8').read())['final'])"` 输出 `finite: true`。
- `git diff --name-only` 只含：`simtalks/schema.py`、`simtalks/runner.py`、
  `tests/test_clump_scene.py`、`examples/scenes/<新文件>.json`。出现红线文件即判失败。

## 完成动作
写完后在本文件末尾追加一行：`<!-- codex_B02 done -->`

<!-- codex_B02 done -->
