# 任务编号: codex_B03_psd_basis_wiring

## 目标
把已经写好并通过 V&V 的**质量/体积基粒径分布采样**接到声明式 Scene schema 上：在
`simtalks/schema.py` 给三个 size 分布模型加 `basis` 字段，补 schema 往返/校验测试 + runner
透传测试 + 一个质量基示例场景。**纯接线 + 测试，不碰任何采样数学。**

## 上下文
simtalks 是 Python 系统层 + NVIDIA Warp kernel 的 DEM 内核，工作目录（本流 worktree）：
`C:\_Projects\SimTalks\particle`（分支 feat/particle）。运行 python 用全局解释器
（`python -m pytest ...`；Warp 1.14，CPU 可跑全部测试）。

质量基采样数学**已实现且 V&V 全绿**（`simtalks/psd.py` + `tests/test_psd_basis.py`，勿改）。
`sample_radii` 已经从分布 spec 读 `basis` 字段：`number`（默认，原行为字节不变）/`mass`/`volume`
（从 g(r)/r³ 采样，使输出的 r³ 加权分布 = spec；等密度球 volume≡mass）。provenance #16。
你只把这个已就绪的开关暴露到 Scene schema，让用户能在 JSON 里写 `basis`。

### 已就绪的行为（你接到这里，不要改它）
```python
from simtalks.psd import sample_radii
# dict 或 pydantic 模型均可；sample_radii 用 getattr(dist,"basis","number") 读取
sample_radii({"type":"lognormal","median":1e-3,"sigma_g":1.4,"basis":"mass"}, 10000, seed=0)
```
`sample_radii` 通过 `getattr(spec,"basis","number")` 读取——所以 schema 模型加了字段后**自动生效**，
**runner 无需改**（runner 已把整个 size spec 透传给 sample_radii）。

### schema 接线点（`simtalks/schema.py`）
给以下三个模型各加一个 `basis` 字段（`FixedSize` 不用加——单一半径，basis 无意义）：
- `class UniformSize`、`class NormalSize`、`class LognormalSize`
- 字段：`basis: Literal["number","mass","volume"] = Field("number", description="...")`
  - 可提取一个共用 `SizeBasis = Literal["number","mass","volume"]` 类型别名 + 共用 description 常量，
    放在三个模型之前，仿 schema.py 里既有的 `Vec3`/`PositiveFloat` 写法。
  - description 写清楚：默认 number；mass/volume 从 g(r)/r³ 采样，使 r³ 加权输出符合 spec。
- 不需要新的跨字段校验（pydantic 的 Literal 已限定取值）。

## 交付物
1. `simtalks/schema.py`：`UniformSize`/`NormalSize`/`LognormalSize` 各加 `basis` 字段（含描述）。
2. `tests/test_psd_basis_schema.py`（新文件，与数学 V&V `tests/test_psd_basis.py` 分开）：
   - **schema 往返**：构造含 `"basis":"mass"` 的 packed_bed/injector size 的 Scene →
     `model_dump()`/`model_dump_json()` → `Scene.model_validate(...)` 还原一致；
     `json_schema()` 字符串含 `"basis"`。
   - **非法拒绝**：`"basis":"weird"` 被 pydantic 拒绝。
   - **默认值**：不写 basis 时模型 `.basis == "number"`。
   - **runner 透传（关键）**：跑两个除 basis 外完全相同的 Scene（同 seed，一个
     lognormal number 基、一个 mass 基，packed_bed 或 explicit 都行），`run(scene, return_sim=True)`，
     断言两者采样到的半径数组**不同**（mass 基偏小），证明 basis 真的流到了 sample_radii。
     提示：可读 `sim.radius.numpy()`；或更稳的做法是直接断言 mass 基的平均半径 < number 基。
3. `examples/scenes/`：加 `NN_mass_basis_psd_*.json`（一个 packed_bed 或落料，size 用
   lognormal/uniform + `"basis":"mass"`），`tests/test_examples.py` 用 glob 自动发现 `*.json`，
   **无需改 test_examples**。先看 `examples/scenes/` 现有命名定编号。

## 红线
- **禁改** `simtalks/psd.py`、`tests/test_psd_basis.py`、`simtalks/sim.py`、
  `docs/provenance_register.md`、`BACKLOG.md`。
- **禁改采样数学**：g(r)/r³、接受概率 (lo/r)³、Hatch-Choate 等一律不动，你只加 schema 字段。
- 不碰 `fluid*/thermal*/coupling*/mbd*/fem*`（其他流领地）。
- 示例/文档数字只准出自仓库内实跑。既有门禁须保持绿。
- `runner.py` 若确实无需改就别改；若发现 size spec 没透传 basis，只在 build() 内最小改动，
  且不动其它逻辑。

## 验收标准
- `python -m pytest tests/ -q` **全绿**。
- `python -c "from simtalks.schema import json_schema; assert '\"basis\"' in __import__('json').dumps(json_schema())"` 通过。
- 示例可跑：`python -c "from simtalks.runner import run_json; print(run_json(open('examples/scenes/<你的文件>.json',encoding='utf-8').read())['final'])"` 输出 `finite: true`。
- `git diff --name-only` 只含：`simtalks/schema.py`、`tests/test_psd_basis_schema.py`、
  `examples/scenes/<新文件>.json`、（如确需）`simtalks/runner.py`。出现红线文件即判失败。

## 完成动作
写完后在本文件末尾追加一行：`<!-- codex_B03 done -->`

<!-- codex_B03 done -->
