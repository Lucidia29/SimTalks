# 任务编号: codex_005_hdf5_io

## 目标
按 `docs/result_format_spec.md` 实现 demcore 的 HDF5 结果文件写入/读取层。

## 上下文
仓库 `C:\_Projects\Mac\demcore`（包 demcore，venv `.venv`）。求解器 `demcore.sim.DemSim`
提供：`x/v/w/radius/mass/mat/flags`（wp.array，`.numpy()` 可读）、`time/nsteps`、
`energy()`、`_tab`（材料对表 dict，键见 `_TAB_KEYS`）、`box_lo/box_hi/gravity`（wp.vec3）、
`model`（int）。INACTIVE 位 = 4（flags）。参照 `scripts/bench_packed.py` 的构造用法。

## 交付物
1. `demcore/h5io.py`：
   - `H5Writer(path, sim, description="")`：创建文件，写根属性
     （format_version="0.1"、engine="demcore"、engine_version、unit_system="SI"、
     model、gravity、domain_lo/hi；created_unix 由调用方可选传入，默认 0）、
     /materials（材料对表 + wall_material）、/topology（n/radius/mass/material/
     particle_id=arange）
   - `writer.write_frame(sim)`：按 spec 追加 /frames/NNNN（position/velocity/
     angular_vel float32 + gzip-4 分块；active 掩码当存在 INACTIVE 颗粒时写入）、
     更新 /frames/times 与 steps、追加 /history 一行（time + energy() 各分量 +
     n_active）
   - `H5Reader(path)`：`info()` 根属性 dict、`n_frames`、`frame(i)` 返回 dict
     （position/velocity/angular_vel/active + time/step）、`history()` 返回 dict of
     numpy 数组、`topology()` 返回 dict
   - 数据集带 units/long_name 属性（spec 列明的）
2. `tests/test_h5io.py`（pytest）：
   - 写 3 帧小场景（n=200 沉降，可含 INACTIVE 颗粒）→ 读回：帧数、时间轴单调、
     position 与写入时 sim 状态逐位一致（float32）、active 掩码正确、
     history 行数=帧数且能量分量有限
   - 根属性完整性（format_version/unit_system/engine 存在且正确）
   - ParaView 兼容性烟测：h5py 重新打开，遍历所有数据集无异常
3. 依赖：`h5py` 加入 pyproject `[project.optional-dependencies] dev` 与运行依赖
   （dependencies），pip 装入 `.venv`。

## 红线
- **不修改** `demcore/sim.py` 与任何现有文件（pyproject 仅追加依赖行除外）。
- 文件布局/字段名/层级**严格按 spec**；spec 有歧义处在模块 docstring 列出你的
  解释（不要擅自改 spec 文件）。
- 不引用 `C:\_Projects\Mac\solver` 下任何内容。

## 验收标准
`.venv\Scripts\python -m pytest tests/test_h5io.py -q` 全绿；
`.venv\Scripts\python -m pytest tests -q` 无既有测试被破坏。

## 完成动作
`demcore/h5io.py` 模块 docstring 末尾加 `codex_005 done`。
