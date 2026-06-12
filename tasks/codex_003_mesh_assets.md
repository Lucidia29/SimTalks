# 任务编号: codex_003_mesh_assets

## 目标
为 D4–D6 的三角网格边界开发与 T1 验证算例生成测试几何资产（STL）+ 生成脚本 + 自检测试。

## 上下文
仓库 `C:\_Projects\Mac\demcore`（Python 包 demcore，venv 在 `.venv`）。即将实现 wp.Mesh
三角网格边界接触，需要标准测试几何。所有几何用脚本参数化生成（不要手工建模文件），
便于复现与调整尺寸。

## 交付物
1. `scripts/gen_mesh_assets.py` — 参数化生成以下 STL 到 `assets/meshes/`：
   - `flat_plate.stl` — 1m×1m 平板（两三角形），用于与解析平面墙对照验证
   - `inclined_plate.stl` — 可调倾角平板（默认 25°）
   - `hopper.stl` — 锥形料斗：圆柱仓段 + 锥段 + 底部圆孔（参数：仓径 0.3m、锥半角 30°、
     孔径 0.05m、壁厚视作零厚度 shell），轴向竖直，孔朝下
   - `drum.stl` — 旋转滚筒：水平轴圆柱壳（直径 0.24m、长 0.1m、两端封盖）
   - `chute.stl` — 折弯滑槽（两段平板成 35° 折角，带侧挡板）
   - `box_open.stl` — 开顶盒（0.4m 立方，无顶盖）
   依赖可用 `numpy` 手写三角化或引入 `trimesh`（pip 装入 .venv，记入 pyproject 的 dev 依赖）。
2. `tests/test_mesh_assets.py` — pytest：每个网格生成后断言——三角形数>0、无 NaN、
   法向一致朝向内域（或在文件头注释中明确法向约定）、包围盒尺寸符合参数、
   （若用 trimesh）watertight 状态符合各几何预期（hopper/chute 是开放壳，drum/box 封闭）。
3. STL 文件本体提交到 `assets/meshes/`。

## 红线
- 不修改 `demcore/` 包内任何现有文件。
- 不参考 `C:\_Projects\Mac\solver` 下任何内容（本任务无需求层依赖）。
- 法向约定必须在 `gen_mesh_assets.py` 模块 docstring 中写明（颗粒在内域一侧）。

## 验收标准
`.venv\Scripts\python -m pytest tests/test_mesh_assets.py -q` 全绿；
`assets/meshes/` 下 6 个 STL 存在且非空。

## 完成动作
`scripts/gen_mesh_assets.py` 模块 docstring 末尾加 `codex_003 done`。
