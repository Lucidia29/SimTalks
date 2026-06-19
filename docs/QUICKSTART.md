# simtalks QUICKSTART

目标：10 分钟内完成最小闭环：建环境、跑第一个 Scene JSON、看 VTP 输出、注册 MCP、跑 V&V gate。

## 1. 建 venv 并安装

在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

如只跑 CPU 示例，不需要 CUDA。Warp 会使用可用设备；Scene 里也可以显式写 `"device": "cpu"` 或 `"device": "cuda"`。

## 2. 第一个 JSON 场景

最小显式颗粒场景已经在 `examples/scenes/01_settle_box.json`：

```json
{
  "description": "Hello world: two spheres settle onto the floor of a box",
  "materials": [
    {"name": "glass", "density": 2500, "kn": 1e4, "cn": 1.0,
     "friction": 0.4, "rolling_friction": 0.1}
  ],
  "domain": {"lo": [0, 0, 0], "hi": [0.2, 0.4, 0.2], "wall_material": "glass"},
  "particles": [
    {"kind": "explicit", "material": "glass", "radius": 0.005,
     "positions": [[0.10, 0.08, 0.10], [0.10, 0.12, 0.10]]}
  ],
  "solver": {"duration": 0.5},
  "output": {"directory": "out/01_settle", "frame_interval": 0.05}
}
```

运行：

```powershell
.\.venv\Scripts\python.exe -c "from simtalks.forward import run_json; print(run_json(open('examples/scenes/01_settle_box.json', encoding='utf-8').read())['final'])"
```

输出目录：

- `out/01_settle/frame_*.vtp`：ParaView 直接打开。
- `out/01_settle/report.json`：机器可读运行报告，包含 `dt`、步数、能量历史、最终有限性检查。

## 3. 用 ParaView 看结果

打开 ParaView，选择 `File > Open`，载入 `out/01_settle/frame_0000.vtp` 或后续帧。建议先看 `Glyph` 或点渲染，检查颗粒是否落在盒底且没有 NaN、穿墙或飞散。

HDF5 示例在 `examples/scenes/03_packed_bed_h5.json`：

```powershell
.\.venv\Scripts\python.exe -c "from simtalks.forward import run_json; print(run_json(open('examples/scenes/03_packed_bed_h5.json', encoding='utf-8').read())['output_dir'])"
```

它会写 `out/03_bed/result.h5`，可用 `simtalks.io.h5io.H5Reader` 或 h5py 读取。

## 4. MCP 注册

安装 dev 依赖后，MCP server 可用 stdio 方式启动：

```powershell
claude mcp add simtalks -- .\.venv\Scripts\python.exe -m simtalks.mcp_server
```

注册后 agent 应按以下顺序调用工具：

1. `get_scene_schema`：读取 Scene JSON Schema。
2. `validate_scene`：校验 JSON，先修 schema 错误。
3. `run_scene`：执行仿真并保留最终状态。
4. `query_state`：读取 summary、energy 或 bounds。
5. `render_snapshot`：导出 PNG 做视觉检查。
6. `run_vv_gate`：跑 fast 或 full 门禁。

本地不走 MCP transport 的等价演示：

```powershell
.\.venv\Scripts\python.exe scripts\demo_agent_loop.py examples\scenes\01_settle_box.json
```

## 5. 跑 V&V 门禁

完整 gate：

```powershell
powershell -ExecutionPolicy Bypass -File .\gates\gate_t0.ps1
```

快速 MCP 子集对应 `run_vv_gate(scope="fast")`，覆盖 T0 core：

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_t0.py tests/test_t0_friction.py tests/test_t0_energy.py tests/test_bonds.py
```

当前仓库的完整测试收集数是 456 项（2026-06-19）；全量门禁全绿，历史 D7 战报见 `docs/report_d7/REPORT.md`，实时数字以 `pytest --collect-only -q` 为准。
