# simtalks

simtalks 是一个 Agent-native 颗粒动力学内核：用声明式 Scene JSON 描述仿真，用 Python 组织系统层，用 NVIDIA Warp 执行 CPU/GPU 同源 kernel，目标是让 agent 能生成、校验、运行、检查并复现 DEM 算例。

## 已验证能力

| 能力 | 当前结果 | 来源 |
|---|---:|---|
| T0 gate | 当前 `tests/` 收集 93 项测试；最近战报为 82/82 全绿 | `pytest --collect-only -q`, `docs/report_d7/REPORT.md` |
| T1-1 休止角 | 6 工况，角度 17.28-32.74 deg，剖面拟合 R2 >= 0.986 | `docs/report_t1_repose/results.json`, `docs/report_d6/REPORT.md` |
| T1-4 RCP | 4000 球填充至 phi = 0.6425，文献带 0.63-0.65，平均干涉 0.65% | `docs/report_d5/REPORT.md` |
| T1-2 Beverloo | D/d = 6-10，W = 1.345-6.020 kg/s，C = 0.591-0.631，料位无关性 <3%，标度指数 2.40 | `docs/report_t1_beverloo/results.json`, `docs/report_d7/REPORT.md` |
| T1-5 柱坍塌 | 首轮结果 runout = 0.564, 1.182, 1.908, 2.922；终态静止且单调，但 D7 报告标为收敛中/诚实 RED | `docs/report_t1_collapse/results.json`, `docs/report_d7/REPORT.md` |
| 确定性 | 50 万颗粒 x 3000 步，同 seed GPU 双跑，max\|dx\| = max\|dv\| = 0，bitwise=YES | `docs/report_d7/REPORT.md` |
| 性能基线 | RTX 4090D，1e6 稳态密集堆积，405M particle-steps/s | `docs/report_d2/REPORT.md` |

## 快速开始

以下命令在仓库根目录执行，Windows/PowerShell 下无需 activate venv：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -c "from simtalks.runner import run_json; print(run_json(open('examples/scenes/01_settle_box.json', encoding='utf-8').read())['final'])"
.\.venv\Scripts\python.exe scripts\demo_agent_loop.py examples\scenes\01_settle_box.json
powershell -ExecutionPolicy Bypass -File .\gates\gate_t0.ps1
```

示例输出默认写入 `out/`：`frame_*.vtp` 可用 ParaView 直接打开，`report.json` 给 agent 或脚本读取；当 `output.formats` 包含 `"h5"` 时会额外写 `result.h5`。

更完整的 10 分钟流程见 [docs/QUICKSTART.md](docs/QUICKSTART.md)。

## Agent-native 闭环

simtalks 的 agent 入口不是命令行字符串拼接，而是一个可校验的 Scene JSON：

1. `simtalks.schema.json_schema()` 导出完整 JSON Schema。
2. MCP server 暴露六个工具：`get_scene_schema`、`validate_scene`、`run_scene`、`query_state`、`render_snapshot`、`run_vv_gate`。
3. agent 先读 schema，再生成 Scene JSON，先 validate，再 run，随后 query 数值状态并 render PNG 做视觉检查。
4. `scripts/demo_agent_loop.py` 在进程内复现同一流程：schema -> validate -> run -> query -> render -> verdict inputs。

MCP 注册示例：

```powershell
claude mcp add simtalks -- .\.venv\Scripts\python.exe -m simtalks.mcp_server
```

## 仓库结构

| 路径 | 内容 |
|---|---|
| `simtalks/` | 求解内核、Scene schema、runner、HDF5 I/O、MCP server、可视化辅助 |
| `examples/scenes/` | 声明式 JSON 示例场景，覆盖沉降、成堆、HDF5、bond、料斗 |
| `examples/README.md` | 示例场景说明和最短运行命令 |
| `tests/` | T0/T1/runner/HDF5/MCP/示例场景门禁测试 |
| `scripts/` | V&V、性能、云端批次、demo agent loop 和后处理脚本 |
| `gates/` | 本地/云 GPU 门禁入口 |
| `assets/meshes/` | STL 测试网格：平板、斜板、料斗、滚筒、chute、开口箱 |
| `docs/` | sprint 报告、V&V 清单、结果格式 spec、验证数据、Quickstart、API 文档 |
| `tasks/` | Codex 任务 brief |
| `BACKLOG.md` | 当前限制和冲刺范围外事项 |
| `DECISIONS.md` | 决策记录 |

## 当前限制

- PBC v1 只做位置回卷；普通接触仍没有跨周期面的 minimum-image/ghost 接触搜索，密集床跨界接触不适用。显式 bond 跨周期已做 minimum-image 修复。
- 主计算路径是 fp32；准静态 bond 增量应力可能低于 ulp 被吸收，fp64 选项仍在 backlog。
- runner v1 只支持一个 triangle mesh boundary；复杂多网格组合需要扩展。
- 当前 Hertz-Mindlin 切向模型是增量 no-slip 弹簧，近法向入射会高估 tangential restitution；D2 报告记录 θ < 9 deg 的已知偏差。
- 网格边界切向历史当前按单槽维护，凹角/最近点跳变时可能延续不该延续的切向弹簧。
- contact history 槽位溢出仍可能单侧降级；极端高配位数需要双侧降级或显式告警。
- `energy()` 当前不计 bond 弹性能；bonded 场景的能量审计口径需单独说明。
- 热传导、多面体颗粒、CFD-DEM、多 GPU 域分解等仍是 V&V 清单或 BACKLOG 项，不属于当前已实现闭环。

<!-- codex_007 done -->
