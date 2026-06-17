# 示例场景库

每个 `scenes/*.json` 都是一个完整的声明式仿真描述（schema 见
`python -c "from simtalks.schema import json_schema; import json; print(json.dumps(json_schema(), indent=1))"`）。
它们同时是：使用文档、MCP 演示输入、回归算例（tests/test_examples.py 以缩短时长跑全部场景）。

| 场景 | 演示特性 | 对应验证 |
|------|----------|----------|
| 01_settle_box | 最小可运行场景（显式颗粒 + 重力沉降） | T0-1/2 |
| 02_pour_heap | 注入器、滑动+滚动摩擦成堆 | T1-1 |
| 03_packed_bed_h5 | 体积填充（RCP）、HDF5 归档输出 | T1-4 |
| 04_bonded_beam | BPM 键合链、全局阻尼准静态 | T0-9 |
| 05_hopper_discharge | STL 网格边界（translate 摆放）、料斗卸料 | T1-2 |
| 06_psd_pour | 粒径分布（对数正态注入器、多分散流） | tests/test_psd.py |

## 运行方式

命令行（仓库根目录）：
```
python -c "import json; from simtalks.forward import run_json; \
print(run_json(open('examples/scenes/02_pour_heap.json').read())['final'])"
```

MCP（注册后由任意 agent 驱动）：
```
claude mcp add simtalks -- python -m simtalks.mcp_server
# agent 调用: get_scene_schema -> validate_scene -> run_scene -> render_snapshot
```

输出：`out/<scene>/frame_*.vtp`（ParaView 直读）、`report.json`、
（formats 含 "h5" 时）`result.h5`。
