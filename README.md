# demcore（工作代号）

Agent-native 颗粒动力学求解内核。Python 系统层 + NVIDIA Warp 计算层（CPU/GPU 同源）。

独立实现：物理模型与验证基准全部来自公开文献（见 `docs/vv_benchmark_cases.md` 文献清单）；
功能需求对标来自需求级规格（`docs/feature_inventory.md`），不包含任何既有代码文本。

## 快速开始

```
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest tests -q        # T0 门禁
.venv\Scripts\python scripts\bench.py          # 吞吐基准（--device cuda 于 GPU 机器）
```

## 仓库结构

| 路径 | 内容 |
|------|------|
| `demcore/` | 求解内核包（Warp kernels + API） |
| `tests/` | T0 解析解门禁算例 |
| `scripts/` | 基准与工具脚本 |
| `gates/` | 本地/云 GPU 门禁脚本 |
| `tasks/` | Codex 任务简报队列 |
| `docs/` | V&V 清单、冲刺计划、规格文档 |
| `DECISIONS.md` | 决策队列（默认先行制） |
| `BACKLOG.md` | 范围外想法收集 |
