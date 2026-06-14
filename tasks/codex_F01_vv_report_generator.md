# 任务编号: codex_F01_vv_report_generator

## 目标
实现 V&V 报告生成器：读取 `tests/vv_registry.json`（案例元数据）+ pytest JSON 输出 → 生成结构化 V&V 文档（Markdown + HTML）。

## 上下文
simtalks 是一个 Agent-native 颗粒仿真框架，V&V 覆盖四层：
- **physics**: 求解器物理正确性（T0 解析验证 / T1 实验验证 / T2 性能 / T3 工业）
- **agent**: Agent 闭环能力（schema 发现 → 校验 → 运行 → 查询 → 判决）
- **mcp**: MCP 六工具的端到端可靠性
- **integration**: 跨切面（checkpoint / HDF5 I/O / 网格资产 / PSD 接线）

Registry 已建好（`tests/vv_registry.json`），格式见文件自带说明。
pytest 用 `--json-report` 插件生成 JSON（`pip install pytest-json-report`）。

## 交付物

### 1. `scripts/vv_report.py`
命令行入口，用法：
```
python scripts/vv_report.py [--registry tests/vv_registry.json] [--results .report.json] [--format md|html|both] [--output docs/vv_report]
```

逻辑：
1. 加载 registry JSON（`tests/vv_registry.json`）
2. 加载 pytest-json-report 结果（如果提供；没有则标记为 "not tested"）
3. 对每个 registry case：
   - 匹配 pytest 结果中的 test node IDs（registry `tests` 字段 → pytest `tests[].nodeid`）
   - 判定 case 状态：all pass → GREEN, any fail → RED, some skip → YELLOW, no results → GRAY
4. 生成报告

### 2. 报告结构

**第一页：通过矩阵（投资人 30 秒）**
一个表格：行 = 四层（physics / agent / mcp / integration），列 = 状态汇总（green / red / yellow / gray / not_implemented），单元格 = 计数。最右列 = 总通过率百分比。

**第二页：逐层 Case 列表**
按 layer 分组，每组按 tier 排序，每个 case 一行：
```
| ID | Tier | Title | Reference | Status | Pass Criteria |
```
Status 用文字标注：GREEN / RED / YELLOW / NOT_IMPLEMENTED。

**第三页：失败 Case 详情（仅 RED/YELLOW）**
每个失败 case：ID、title、哪些 test 失败了、pytest 的 longrepr（截取前 500 字符）。

**末尾：已知限制**
从 registry 中 `status: "not_implemented"` 的条目汇总：ID、title、notes（如有）。

### 3. HTML 版本
Markdown 版本之上加一个单文件 HTML（内嵌 CSS），通过矩阵用颜色编码（绿/红/黄/灰）。
不依赖外部 CSS/JS 框架——纯内联样式，方便直接邮件发送或嵌入 PDF。

### 4. pytest 便捷跑法
在 `scripts/vv_report.py` 中加一个 `--run-tests` flag：如果设置，先执行
`python -m pytest tests/ --json-report --json-report-file=.report.json -q`
然后读取生成的 `.report.json` 继续生成报告。

## 红线
- **不修改** `tests/` 下的任何测试文件和 `simtalks/` 下的任何源码
- **不修改** `tests/vv_registry.json`（只读取）
- **不引入重型依赖**：只用标准库 + json；HTML 模板纯 Python 字符串拼接
- pytest-json-report 是唯一的可选新依赖（且仅在 `--run-tests` 或用户自己跑 pytest 时需要）
- 报告中的数字和状态 **必须** 来自 registry + pytest 结果，不可硬编码或编造
- status 为 `"green_external"` 的 case（如 T1-1、T1-2、T3-SCREW）在矩阵中计为 GREEN 并在详情中注明 "validated externally (see notes)"

## 验收标准
1. `python scripts/vv_report.py --registry tests/vv_registry.json --format both --output docs/vv_report` 在无 pytest 结果时能运行，产出 `docs/vv_report.md` 和 `docs/vv_report.html`，通过矩阵正确反映 registry 中的状态
2. 先跑 `python -m pytest tests/test_t0.py --json-report --json-report-file=.report.json -q`，再跑 `python scripts/vv_report.py --results .report.json --format md --output docs/vv_report`，输出的 case T0-1/T0-2/T0-3 状态为 GREEN（假设测试通过）
3. `python scripts/vv_report.py --run-tests --format both --output docs/vv_report` 端到端可跑
4. HTML 文件用浏览器打开，通过矩阵有颜色编码，不依赖外部资源
5. 代码 flake8 无 E/W（忽略 E501 行长）

## 完成动作
写完后在本文件末尾追加一行: <!-- codex_F01 done -->

<!-- codex_F01 done -->
