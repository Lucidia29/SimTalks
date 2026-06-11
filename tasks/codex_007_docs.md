# 任务编号: codex_007_docs

## 目标
冲刺验收前的文档打磨：README 重写 + QUICKSTART + API 文档骨架。

## 上下文
仓库 `C:\_Projects\Mac\demcore`。现状 README 是 D0 的占位版。现有材料：
docs/sprint_plan.md、docs/report_d1..d7/、examples/README.md、
docs/vv_benchmark_cases.md、docs/result_format_spec.md、各模块 docstring。

## 交付物
1. `README.md` 重写（中文，技术名词英文）：
   - 一段定位（Agent-native 颗粒动力学内核，Python+Warp，CPU/GPU 同源）
   - 已验证能力表：T0 93 项门禁、T1 四大验证（休止角/RCP/Beverloo/柱坍塌）
     各附一行结果数字（从 reports 取）、确定性位级一致、性能基线
     （4090D 稳态 405M particle-steps/s）
   - 快速开始（装包、跑示例、跑门禁）
   - Agent-native 一节：Scene JSON → MCP 六工具 → 视觉检查闭环
     （引用 scripts/demo_agent_loop.py）
   - 仓库结构表（更新现状）
   - 诚实的"当前限制"一节（从 BACKLOG.md 提炼：PBC 无跨界接触、
     fp32、单网格边界、HM no-slip 切向在近法向入射的已知偏差等）
2. `docs/QUICKSTART.md`：10 分钟上手——venv、安装、第一个 JSON 场景、
   ParaView 看结果、MCP 注册、跑 V&V 门禁。
3. `docs/api.md`：DemSim / Scene / runner / h5io / MCP 工具的简明 API 参考
   （从 docstring 整理，不要发明不存在的接口）。

## 红线
- 不修改任何代码文件；只写 .md。
- 所有数字必须出自仓库内既有报告/测试,不得编造;不确定的写"见 docs/report_*"。
- 不提及 ZW/ZWSOFT/任何旧代码。

## 验收标准
三个文件存在且非空；README 中的命令逐条可在仓库根目录执行
（你自己验证 quickstart 的命令至少 3 条）。

## 完成动作
README.md 末尾 HTML 注释 `<!-- codex_007 done -->`。
