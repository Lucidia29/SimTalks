# simtalks 冲刺战报 — D6（2026-06-10）

仓库：https://github.com/Lucidia29/simtalks （main, `28dd5cb`）

## 一页摘要

单日完成原计划约三天的内容：BPM bond 模型（T0-9/10）、T1-1 休止角验证
STAGE-1 GREEN（云上全自动）、声明式 Scene Schema + runner、MCP server 六工具。
门禁 **68/68**。云端批次实现完全无人值守（自动开机→部署→跑→取数→自动关机）。

## 1. BPM 平行键模型（阶段三核心物理）

- Potyondy & Cundall 2004 完整平行键：轴力/剪力/扭矩/弯矩增量更新 +
  拉伸/剪切最大应力断裂判据；断键双侧独立同步判定（反对称构造，免通信）
- bond 状态进 checkpoint（格式 v2，向后兼容 v1）
- 全局粘性阻尼（准静态松弛用，溯源注明使用边界）
- **T0-9 bonded 悬臂梁**：与离散梁闭式解吻合 **<2%**；与 Euler-Bernoulli
  连续解差 13% 被解析证实为 O(1/N) 离散化效应（双参考解都写入测试）
- **T0-10 断裂**：拉伸断裂力 vs σc·A 误差 **<3%**；过载悬臂正确在根部
  （最大弯矩处）断裂

## 2. T1-1 休止角 — STAGE-1 GREEN（首个系统级验证）

CPU 预研先抓到关键物理：**球形颗粒成堆由滚动阻力主导**
（μr=0.05 → 4° 摊平；μr=0.30 → 27° 锥堆）——与 Zhou et al. 2002 的核心结论一致。

云上正式扫描（6 工况 × 6000 球，4090D 上 5.5 分钟）：

| μs\μr | 0.05 | 0.15 | 0.30 |
|-------|------|------|------|
| 0.2 | — | — | 21.3° |
| 0.4 | 17.3° | 24.4° | 28.6° |
| 0.6 | — | 26.5° | 32.7° |

全部剖面拟合 R²≥0.986。三道门（μr 单调/μs 端点/玻璃珠量级带）全过。
定量对标 Zhou 关联式待原文系数核验（manual-check 队列）。

![T1-1](../report_t1_repose/summary.png)

## 3. Agent 层（提前进入阶段四）

**声明式 Scene Schema**（simtalks/schema.py，pydantic）
- 一个 JSON 完整描述一次仿真：材料/域/网格边界/颗粒源（显式/填充/注入）/
  bond/求解设置/输出；字段级校验错误，agent 可精确自纠
- `json_schema()` 导出 JSON Schema——agent 读它即可学会全部输入空间

**Runner**（simtalks/runner.py）：Scene → 构建 → 执行 → 机器可读报告
（能量历史、有限性检查、bond 存活、帧清单）
- **等价性验证**：纯 JSON 描述的 bonded 悬臂梁复现 T0-9 物理（<5%）——
  声明式路径与命令式路径等价

**MCP server**（simtalks/mcp_server.py，六工具）
`get_scene_schema / validate_scene / run_scene / query_state /
render_snapshot / run_vv_gate`——任意 MCP 客户端（Claude Code 等）注册后，
agent 即可全链路驱动求解器并用 V&V 门禁自检。
注册：`claude mcp add simtalks -- python -m simtalks.mcp_server`

## 4. 基础设施

- **cloud_run.py**：全自动云批次（开机→部署→跑→取数→关机），今晚 T1-1
  即由它无人值守完成
- Codex 登录失效（session terminated），codex_005（HDF5 I/O）待重派；
  Rui 跑一次 `codex login` 即恢复

## 门禁与溯源
- 本地 **68/68**；GPU 58/58（D5 代码，bond/agent 层的 GPU 回归排明早）
- 溯源 14 条，全部 PUBLIC 或独立设计
- 睡前已发起 4 视角对抗 review 工作流（bonds/GPU 安全/API/MCP 健壮性），
  确认项明早优先修复

## D7 计划
1. Review 确认项修复 + bond/agent 层 GPU 回归
2. HDF5 I/O（Codex 恢复则派单，否则我写）
3. T1-2 Beverloo 料斗流率（料斗 STL + 注入器 + 流率统计已全部就位）
4. Stretch 评估：多球团簇

## 需要 Rui
`codex login`（1 分钟，恢复 Codex 劳动力）。其余无阻塞。
