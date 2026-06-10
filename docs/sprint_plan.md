# 13 天冲刺计划 v2（2026-06-09 → 06-22）

目标：**工程原型级 Agent-native 颗粒求解内核**。
资源：Claude（Fable 5，主力+总编排）/ Codex CLI（已登录，第二劳动力）/ AutoDL 云 GPU（今日开通）/ Rui（决策窗口）。
本文档取代 `C:\_Projects\Mac\sprint_plan_12d.md`。

## 编排架构（谁干什么）

**Claude（我）**：架构与接口设计、全部接触物理 kernel、V&V 算例实现、
Codex 任务简报撰写与成果验收、合并权（T0 门禁绿才合）、每日向 Rui 汇报。

**Codex**（经 `codex exec` 由我直接调度，按简报工作）：
- 旧代码特性清单（codex_001，知识提取）
- 公开文献验证数据整理（Kharaz 曲线、Beverloo 常数、Lube 标度律 → CSV+文档）
- 后处理分析工具（休止角测量、流率统计、能量曲线绘图）
- HDF5 I/O 层实现（按我的格式 spec）
- 网格测试资产生成（料斗/滚筒/磨机几何 STL）
- 云端自动化脚本、文档、对我 kernel 代码的对抗性 review
- **不交给 Codex**：接触物理核心 kernel（正确性风险集中地，review 成本会吃掉节省）

**Rui**：每日清一次 DECISIONS.md（15–30 分钟）；云 GPU 充值开机；其余时间不需要在场。

## 自动化机制

1. **T0 门禁**（`gates/gate_t0.ps1`）：我每次改动自跑，绿了才进 main。
2. **GPU 门禁**（`gates/gate_gpu.sh`）：ssh 到 AutoDL 实例全自动执行（环境→T0→吞吐基准），
   我从本地发起、取回数字，Rui 不参与。
3. **Codex 调度**：简报文件（`tasks/codex_NNN_*.md`）→ `codex exec` 后台运行 →
   我验收交付物 → 不合格打回重跑（简报追加缺陷说明）。
4. **决策默认先行**：可逆决策按我的默认立即执行，DECISIONS.md 留痕等追认；
   不可逆决策（⛔ 标记）阻塞等确认。
5. **夜间批次**：长时算例（T1 验证、参数扫描）安排在 Rui 睡眠时段跑云 GPU；
   Claude Code scheduled task 触发，早晨出报告。

## 日程（4 阶段 + 验收日）

### D0（6/9 今天）：基础设施 ✅启动
仓库/门禁/决策队列/Codex 首任务派发；Rui：AutoDL 开通 + 清决策队列。

### 阶段一 D1–D3（6/10–12）：接触物理完备化
- 切向接触历史（Mindlin-Deresiewicz 简化）→ T0-4（Kharaz 曲线，数据来自 codex_002）
- 滚动阻力（EPSD）→ T0-5/6；多分散粒径 + 材料对参数表
- 能量审计（T0-7/8）+ 曲线诊断（CSV/matplotlib，Codex 做绘图工具）
- D2 首次 GPU 门禁（竞争条件 + 吞吐基线）
- Codex 并行：codex_001 特性清单、codex_002 验证数据包、codex_003 能量曲线工具

### 阶段二 D4–D6（6/13–15）：几何边界与生成
- wp.Mesh 三角网格边界接触（顶点/边/面退化处理，预算 1 天纯调试）
- 规定运动（平移/旋转时间表）、注入器、体积填充、基础 PBC → T0-13/14/15
- Codex 并行：测试几何资产（料斗/滚筒 STL）、休止角测量工具（codex_004）、
  特性清单 gap 分析（新内核 vs codex_001 清单）

### 阶段三 D7–D9（6/16–18）：Bond + I/O + 状态
- BPM bond 模型 → T0-9/10（悬臂梁/三点弯）
- 结果文件格式 spec（我设计，全新）→ HDF5 读写层（Codex 按 spec 实现 codex_005）
- checkpoint/restart + 确定性（T0-16）、结构化 JSON 运行报告
- 夜间：T1-1 休止角参数扫描上云

### 阶段四 D10–D12（6/19–21）：Agent-native 层 + 验证冲刺
- Pydantic 场景 Schema（JSON Schema 导出）、MCP server 五工具
  （create_scene/run/query_state/render_snapshot/run_vv_gate）
- agent 视觉检查闭环接入门禁
- 云 GPU 验证冲刺：T1-1/2/4/5 + T2-1/5（吞吐 + 确定性双跑）
- Codex 并行：MCP 工具的集成测试、使用文档、示例场景库

### D13（6/22）：验收日
通过矩阵汇总、性能报告、已知限制清单、冲刺复盘、下阶段 backlog 排序。

## 范围外（BACKLOG.md，只进不出）
多面体、CFD-DEM、热传导、磨损、多 GPU、产品化健壮性、GUI。

## Stretch（进度超前才启用，按序）
1. 多球团簇（multi-sphere clumps） 2. 接触热传导 3. T1-3 旋转滚筒流型

## 风险与对策
| 风险 | 对策 |
|------|------|
| T1 标定计算量上浮 | 夜间云 GPU 批次消化；T1 范围可收缩到 1/2/4/5 四个 |
| 网格边角接触退化 | 预算 1 天；不够则借 stretch 时间 |
| Codex 交付质量波动 | 简报验收标准机械化；核心物理不外包 |
| Fable 试用 6/22 截止 | 每日 main 分支必须可演示；任何一天中断都有完整交付物 |
| 接触历史结构返工 | D3 决策已给默认（固定槽位 SoA），D1 实现前 Rui 终审 |
