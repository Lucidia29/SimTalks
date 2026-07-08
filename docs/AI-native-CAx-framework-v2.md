# AI-native CAx Framework v2

```mermaid
flowchart TB
  U["工程用户 / 企业流程 / 系统事件"]

  subgraph L1["1. 工程场景入口"]
    A1["设计助手<br/>参数化建模 / 变更 / 出图"]
    A2["仿真助手<br/>前处理 / 求解 / 后处理"]
    A3["优化助手<br/>DOE / 参数寻优 / 多目标权衡"]
    A4["知识与流程助手<br/>规范 / 案例 / 自动化流程"]
  end

  subgraph L2["2. 任务与工程意图层"]
    B1["需求解析"]
    B2["工程意图"]
    B3["约束 / 单位 / 假设"]
    B4["风险分级与确认门槛"]
    B5["任务分解"]
  end

  subgraph L3["3. AI 编排与决策层"]
    C1["Planner / Agent 编排"]
    C2["Workflow 状态机"]
    C3["工具选择与参数生成"]
    C4["RAG / 规则 / 案例检索"]
    C5["反思 / 失败诊断"]
  end

  subgraph CORE["4. Engineering State 工程状态中枢"]
    D1["CAD 状态<br/>几何 / B-rep / 特征树 / 装配 / PMI / BOM"]
    D2["CAE 状态<br/>材料 / 载荷 / 边界 / 接触 / 网格 / 求解设置"]
    D3["结果状态<br/>场变量 / 曲线 / 报告 / 设计变量 / 版本"]
    D4["语义状态<br/>单位 / 假设 / 工程意图 / 用户操作历史"]
  end

  subgraph L5["5. 白盒执行与工具层"]
    E1["CAD 内核 / 几何引擎"]
    E2["CAE 前处理器 / 网格器"]
    E3["求解器<br/>结构 / 流体 / 热 / DEM / 多物理场"]
    E4["后处理器 / 报告器"]
    E5["优化器 / DOE / 参数管理"]
    E6["SDK / Script / CLI / MCP"]
  end

  subgraph L6["6. 验证、校核与回滚层"]
    F1["Schema / 数据完整性"]
    F2["几何有效性 / 约束一致性"]
    F3["单位 / 材料 / 边界条件校核"]
    F4["网格质量 / 求解收敛"]
    F5["基准案例误差 / 工程规则 / 安全系数"]
    F6["差异对比 / 版本回滚 / 人工确认"]
  end

  subgraph SIDE1["数据飞轮"]
    G1["用户操作日志"]
    G2["失败案例与修复记录"]
    G3["模板 / 流程 / 企业知识"]
    G4["仿真案例库 / Benchmark / 评测集"]
  end

  subgraph SIDE2["治理与可观测"]
    H1["权限 / 审计 / 脱敏"]
    H2["成本 / 时延 / 稳定性"]
    H3["质量指标<br/>建模正确率 / 收敛率 / 返工率"]
    H4["风险门控<br/>自动执行 / 人工确认 / 禁止执行"]
  end

  U --> L1 --> L2 --> L3
  L3 -->|"AI 提议：结构化 Action"| CORE
  CORE -->|"确定性调用"| L5
  L5 -->|"执行结果"| L6
  L6 -->|"通过：提交状态"| CORE
  L6 -->|"失败：诊断 / 回滚 / 重规划"| L3
  CORE -->|"状态更新 / 证据链"| L1

  CORE <--> SIDE1
  L3 <--> SIDE1
  L6 <--> SIDE1

  L2 <--> SIDE2
  L3 <--> SIDE2
  L5 <--> SIDE2
  L6 <--> SIDE2
```

## Core Thesis

AI-native CAx is not "AI controls CAx". It is a system where engineering objects, execution contracts, validation rules, and traceable state changes are structured enough for AI to propose, execute, verify, recover, and learn.

## Minimum Closed Loop

User intent -> structured engineering task -> AI proposal -> deterministic tool execution -> automatic validation -> human gate or automatic commit -> Engineering State update -> data flywheel.

