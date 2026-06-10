# 算法溯源登记表（Provenance Register）

> 目的：所有进入新代码的非平凡算法在此登记来源，使"后续法律论证"成为
> 一次表格审计而不是代码考古。**任何借鉴旧代码的算法级吸收必须在合并前登记。**

## 借鉴分级制度（2026-06-09 Rui 确认）

| 级别 | 允许动作 | 落地要求 |
|------|---------|---------|
| L1 知识级（默认） | 从旧代码提取特性清单/参数语义/数值经验 → 规格文档 | `docs/feature_inventory.md`，不入代码 |
| L2 算法级（关键算法） | 详读旧实现 → 理解消化 → 在新代码中重新实现 | 本表登记 + 代码注释标注出处状态 |
| 红线（不变） | 禁止代码文本级翻译/复制、禁止照搬标识符与文件格式布局 | — |

## 出处状态标记

- `PUBLIC` — 算法有公开文献支持，引文随注；法律风险按既定结论视为已消除。
- `LEGACY-NO-PUBLIC-REF` — **旧代码中习得、暂未找到公开文献支持**。
  合并允许，但必须保留本表条目，后续逐条论证（找到文献→升级为 PUBLIC；
  找不到→评估替换或法律确认）。代码内对应位置加注释 `# provenance: see register #NN`。

## 登记表

| # | 算法/技巧 | 所在模块 | 状态 | 公开文献 / 备注 | 登记日 |
|---|----------|---------|------|----------------|--------|
| 1 | hash-grid 空间哈希邻居搜索 | demcore/sim.py | PUBLIC | 标准方法；Warp 内置基础设施（Apache 2.0） | 06-09 |
| 2 | 线性弹簧-阻尼 / Hertz 接触 | demcore/sim.py | PUBLIC | Cundall & Strack 1979; Johnson 1985 | 06-09 |
| 3 | Mindlin 切向历史弹簧 + 摩擦锥投影回缩 | demcore/sim.py | PUBLIC | Mindlin & Deresiewicz 1953; Cundall & Strack 1979; Luding 2008（投影做法亦见旧代码经验点#3，公开文献已覆盖） | 06-10 |
| 4 | EPSD 滚动阻力（弹簧+饱和帽） | demcore/sim.py | PUBLIC | Ai, Chen, Rotter & Ooi 2011 | 06-10 |
| 5 | 每颗粒固定槽位接触历史表（双侧独立弹簧免原子操作） | demcore/sim.py | PUBLIC | GPU DEM 通行做法（如 Govender et al. Blaze-DEM 系列公开描述）；本实现细节为独立设计 | 06-10 |

（后续条目按合并顺序追加；`LEGACY-NO-PUBLIC-REF` 条目每周汇总给 Rui。）
