# simtalks 冲刺战报 — D7（2026-06-11）

仓库：https://github.com/Lucidia29/simtalks

## 一页摘要

Review 修复闭环（含 1 个 CRITICAL）、T1-2 Beverloo GREEN（教科书级吻合）、
T1-5 首轮诚实 RED + 分辨率研究在跑、确定性双跑位级一致、HDF5 输出全链路。
门禁 **82/82**。今天起所有云批次零人工(自动开机→跑→取数→关机,3 次会话 ~¥8)。

## 1. 对抗 Review 修复（39 项发现 → 1C+5H 全修 + 4 回归守卫）

- **CRITICAL**: bond 扭转弹簧符号反转(负刚度)——任何 3D 键合体系激发扭转即
  指数爆炸;68 项测试未覆盖该模式。修复 + 扭转振子守卫(能量有界,
  振频 vs 解析 <5%)
- HIGH×4: bond 跨周期 min-image(kernel+创建)、INACTIVE 键冻结、
  checkpoint 周期/网格入档(fmt v3)、bond 中点力臂
- 其余: 阻尼钳位/转动阻尼、MCP 委托 runner+资源上限+快照沙箱、auto_dt 计 ks、
  注入器沉降排空、SSH keepalive。20 项 SPRINT 级入 BACKLOG 待办

## 2. T1-2 Beverloo 料斗流率 — STAGE-1 GREEN ★

4 孔径 (D/d=6–10) × 8000 球,GPU 全自动:

| D (mm) | D/d | W (kg/s) | C | 料位无关性 |
|--------|-----|----------|------|------|
| 60 | 6.0 | 1.345 | 0.631 | 1.7% |
| 70 | 7.0 | 2.136 | 0.613 | 2.1% |
| 85 | 8.5 | 3.782 | 0.599 | 2.7% |
| 100 | 10.0 | 6.020 | 0.591 | 2.5% |

**标度指数 2.40(理论 2.5),C=0.59–0.63(文献经典 ≈0.58),
卸料速率与料位无关 <3%(Beverloo 标志特征)。**

![Beverloo](../report_t1_beverloo/summary.png)

## 3. T1-5 颗粒柱坍塌 — 首轮诚实 RED,分辨率研究中

单调性 ✓、终态静止 ✓,但低长径比 runout 系数 ~2.0 超出 Lube 2004 区间
[0.9,1.6]。诊断:首轮柱仅 ~6 粒径宽(Lube 实验数十粒径),离散滚散效应放大
runout;μr=0.15 亦偏滑。**分辨率研究**(30 粒径宽 + μr=0.3)已在云上,
这正是 V&V 流程的设计意图——不藏 RED,用受控变量收敛它。

## 4. T0-16 确定性 — 位级一致 ★

50 万颗粒 × 3000 步,同 seed 双跑,GPU 上 **max|dx|=max|dv|=0, bitwise=YES**。
无原子操作架构的直接回报;agent 可复现回放的地基。

## 5. 基础设施与 Codex

- HDF5 全链路:spec → h5io(codex_005)→ runner 接线(codex_006)→
  Scene.output.formats=["h5"] 即可写 result.h5
- schema 校验缺口补全(codex_006):区域包含/速度长度/注入可行性
- cloud_run 改 git HEAD 部署(并行流隔离);pydantic 入核心依赖
- Codex 两单交付均一次验收通过;门禁 75 → **82/82**

## 冲刺进度(D7/13 晚)

- T0 全绿,T1 四大验证:**3 GREEN**(repose/RCP/Beverloo)+ 1 收敛中(collapse)
- 溯源 14 条全 PUBLIC;决策 D7(HDF5 容器)经 Rui 确认入册
- 领先原计划 ~2.5 天。剩余主菜:T1-5 收敛、agent 视觉检查闭环、
  示例场景库+文档、stretch(多球团簇)、D13 验收日材料

## 需要 Rui
无。分辨率研究结果出来自动续报。
