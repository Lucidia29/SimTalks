# simtalks 冲刺战报 — D5（2026-06-10）

仓库：https://github.com/Lucidia29/simtalks

## 一页摘要

D5 完成颗粒生成与域边界三件套：体积填充（T1-4 RCP 验证通过）、流率控制注入器
（active 掩码架构）、基础周期边界（T0-15）。门禁 58/58。
基础设施里程碑：**AutoDL 全自主管理打通**——实名认证后我可经 API 自主
create/power_on/power_off/release Pro 实例并取 SSH 凭据，GPU 验证全程无人值守。

## 新增能力

**体积填充**（simtalks.generate.pack_box）
- 半径生长法（Lubachevsky-Stillinger / He-Ekere-Cai 方法族）：随机播种 → 生长 +
  DEM 松弛 → 接触咬合后自适应减速生长 → 停在干涉容差内的堵塞点
- **T1-4 验证**：4000 球填充至 phi = 0.6425（文献 RCP 带 0.63–0.65），干涉 0.65%
- 另含 packing_fraction 度量工具 + 简单立方晶格解析自检（π/6，<0.1%）

**注入器**（simtalks.generate.DiskInjector + active 掩码）
- 固定 n + INACTIVE 位掩码架构（落实 result_format_spec 的"方案 A"）：
  未激活颗粒停泊域外，不参与接触/积分/能量，注入即激活
- 圆盘面源、流率控制（particles/s）、**出生无重叠由几何保证**：
  批内点阵间距 ≥ 2.2r，批间间隔 ≥ 点距/速度（上一批让出生面后才发下一批）
- 4 个测试：惰性颗粒零影响（含重叠停泊的极端情形）/流率精度 ±15%（批量化）/
  流注最小间距 >1.9R 全程保持/端到端沉降成堆

![注入器端到端](inject_final.png)

**基础周期边界**（T0-15，v1 限定范围）
- 周期轴不放盒壁 + 位置越界回卷；单球穿越边界动量/能量逐位不变（×2 测试）
- **诚实声明**：v1 不含跨边界接触（邻居搜索未做 minimum-image/ghost），
  适用稀疏流穿越场景；密集床跨边界已列 BACKLOG，溯源登记 #12 注明

## 门禁与基础设施
- 本地 **58/58 全绿**（D4 的 54 + T1-4 ×2 + T0-15 ×2，注入器 4 个并入计数修正）
- GPU 门禁在云上运行中（写报告时），结果以 commit 记录为准
- **AutoDL 自主管理**：scripts/autodl_power.py 全链路验证
  （create → snapshot 取 SSH → 部署 → 门禁 → power_off）；
  Pro 实例 pro-7810da586e4d（4090D，¥1.88/h）
- Codex 调度规范固化进 BRIEF_TEMPLATE（gpt-5.5 xhigh + `< NUL` 关 stdin）

## 溯源
- #10 半径生长填充法（PUBLIC：Lubachevsky-Stillinger 1990; He et al. 1999）
- #11 注入器批次间隔无重叠出生（独立设计，几何论证内嵌 docstring）
- #12 PBC wrap-only 限定（独立设计 + 限制声明）
- 累计 12 条，全部 PUBLIC 或独立设计，无 LEGACY-NO-PUBLIC-REF

## 冲刺进度（D5/13 结束）
原计划 D4–D6 三天的"几何边界与生成"阶段，**两天完成**（网格边界 D4 + 生成/PBC D5），
比计划提前一天进入 D7 阶段（bond 模型 + HDF5 I/O + agent 层）。

## D6 计划（进入阶段三）
1. BPM bond 模型（Potyondy & Cundall 2004）：bond 刚度/强度/断裂 → T0-9/10
   （bonded 悬臂梁 vs Euler-Bernoulli、三点弯断裂自洽）
2. HDF5 结果格式实现派给 Codex（spec 已就绪：docs/result_format_spec.md）
3. 夜间云上跑 T1-1 休止角参数扫描（首个长时验证算例）

## 需要 Rui
无阻塞决策。余额 ¥197 起步，今日消耗约 ¥10–15，按当前节奏足够撑完冲刺。
