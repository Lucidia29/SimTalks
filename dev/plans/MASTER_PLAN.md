# MASTER_PLAN.md

## 任务 profile

`numerical` — 正确性关键、错了会沉默传播（求解器核心物理）。

## 分支目标

回答一个一直悬而未决的问题:**SimTalks 自研 DEM 求解器(`simtalks.particle.DEMSolver`)到底数值准不准?** 用**解析真值**(无跨码约定歧义)确认核心(法向接触 + 阻尼 + 积分 + 守恒 + 切向)正确;然后交付一个**简单、可大规模算力对比的 forward demo**,用框架把同一案例同时跑在自研 DEMSolver 和 `RockyDEM` 外部适配器上,做约定鲁棒的跨码正确性 + 吞吐对比。

> 背景:休止角/螺旋输送对标反复出现"明显误差",但已查明那主要是**滚阻/切向的合法模型约定差异**(Rocky Type-A vs 我们约化半径 CDT 差 ~2×,μ_r 不可跨码移植),**不是核心 bug**。所以"是否准确"必须先对**解析真值**验,而非继续跟约定敏感的商业码量比。

## 范围

范围内:

- **Phase A(先做,核心正确性)**:跑 + **独立审计** 现有解析微基准套件(`test_t0.py`/`test_restitution.py`/`test_t0_energy.py`/`test_t0_friction.py`/`test_t0_4*.py`),并补缺口(静态 Hertz 力–重叠加载曲线、显式两球对心碰撞动量+恢复)。判据 = 全绿 **且** golden reference 经独立(Codex)盲推确认物理正确。
- **Phase B(A 干净后)**:盒中自由沉降(底+周期侧、重力、单沉降相;无圆筒/提筒/STL),μ_r=0、低/零摩擦 → 法向主导、约定鲁棒。同案例跑 DEMSolver + RockyDEM,出 ① 跨码正确性(床高/堆积率/能量耗散)② 吞吐(p-steps/s、wall-clock)小 N→大 N 扩展。这就是"用框架调外部求解器做正向 demo"。

范围外:

- **与 Rocky 的滚阻/切向约定对齐**(已知合法约定差异,非 bug;不在本分支强行对齐)。
- **可微标定 demo**(Rui 明确本轮要 forward,不做标定;延后)。
- EDEM/ZWDEM 适配器、CHT/散热(后续分支)。
- 把 Rocky build 模板 spec 化(B 用现有沉降脚本即可;通用化延后)。

## 技术 / 内容方向

- A:复用现有 `test_t0_*` 微基准(已编码解析检查);**Codex 盲推**每条 golden(e²h、动量守恒、Hertz F=(4/3)E*√R·δ^1.5、弹性能量/动量守恒、Cattaneo-Mindlin),抓"自洽地错";缺口用 pure-numpy 独立参考补。
- B:`box_lo/hi` 盒壁 + `periodic` 侧(无需 STL);DEMSolver 直接跑;RockyDEM 用一个**沉降版 Rocky build 脚本**(比休止角更简单:盒+重力+颗粒输入,无提筒)。共享同一打包/同一度量。

## 风险与取舍

- **现有 golden 可能自洽地错**(测试全绿但物理错)→ 缓解:Codex **盲**重推参考(numerical profile 核心)。
- **Codex 跑不了我们的 Warp/Rocky 代码**(read-only sandbox 挡 NVIDIA cache)→ 缓解:Codex 只做**独立推导 + 写 pure-numpy 参考(它能跑)+ 审阅**,不执行我们的 GPU/Warp 测试。
- **沉降仍有约定敏感**(摩擦/切向)→ 缓解:μ_r=0、摩擦极低、用**体量度量**(床高/能量),法向主导。
- **Rocky license/headless 坑**(已驯服,见 rocky/README.md)。

## 最终验收

```text
A: pytest 的 DEM-mechanical 微基准套件全绿
   且 Codex 独立盲推确认每条解析参考物理正确(无自洽错误)、缺口已补。
B: 沉降案例在 DEMSolver 与 RockyDEM 两侧都跑通;
   体量度量(床高/堆积率/能量耗散)在容差内一致(约定鲁棒);
   吞吐表(p-steps/s、wall-clock)覆盖小 N→大 N。
```

## 修改授权记录

| 日期 | 修改 | 授权人 | 备注 |
| --- | --- | --- | --- |
| 2026-06-21 | 初始计划确认 | 用户 | Rui:先做 A,无问题再做 B;用 loop 模式让 Codex 协作 |
