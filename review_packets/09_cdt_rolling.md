# Review Packet ⑨ — CDT rolling-resistance model (reference-code parity)

> 交互式开发(非自主队),分支 `auto/09-cdt-rolling`。**状态:实现完成 + EPSD 回归通过;模型对标验证待 GPU 实跑(人工)。**

## 做了什么

给 DemSim 加了第二种滚动阻力模型 **CDT(constant directional torque)**,与既有 **EPSD**(spring + saturation)并列、运行时可选。CDT 对标商业 DEM 的 "standard rolling friction":恒定力矩 `M = -μr·r_eff·|Fn|·ω̂_roll`,无弹簧。

动因:在一个螺旋输送对标算例上,ST(EPSD)与某参考 DEM 代码(其默认滚动模型为 CDT)在 bulk 输送量上有系统性差异;为做同模型公平对标,需要 ST 能切到 CDT。

## 改动

- `simtalks/sim.py`:
  - 新增常量 `ROLL_EPSD=0` / `ROLL_CDT=1`。
  - `contact_response` 增 `rolling_model` 参数;滚动块改为 `if CDT: 恒定力矩 elif EPSD: <原弹簧代码逐字未改>`(`if`→`elif`,保证 EPSD bitwise)。
  - `compute_forces` kernel 透传 `rolling_model` 至 3 个调用点(颗粒/墙/网格)。
  - `DemSim(rolling_model="epsd"|"cdt")`,默认 `epsd`。
  - 能量函数**不动**:CDT 不写滚动弹簧形变 `th`(留 0)→ 滚动 PE 自动为 0(物理正确,CDT 无弹性储能)。
- `scripts/case_screw_conveyor.py`:`--rolling {epsd,cdt}`,透传至 `build()`。

## Gate 证据

| gate | 结果 |
|---|---|
| **EPSD bitwise 回归**(锚) | 滚动/能量/网格/runner/clumps 子集 **25 passed**(212s);全量 pytest 后台运行中(待补) |
| **CDT 编译 + 运行** | 两模型各建 DemSim 跑 50 步,能量有限、`rolling_model` int 正确(0/1) |
| **模型开关 live** | 抖动柱体塌落:EPSD 与 CDT 产出**不同**结果(开关确实改变物理) |

## ⚠️ 诚实的局限(CPU 机理自检未能定向)

CPU 柱体塌落探针**测不出 EPSD/CDT 的预期定向差异**:
- mu_r=0.1:EPSD repose 4.8° vs CDT 4.6°(方向对但 ~0.2°,噪声级)。
- mu_r=0.5:EPSD 6.9° vs CDT 7.5°(方向反、仍 <1°)。
- 根因:**持续滚动时两模型趋同**(EPSD 弹簧饱和力矩 = CDT 恒定力矩 = `μr·r·Fn`);差异只在静态/启停/反向区。柱体塌落是**惯性主导 runout**,恰是该效应最弱的探针。

**推论(重要)**:既然持续剪切下两模型趋同,参考对标里的 bulk 差异**未必全由滚动模型造成**(可能含切向/阻尼因素)。**唯有 GPU 螺杆同模型实跑能经验性回答**。

## 人工校验清单(给 Rui)

- [ ] GPU 螺杆 `--rolling cdt` 实跑,与参考代码同口径对 bulk 输送量:CDT 是否把差异显著拉近?
- [ ] 若 CDT 仍差很远 → 存在第二因素(切向 MD / 阻尼映射),继续 profile。
- [ ] (可选)是否要把 `rolling_model` 暴露进 Scene schema + `runner.build`(目前仅 DemSim API + 螺杆脚本可选)。
- [ ] CDT 物理合理性:静态堆是否过度坍塌(CDT 无静态滚动锁,理论上比 EPSD 易坍)。
