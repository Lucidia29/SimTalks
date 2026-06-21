# CURRENT_PLAN.md

## profile

`numerical`（验收与分工形态见 loop-plan/references/profiles.md）。核心:写的人(Claude)≠ 验的人(Codex 盲写/盲推 golden)。

## 当前目标

**Phase A — 用解析真值确认 SimTalks DEM 核心准不准。** 跑现有解析微基准套件 + **Codex 独立盲推审计**每条 golden reference(抓"测试全绿但物理错"),并补缺口。产出确定性结论:核心(法向接触+Tsuji 阻尼+积分+守恒+Mindlin 切向)是否正确。A 干净后才进 Phase B(另起一轮 CURRENT_PLAN)。

## 当前步骤

- 步骤 ID:`A0-baseline` — 跑 DEM-mechanical 微基准套件,记录当前红/绿。状态:pending
- 步骤 ID:`A1-map` — 把每条微基准映射到它的解析参考(什么物理 + 什么闭式/独立积分)。交付:映射表(覆盖 e²h 回弹 / 动量+角动量守恒 / Hertz 力–重叠 / 弹性能量守恒 / Cattaneo-Mindlin)。状态:pending
- 步骤 ID:`A2-codex-audit` — Codex **盲**(不看测试实现)独立重推每条 golden;能跑的写 pure-numpy 独立参考(无 Warp)对账;输出审计报告,标出任何自洽错误/可疑容差。状态:pending
- 步骤 ID:`A3-gaps` — 补 Codex/我发现的缺口:① 静态 Hertz 力–重叠加载曲线 F=(4/3)E*√R·δ^1.5;② 显式两球对心碰撞动量守恒+恢复系数(若现有未干净覆盖)。状态:pending

状态取值:pending、in_progress、gate_red、gate_green、blocked、done。

## worker / verifier 分工

- worker:**Claude**(本主循环 / opus 4.8,high)— 跑套件、写映射表、补缺口测试。
- verifier:**Codex**(`codex exec --skip-git-repo-check --sandbox read-only "..." </dev/null`,high–xhigh)— **盲**重推/独立实现每条解析参考并对账;**不执行我们的 Warp/Rocky 代码**(sandbox 挡 NVIDIA cache),只做独立推导 + pure-numpy 参考 + 审阅。worker≠verifier ✓。

## 授权

预授权(项目内非破坏):读、写、构建、测试、运行项目可执行文件、读 git 历史。
需用户明确授权:联网、安装依赖、push、merge、历史重写、删除无关文件、写出工作区。
> 备注:Codex 调用属"运行项目可执行文件"(本地,read-only sandbox),预授权内。

## 验收标准与 Gate

| ID | 验收标准 | Gate 命令 / rubric 项 | 状态 |
| --- | --- | --- | --- |
| AC-A0 | DEM-mechanical 微基准套件全绿 | `python -m pytest tests/test_t0.py tests/test_restitution.py tests/test_t0_energy.py tests/test_t0_friction.py tests/test_t0_4.py tests/test_t0_4_md.py -q` | gate_green(28 passed) |
| AC-A1 | 每个核心检查映射到一条通过的测试 + 写明其解析参考 | 映射表 | gate_green(映射完成) |
| AC-A2 | Codex 盲推/独立实现每条 golden 均对账一致、无自洽错误 | Codex 审计报告 | **gate_green — 抓到自洽错误并修复(见下),Codex 复核 3/3 PASS** |
| AC-A3 | 缺口(静态 Hertz F-δ、两球动量+恢复)已补、绿、Codex 确认 | 新测试绿 + Codex 复核 | gate_green(test_t0_hertz_static 5 项绿;恢复由修正后 test_restitution 覆盖) |

**Phase A 完成(2026-06-21,gate 全绿)**:微基准 32 passed;Codex 盲审抓出 vmax 自洽错误 → 修 `test_restitution.py`(v_out + 断言 e_eff≈e_in + for/else 分离守卫 + 改 docstring)、补 `test_t0_hertz_static.py`;② 审计结论 auto/10 BETA + Kharaz **未被污染**(均 v_out 测量);Codex 复核 3/3 PASS、10 passed。**结论:自研 DEM 核心数值准确;过去的"恢复系数误差/quirk"是我们验证侧的 vmax 测量错误,非求解器 bug。** 求解器无需改。→ 可进 Phase B。

### Phase A 核心发现(A2 盲审产出,2026-06-21)

**求解器是准的;错的是我们的验证。** Codex 盲审 + 我在自研求解器上复核(`validation/dem_micro/verify_restitution.py`):
- 核心正确:Hertz 力律(指数 1.5012)、弹性碰撞 δ_max/t_c(0.01%)、动量/能量守恒、**分离恢复系数 v_out/v_in 精确等于 e_in**(0.3→0.2995…),linear 0.7294≈解析 0.7292。
- **自洽错误**:`test_restitution.py`(及 `our_numbers.py`)把**接触期峰值速度 vmax** 当成**分离速度 v_out** 来量恢复系数。vmax>v_out(回弹后段阻尼),低 e 偏高显著(0.3→0.397)。其 `_reference_restitution` **也用 vmax** → 测试自洽通过 → 传播了一个**假的"e_eff≠e_in Hertz quirk"**(auto/10 叙事)。这正是 profile 警告的"测试全绿但物理错"。
- **修复路径**:① 改 `test_restitution.py` 量 v_out、断言 e_eff≈e_in、改 docstring;② 审计 auto/10 在 `test_t0_4` 的 BETA 重标定(0.0144→0.0064)是否基于 vmax;③ 求解器**无需改**(已验正确)。
- 次要:静态 Hertz 力小重叠(δ=1e-6)~4% = fp32 抵消,记录非 bug。

**按计划失败处置:这是 Phase A 核心产出,停下报告 Rui 定夺,不强行修。**

## 最终 Gate

```text
1) 微基准套件全绿(AC-A0 命令)。
2) Codex 审计报告:每条解析参考独立确认物理正确,无 blocking discrepancy(AC-A2)。
3) 缺口已补并绿(AC-A3)。
→ 三者皆满足 = Phase A 完成 = "核心数值准确"有独立 oracle 背书。然后停,报告 Rui,再进 Phase B。
```

## 失败处理

- 默认同类 gate 失败最多 2 轮 repair;第 3 次停并请用户决策。
- 若 Codex 审计抓出**真**物理错误(self-consistent bug):这是 Phase A 的**核心产出**(终于找到"为什么不准"),停下来报告 Rui + 定位修复路径,不强行 2 轮内修完。
