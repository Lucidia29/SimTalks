# SimTalks — 项目状态与续作指南(STATE)

> **跨设备 / 跨 AI(含 Codex)无损接续的单一入口。**
> 读 [`README.md`](../README.md)(身份·架构·仓库结构·quickstart·已验能力) + **本文件**(当前状态·下一步·关键经验·约定)= 完整全貌,无需其他上下文。
> 本机私有补充(业务战略框架、个人画像)在 gitignored 的 `PROJECT_STATUS.md` —— **技术续作不依赖它**。
> 最后更新:2026-06-25。

---

## 1. 主线(一句话)

SimTalks = **Agent-native + 可微的多物理仿真框架**(Python + NVIDIA Warp)。
主线是**框架 + 架构**,不是某个求解器。蓝图:[`ARCHITECTURE.md`](ARCHITECTURE.md)、[`ARCHITECTURE_OUTLINE.md`](ARCHITECTURE_OUTLINE.md)、[`VISION_agent_native_multiphysics.md`](VISION_agent_native_multiphysics.md)。
moat = **任何求解器之上的 agent-native 编排 + 可微标定层**(自研原生求解器是并行长线,非身份)。
架构分层:Agent 层(MCP)→ 编排层(只面向 Geometry/Discretizer/Solver 三接口)→ Solver ABI(统一自研/外部/surrogate)→ Coupling/Fields → 可微层。**Agent/编排层代码尚未细化**(包目前按物理域组织)。

## 2. 各工作线状态

| 线 | 状态 | 备注 / 下一步 |
|---|---|---|
| **particle / DEM** | ✅ **forward 已验证** | 解析真值 + 跨码 1% + GPU 同档;可信地进可微标定 |
| **Solver ABI + 外部 adapter** | RockyDEM 已做(首个 ExternalSolver) | EDEM(EDEMpy)/ ZWDEM adapter 待做 |
| **可微层(G-line)** | 4 families 上 MCP(CFD-DEM/DEM-FEM/DEM-contact/MBD),compute_gradient/run_calibration | **下一步 demo**:标定后端 μ_r 到实验休止角 |
| **散热 CHT demo** | 能力缺口=fluid/CHT/流动拓扑优化 | 路线 A 热导拓扑→B 强制对流 CFD→C CHT 复现→D 可微优化 |
| **explicit dynamics** | 早期构思(高速冲击/侵彻显式求解器) | — |

## 3. 最近里程碑(2026-06-24/25):百万级 DEM 三码对标

- **SimTalks ↔ Rocky,111 万颗粒提筒堆积角**:**33.60° vs 34.70°(差 1.1%)**,均 R²0.999;效率 **Rocky 1.56×**(GPU,fp32,同 dt/步数/packing/卡,严格同配置)。
- 报告:[`DEM_VALIDATION_REPORT.md`](DEM_VALIDATION_REPORT.md)。复现:`validation/angle_of_repose/GPU_REPOSE.md` + `SPEC.md` + `harness.py`。
- **跨码滚阻家族矩阵已闭环(2026-06-25)**:对齐家族即一致 —— Type A(常矩):Rocky 34.70° ↔ SimTalks `rocky_a` 33.60°(差 1.1°);Type C(弹簧):Rocky 13.80° ↔ **ZWDEM 14.19°**(差 0.39°,床高均 91mm)↔ SimTalks `epsd`。**SimTalks 一套框架复现两家族**。滚阻对效率近乎无影响(Rocky A vs C <1%)。**ZWDEM Type-C 正确,但缺 Type-A 模型 + GPU 慢 Rocky 3.7×**(已确认大部分来自 **ZWDEM 默认 fp64**,而 Rocky/SimTalks 均 fp32;消费卡 fp64 算力仅 1/64——非对等比较;详见 `C:\_Projects\_ZwDEM\01_res_and_dev\ZWSim_DEM_改进待办_跨码对标发现.md`,ZWDEM 工作区,不在本仓)。
- **EDEM 第三方待跑**。需 Python 3.8 + EDEMpy(`C:\Program Files\Altair\2025\EDEM\EDEMpy\edempy-1.7.0-cp38...whl`,EDEMpy 主后处理);初态用同一 `packing.csv` 或静态 factory 放同 N=1,110,499(沉降抹平初始微观差)。效率比须 GPU-vs-GPU、同精度。
- **结论**:simtalks-particle forward 已坐实(解析真值 ✓ + 跨码沉降 1% ✓ + 跨码堆积角 1.1% ✓ + GPU 吞吐同档 1.5× ✓)。

## 4. 活跃分支与推送

- 分支 **`validation/repose-rocky-pipeline`**(已推 GitHub `Lucidia29/SimTalks`)。
- 推送需 Rui 明确授权(当前该分支已授权)。

## 5. 下一步(待定优先级)

- **A. 可微标定 demo(moat)**:把"μ_r 该取多少"从人工选定换成自动拟合到实验休止角,建立在已验 forward 上。
- **B. EDEM / ZWDEM 三方对标补全** → `results/full/{edem,zwdem}/` → `harness.py --codes simtalks rocky edem zwdem`。
- **C. 散热 CHT 线**:fluid/CHT 能力建设(长线 demo 靶)。
- **D.(暂缓)** SimTalks GPU 优化:Verlet 邻居列表(预计单项 1.5–2×,可能追平 Rocky)。

## 6. 关键技术经验(本轮,避免重复踩坑)

- **滚阻三方分类**(休止角对此敏感,床高/φ 鲁棒):**Sakaguchi 型 DCT(绝对自旋 + 力臂=颗粒半径 R)= Rocky "Type A" = EDEM "Standard" = SimTalks `rolling_model="rocky_a"`(别名 `"standard"`)**;弹簧型(相对+约化 r/2+限幅)= Rocky/EDEM "Type C" ≈ SimTalks `epsd`;原 `cdt`(Ai et al.,相对+约化)**谁都不匹配**。**μ_r 是标定量、数值不跨码移植**;跨码对比须对齐同家族。
- **Warp CPU 单线程**(无多核并行);效率只在 **GPU-vs-GPU、同精度**下比。Rocky/EDEM GPU 默认单精度;SimTalks fp32。
- **⚠️ 绝不用 Excel 打开 `packing.csv`**:>104.8 万行会被静默截断、保存即损坏(实测 ZWDEM 曾导入 1,048,574 而非 1,110,499)。数行用 `[Linq.Enumerable]::Count([System.IO.File]::ReadLines("...")) - 1`;`gen_packing.py` 确定性(seed=0),误删重生成即原文件。
- **Rocky 无头 `AddCustomInput` 大导入截断**(~14 万上限)→ 百万级走 Rocky GUI。
- 恢复系数要在**分离时刻**量(v_out/v_in),非接触期峰值(历史教训)。

## 7. 关键入口文件

| 用途 | 路径 |
|---|---|
| DEM 引擎(DEMSolver) | `simtalks/particle/engine.py`(`rolling_model`: epsd/cdt/rocky_a/standard) |
| 外部求解器(首个 ExternalSolver) | `simtalks/external/rocky.py`(RockyDEM)+ [`EXTERNAL_SOLVER.md`](EXTERNAL_SOLVER.md) |
| Solver ABI | `simtalks/core/solver.py` |
| L1 入口 | `simtalks/forward.py`(执行器)/`inverse.py`(反演)/`schema.py`/`mcp_server.py` |
| 验证战役 | `validation/angle_of_repose/`(`SPEC.md`·`run_simtalks.py`·`run_repose_compare.py`·`harness.py`·`measure.py`·`GPU_REPOSE.md`·`viz_pile.py`)、`validation/dem_micro/` |
| 架构/愿景 | `docs/ARCHITECTURE.md` · `ARCHITECTURE_OUTLINE.md` · `VISION_agent_native_multiphysics.md` |
| 过程产物 | `dev/`(`plans/` loop 计划归档 + `review/` Codex 盲审包;见 `dev/README.md`) |

## 8. 工作约定 / 红线

- **方法论**:两模型对抗 loop(当前 worker + 独立 verifier);默认工作模式见
  [`dev/plans/LOOP_WORK_MODE.md`](../dev/plans/LOOP_WORK_MODE.md)。默认 verifier =
  Antigravity / Gemini 3.1 Pro:PowerShell 输入 `agy`,再用 `/model` 选择
  `gemini 3.1 pro`;非交互可用
  `agy --model "gemini 3.1 pro" --print "<review prompt>"`。向外部模型发送源码或
  私有上下文前必须有 Rui 明确批准;不能执行时诚实记录为 blocked。全局 skills
  `loop-plan` / `loop-execute`,4 验证 profile(numerical/software/document/research)。
  计划归档 `dev/plans/`;loop 在仓库根生成的临时计划已 gitignore。
- **IP / 工程红线**:第三方(EDEM/Rocky/ZWDEM)**结果数据、打包 CSV、结果 PNG、商软技术手册一律不入 git**(`validation/**/results/` 已 gitignore);clean-room —— legacy C++ DEM 求解器与 ZWDEM 不进本仓。
- **Codex 调用**(fallback verifier):`codex exec --skip-git-repo-check --sandbox read-only "..." </dev/null`
  或多代理 workflow 子代理;仅在 Antigravity 不可用、外发未获批或需要第二意见时使用。

---
*续作:挑 §5 的 A/B/C/D 之一。任何设备/AI 读 `README.md` + 本文件即可上手;深入某线再读 §7 对应文件。*
