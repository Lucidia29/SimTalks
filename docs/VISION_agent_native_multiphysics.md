# Agent-native 多物理场仿真平台 — 愿景与架构扩展（待详谈底稿）

> 记录日期：2026-06-14。来源：Rui 与 Opus 4.6 的战略讨论 + A（本会话实建者）的 ground-truth 校正。
> 用途：晚点专门开一次详细探讨。本文件是底稿,不是定案——开放问题集中在 §5。

## 0. 落库状态更新（主会话 2026-06-14 收尾 ground truth）
> side-chat 拟稿之后、本会话已推进的事实校正（§3/§4 正文保留原稿,这里给增量）：
> - **四域可微标定现已全部上 MCP 面**（不只 §4 写的"MBD-S1"）：`fluidbed_excess_dp`(CFD-DEM)
>   + `fem_deflection`(DEM-FEM) + `dem_repose`(DEM 接触) + `mbd_sinkage`(MBD, **v0 sign**) ——
>   同一套 `compute_gradient`/`run_calibration`/`get_calibration_schema` 按 `observable.type` 分派。
> - **诚实分级**：①② 紧双盲(rel 1e-6~1e-8) · ③ sign 双盲+闭环(混沌,magnitude attenuated) ·
>   ④ v0 sign-only(kn 轴,physics+生产golden 锚,非 FD 双盲——D 平衡 marginal,最弱;magnitude/锥轴 defer)。
> - **回归基线现为 393→399 passed / 2 skipped**（2 skip=GPU-only,已在真 RTX 4090 跑过 4/4）。§3 的"393"按此更新。
> - 关键 commit：D3 双域化 `3a07592` · dem_repose `3dd79f4` · mbd_sinkage v0 `4a29775` · C GPU 确定性 `8b3d204`。
> - 结论不变,只是更强：§4 那张"哪里能用哪里不能用"的边界图,现在是**四域实测**得出的,不是三域。

## 1. 宏愿 / 定位
把 simtalks 从"以颗粒为主的 DEM 平台"重定位为"Agent-native 的多物理场仿真框架,颗粒只是其中一个域"。
涵盖域（peer，无中心）：结构(FEM)·流体(CFD)·热·颗粒(DEM)·机构(MBD)……

为什么（三个战略理由）：
1. IP 区分度：定位"DEM 平台"与 ZWDEM 重叠说不清；定位"多物理场 + Agent-native"区分度立刻拉开,中望不做。
2. 与冯老师互补非竞争：他给物理深度,你给架构 + AI 编排;"多物理场+可微+agent"是他不覆盖的维度。
3. 与职业终点同构："AI+仿真解决方案架构师"天然多物理场——平台定位 = 职业定位。

## 2. 架构现状（ground truth — 比"全是 DEM-centric"更 ready）
已支持扩展：域隔离已是原则 · coupling/ 已外化 · G-rules+wp.Tape domain-agnostic ·
**求解器已各自独立**（two_phase/FemSolid/MBD 都能独立跑,标定后端就是这么用的;"跑纯 FEM/CFD 须建空 DemSim"只对 Scene/MCP 入口层成立,对求解器层不成立）·
**已有域无关样板**：calibration.py 的 family 注册表（逆问题层已域无关,模式已验证）。
结构性债：顶层编排 + Scene 入口 DEM-centric（FieldPlugin/Coupler 挂 DEM step;run_scene→DemSim）。
→ 要动的是编排 + Scene schema,不是求解器 → 重构比"把 step loop 提出来"浅。

## 3. 目标架构：MultiPhysicsEngine（域无关编排器）
每个 domain 注册自己的 step(dt)；编排器管时间步进/sub-cycling/耦合执行顺序。
DemSim 从"平台入口"降级为"颗粒域求解器"。Scene JSON → domain-agnostic（domains{}+couplings[]+time{}+observables{}）。MCP run_scene 调 MultiPhysicsEngine。
工作量：求解器不动；PhysicsDomain 接口(~50行)+ DemSim 包成 domain + MultiPhysicsEngine(~200-300行)+ Scene schema v2 + MCP 接线。~1.5-2 天（Fable 已停用,旧"9天/Fable"框架作废）。
最大风险 = 不破坏现有 393 测 → DemSim **包装**非**拆解**,现有测试不受影响。

## 4. 可微仿真护城河（战略认知 + 事实校正）
- 商业 CAE 无通用可微：只有 Fluent/SU2 的 CFD 专用 adjoint（手工、换物理场要重推）。wp.Tape 是架构级自动微分。学术界 DiffTaichi/JAX-MD 未工程化。
- 已实现（校正 Opus 4.6 的过期判断）：四域可微标定（CFD-DEM/DEM-FEM/DEM接触/MBD-S1），含稳态 adjoint-at-convergence（case4b,双盲 rel~1e-6）——那个被认为"还没实现"的隐函数定理伴随,已做完。
- 诚实边界图（= IP 本身）：
  强：多参数(P>1)稳态标定、灵敏度谱（免费的参数可辨识性分析）、agent 编排闭环。
  弱/不工作：单参数(P=1 无优势)、长时混沌瞬态(E-14)、接触非光滑(需 window+clamp)、梯度≠全局最优、fp32 精度。
  稳态伴随绕开两大局限：不展开轨迹→内存 O(一步)不爆；平衡态无混沌。全轨迹微分(会爆的那个)刻意不走。
- 卖点 = determinism + differentiability + agent-native 组合（全球稀缺,无商业 CAE 同时具备）。
- SimTalks 品牌："我替你试过四个域,知道哪里能用哪里不能用——这是我的判断"。诚实边界图本身就是内容 + IP。

## 5. 排序 / 开放问题（详谈时定）
排序冲突：MultiPhysicsEngine 是新框架功能,与你定的"停新功能、先梳理总结"冲突。
A 建议：① 先梳理总结（逼着理清域边界=重构设计输入）② 重定位作为下一个 deliberate 阶段（FEM/CFD 一开始按域接口设计,不走 Coupler 弯路）③ 别把重构塞进当前收口窗口。
开放问题（详谈逐个定）：
- [ ] PhysicsDomain 接口契约（step/get_state/set_state/coupling 钩子签名）
- [ ] 哪些域先升 peer（FEM 已有 explicit;CFD/MBD/thermal 顺序 + 成熟度）
- [ ] Scene schema v2 迁移（向后兼容旧 DEM-centric scene?路径?）
- [ ] 编排语义（时间步进/sub-cycling/耦合执行顺序/多 domain 不同 dt）
- [ ] 与 G-line 可微标定整合（observable/coupling 在多域 schema 统一表达）
- [ ] 热域现状盘点（是否已有独立 solver）
- [ ] IP/叙事（对外定位措辞、与冯老师合作边界、与 ZWDEM 切割点）
- [ ] 资源/节奏（1.5-2 天核心重构 + 各域升 peer,排哪个窗口）
