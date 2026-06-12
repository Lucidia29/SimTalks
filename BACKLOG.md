# Backlog（13 天冲刺范围外，只进不出）

## review_factory 遗留（Factory 合并 16da34a 对抗 review，2026-06-11；25 项 21 确认，1 blocker 已修）
> A 流合并把关 5 维对抗 review。**归属 B 流**（generate/schema/sim/runner/tests/h5io 均 B 领地），B 择机清理。

**已在合并中随手修复（A，merge 16da34a）——B 勿重复**：
- runner.py 静默截断 blocker（I-4）：去 5% 相对门 → `_is_shortfall()`
- runner.py 窗长 float 噪声时 `residual/demanded` 除近零 → 假阳告警（除法已删，连带修复）
- runner.py mass 模式 idle 阈用 MAX 颗粒质量 → 多分散真缺料假阴（改 min，连带修复）

**B 流 — HIGH（真缺陷/真覆盖缺口，优先清）**：
- schema.py：`direction` 零/退化向量未校验 → NaN 污染整轮，却过 schema
- test_factory.py：commit #1 修复项（spawn 清 REMOVED）**未被钉死**——变异后全测试仍过（B "已变异测试"主张证伪）
- test_factory.py：多分散 mass_rate 精确性无断言（唯一测试受吞吐限制 + 20% 带宽）
- test_factory.py：无多源隔离测试——源 A 收编源 B 颗粒的路径无守卫

**B 流 — MEDIUM**：
- generate.py：`_recycle_pool` 仅在 pool 全空才触发 → 低速率/深池时回收饥饿、突发式，削平"稳态输送"承诺（非泄漏，确定性完好）
- generate.py：drained-pool 稳态下 `_recycle_pool` 每步强制 device→host flags 拷贝（特性主用例热路径，性能）
- runner.py：start_time==run-end 边界，"never opened"告警可能与实际注入矛盾
- schema.py：disk-in-domain 检查 direction/open_faces 盲 → 未达其防 churn 本意
- schema.py：`recycle=True` + 全实心域被接受 → recycle 永不触发，静默 no-op
- test_factory.py：稳态回收近 smoke 测（bounded-count 断言重言式，无吞吐守恒）；window-close 后未断言注入已停

**B 流 — LOW**：
- generate.py：构造器默认 pool 扫描把所有 INACTIVE 收为 _owned（runner 每次按源切片覆写，生产路径安全，仅误用）
- sim.py：`removed_count()` 混淆首次出域与回收颗粒再出域 → recycle 工厂 removed 遥测歧义
- sim.py：integrate kernel 再停泊覆写按源停泊错位 → 各源回收颗粒塌到 source-0 的 y 线（停泊位，不影响物理）
- h5io.py：HDF5 帧嵌入停泊/回收 ghost，仅可选 `active` mask 排除 → 忽略 mask 的下游见 ghost 云增长
- schema.py：injector-only + bonds 过 schema 但运行时崩（"no bonds created"）
- 文档：commit 称 14 测实为 12；BACKLOG schema-gap "注入可行性预检"子项仍开

## review_d6 遗留（SPRINT 级，冲刺内择机修；完整记录 docs/review_d6_findings.json）
- 接触槽位溢出单侧降级违反牛顿第三定律（极端配位数时）→ 溢出时双侧降级**或计数告警**
  → 06-11（B 流）取「计数告警」路（项目「无静默截断」原则）：kernel 级溢出计数器
  `sim.slot_overflow_count()` + `RunReport.slot_overflow` + 显式 warning（test_slot_overflow.py）。
  **仍待做**：真正的双侧对称降级。试过 in-kernel 双侧（pair 用历史 ⟺ 双方行都持有该对），
  但该 cross-read 顺序依赖（CPU 串行时成桥步先处理者读不到对方 claim → 两侧不对称），
  反而破坏非溢出常规场景的动量守恒（test_t0_8 回归）。无竞态版需相位拆分
  （claim pass + barrier + read-only force pass），代价接触搜索翻倍，对罕见 corner case
  （k_slots 已自动扩到 ≤64）当前不值 → 高配位准静态算例需要时再做。
  现状：单侧降级（牛顿第三定律在极端配位有小违反），但**不再静默**，可经 report 看见并提示扩 k_slots。
- 网格边界单历史槽在最近点跳变（凹角）时切向弹簧错误延续 → 按 face id 分槽
- fp32 增量 bond 应力在准静态加载下被吸收（增量 < ulp）→ fp64 选项的实证依据之一
- ~~bond 剪切/弯曲矢量只做平面投影未随 n 共旋（大转动慢漂移）→ 共旋修正~~
  → 已修复 06-11（B 流）：bond_forces 对存储的剪切力/弯曲矩先按增量旋转
  θ=cross(n,v_cen)/dist·dt + n·(w_mean·n)·dt 共旋，再投影+增量。关键是 n·(w_mean·n)
  扭转项——旧的纯平面投影对绕 n 的扭转完全无作用（剪切矢量已在平面内，投影不改它）；
  轴倾转那部分投影本来就近似对了（仅 O(ωdt)）。θ 在 i↔j 互换下不变，保持反对称。
  V&V（test_bond_corotation.py，已确认关掉共旋即失败）：x-bond 扭 90° 把 y-剪切搬到 +z；
  弯曲矩同理；自由对动量守恒（反对称）。provenance #13 BPM 共旋更新。
- ~~注入器多源停泊位重叠 + bond_particles 会键合停泊颗粒~~ → 已修复 06-10（B 流 factory v1：runner 按源错位停泊锚点；bond_particles 自动扫描跳过 INACTIVE）
- schema 校验缺口：PackedBed 区域不验 hi>lo/域内含、ExplicitParticles velocities 长度、注入可行性预检
- runner 多源初始位置重叠无检查 → 构建时重叠扫描告警
- Output.formats 'h5' 已可接 h5io（codex_005 落地）→ runner 接线
- ~~energy() 不含 bond 弹性能（bonded 场景审计口径注明）→ 能量 kernel 加 bond PE~~
  → 已修 06-11（B 流，provenance #21）：energy() 补全 pe_bond（½F²/k 精确）+ pe_capillary
  （保守势精确）+ MD 切向 PE（no-slip 极限精确，部分滑移近似，诚实标注）。只动诊断路径，
  前向力零改动。V&V test_energy_audit.py 8 项独立解析锚 + 守恒。
- frame_interval < dt 时静默无输出 → 校验告警；duration < dt/2 时 0 步"成功" → 报错
- run_vv_gate 假定源码树布局（安装包场景失效）→ 用 importlib 定位

- 液桥力 v1 → v2 遗留（简化 Willett，provenance #19）：①成桥-断裂滞回（当前无状态 pendular：每对 S_c 内近邻即视为已成桥；应改为接触时成桥、S_c 处断裂、断后液体再分配，需 per-pair wet 状态入槽位）；②颗粒-壁/网格毛细（当前仅 particle-particle）；③energy() 加毛细势能 PE=∫F dS（与 bond PE 同口径）；④per-material-pair 液桥参数（当前单一全局液体）；⑤经典 Willett（lnF* 多项式，含 θ/V 全耦合）作为高精度选项
- ~~粒径分布质量/体积加权基（psd.py 当前仅数量基；质量基需按 r^3 加权采样，feature_inventory §2.3）~~
  → 已修复 06-11（B 流）：psd.sample_radii 读分布 spec 的 `basis`(number/mass/volume)；
  mass/volume 基从 g(r)/r³ 采样（接受概率 (lo/r)³），使输出的 r³ 加权分布 = spec；
  等密度球 volume≡mass。过宽 spec 拒绝接受率 starve 时响亮失败。数量基路径字节不变。
  V&V（test_psd_basis.py，dict-level，已确认数量基质量加权 KS=0.38 vs 质量基 0.002）。provenance #16。
  schema `basis` 字段接线（UniformSize/NormalSize/LognormalSize）+ 往返/示例 = codex_B03。
- ~~完整 Mindlin-Deresiewicz 部分滑移切向模型（或 Tsuji 积分型）——修正 HM no-slip 在近法向入射对 e_t 的高估~~
  → 已实现 06-11（B 流）：`model="hertz_md"`（TR1988 增量形态，provenance #20）。近法向误差修掉
  62-72%，θ≥9° RMS 0.017。v2 遗留：①嵌套转折点栈（多级 Masing 环）；②分布式微滑（Maw 级,
  修余下 ~+0.08）；③MD 切向 PE 入 energy()；④schema/runner 接线 = codex_B04（含 stable_timestep
  hertz_md 分支 runner 接线）
- 多面体颗粒接触（GJK/EPA 路线）
- CFD-DEM（笛卡尔网格 + 显式投影 + 几何多重网格，见 docs/sprint_plan.md 战略章节）
- SPH / MPM 自由表面流
- ~~接触热传导~~（T0-11/12 绿，fields_thermal.py，[C] 流）；后续增量：
  墙/网格热边界（Dirichlet/Neumann/Cauchy）、力反算接触半径（a³=3FR_eff/4E*，
  降刚度跑法下几何 a=√(R_eff·δ) 高估热导）、Feng 完整管网粒内热阻（高 Bi/大接触斑
  时才需要）、摩擦生热、气相导热/辐射、FieldPlugin 钩子接入（等 A 流）
- 磨损模型
- 多 GPU 域分解
- rerun.io / Web 遥测流可视化
- MCP server 流式状态推送
- 文档站 & 教程

## DemSim diff 模式就绪（E 流实证守则的核心代码侧待办，非前向 bug）
> 前向均正确;仅 autodiff 伴随路径需改。建 DemSim diff 模式时按 docs/diff_feasibility.md 守则改：
- **E-12（G-6）**：切向弹簧/滚阻的 `−ft/kt` 除法重构（sim.py:181/198）→ 分离接触瞬间伴随爆炸
  （E 实测梯度 −80 vs 真值 +0.96）。改乘法等价形式。**diff 模式头号代码改动**。
- E-1/E-2（G-3）：x/v/w 与接触历史 ξ_t/θ_r 原地 RMW → diff 模式双缓冲（读行 s 写 s+1）。
- E-4：grid/BVH 每步原地重建 → diff 窗口内冻结或快照。
- E-13（G-7）：√δ 起止伴随尖峰 → 1e-3·R 地板。E-8/G-5：diff 模式 fp64 选项。

## 基础设施 / 工具链（非物理特性）
- **长期：寻 CUDA dev 环境**（D 流提，2026-06-11）。本机无 CUDA，GPU 回归每次只能
  等 A 跑云实例（AutoDL），D 流 GPU bug 闭环慢（如 025f63f 那次跨设备 segfault：CPU
  本地不复现，只有云上才暴露，来回一轮 30-60 分钟 + 排队）。本地有 GPU 能即时验耦合/
  kernel 的设备路径，把"写→验"从小时级压到分钟级。参 memory: GPU segfault≈设备不匹配。
- **showcase 共用提醒：DemSim 箱面默认全开放**（D 流提，2026-06-12，做案例 3 踩到）。
  `open_faces=None` → OPEN_ALL（EDEM outflow 语义：出域即删），需要容器的场景必须显式
  `open_faces=WALLS_ALL`，否则"床"静默漏光、零接触零报错（pack_box 内部自己传了闭箱，
  所以 pack 正常、settle 蒸发，症状诡异）。案例 1/2/4 组装时检查一遍。另一坑同源：
  pack_box 在小箱可能 jam 在 target_radius 之下，下游 sim 必须用它**返回的实际半径**
  建（用名义半径会注入巨量重叠 → 爆炸）。
- **同进程串建多个 DemSim+MbdSystem 台架一次静默死亡**（D 流，2026-06-12，案例 3
  `all --quick`：statics 3 台架跑完 → sweep 第 1 台架中途进程无声退出，无 traceback；
  单相重跑（sweep-only，3 台架）干净复跑通过，未再复现。疑 warp CPU 跨实例累积
  （mesh/BVH 终结器？），未根因。规避：长 campaign 分相子进程隔离（case3_wheel.py
  本就支持分相调用）。若其他流多台架串跑也撞到，升优先级查 warp 实例生命周期。
