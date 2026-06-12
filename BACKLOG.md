# Backlog（13 天冲刺范围外，只进不出）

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
- 接触热传导（T0-11/12 已在 V&V 清单中占位）
- 磨损模型
- 多 GPU 域分解
- rerun.io / Web 遥测流可视化
- MCP server 流式状态推送
- 文档站 & 教程
