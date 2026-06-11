# Backlog（13 天冲刺范围外，只进不出）

## review_d6 遗留（SPRINT 级，冲刺内择机修；完整记录 docs/review_d6_findings.json）
- 接触槽位溢出单侧降级违反牛顿第三定律（极端配位数时）→ 溢出时双侧降级或计数告警
  （部分缓解 06-10：runner 按 PSD 尺寸比自动扩容 k_slots≤64，超界入 RunReport 告警；kernel 级溢出计数器仍待做）
- 网格边界单历史槽在最近点跳变（凹角）时切向弹簧错误延续 → 按 face id 分槽
- fp32 增量 bond 应力在准静态加载下被吸收（增量 < ulp）→ fp64 选项的实证依据之一
- bond 剪切/弯曲矢量只做平面投影未随 n 共旋（大转动慢漂移）→ 共旋修正
- 注入器多源停泊位重叠 + bond_particles 会键合停泊颗粒 → park 错位 + 创建时跳过 INACTIVE
- schema 校验缺口：PackedBed 区域不验 hi>lo/域内含、ExplicitParticles velocities 长度、注入可行性预检
- runner 多源初始位置重叠无检查 → 构建时重叠扫描告警
- Output.formats 'h5' 已可接 h5io（codex_005 落地）→ runner 接线
- energy() 不含 bond 弹性能（bonded 场景审计口径注明）→ 能量 kernel 加 bond PE
- frame_interval < dt 时静默无输出 → 校验告警；duration < dt/2 时 0 步"成功" → 报错
- run_vv_gate 假定源码树布局（安装包场景失效）→ 用 importlib 定位

- 粒径分布质量/体积加权基（psd.py 当前仅数量基；质量基需按 r^3 加权采样，feature_inventory §2.3）
- 完整 Mindlin-Deresiewicz 部分滑移切向模型（或 Tsuji 积分型）——修正 HM no-slip 在近法向入射对 e_t 的高估（见 provenance_register 已知限制）
- 多面体颗粒接触（GJK/EPA 路线）
- CFD-DEM（笛卡尔网格 + 显式投影 + 几何多重网格，见 docs/sprint_plan.md 战略章节）
- SPH / MPM 自由表面流
- 接触热传导（T0-11/12 已在 V&V 清单中占位）
- 磨损模型
- 多 GPU 域分解
- rerun.io / Web 遥测流可视化
- MCP server 流式状态推送
- 文档站 & 教程

## 基础设施 / 工具链（非物理特性）
- **长期：寻 CUDA dev 环境**（D 流提，2026-06-11）。本机无 CUDA，GPU 回归每次只能
  等 A 跑云实例（AutoDL），D 流 GPU bug 闭环慢（如 025f63f 那次跨设备 segfault：CPU
  本地不复现，只有云上才暴露，来回一轮 30-60 分钟 + 排队）。本地有 GPU 能即时验耦合/
  kernel 的设备路径，把"写→验"从小时级压到分钟级。参 memory: GPU segfault≈设备不匹配。
