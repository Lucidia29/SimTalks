# Session B Status — 颗粒功能扩展
updated: 2026-06-11

## 当前任务
**DEM 接触标定 S1-prep（MULTIPHYSICS_OVERNIGHT §流B）全链路完成**：前向+叶子+观测 4b937b3 +
Codex 系综 FD 金标准 9c229b4（验收过，符号 +,+,− 物理）。已同步 main。
**全量门禁 384 passed / 2 skipped, exit 0，零回归 → 合并就绪，报 A。**
（B 流 dem_diff 与 sim.py/calibration.py 解耦，可独立合；E 接伴随，A 接 G-line family。）

### S1-prep 交付（demcore/dem_diff.py，镜像 solid/fem_diff.py，不碰 sim.py/calibration.py）
- **参数叶子** theta=(mu_s,mu_r,e) 单一 wp.array（requires_grad 可置）**in-kernel 读**，
  beta(e) in-kernel 推导（泛化 case4a：原单 mu_r 叶子 + 硬编码 beta=0.4）。复用 PoC-2 验证
  kernel 物理（Hertz+Mindlin+EPSD 滚阻、双缓冲 s+1、√δ 地板、soft cap）；step()/params 暴露给 E。
- **观测 + 诚实发现（关键）**：提供休止角/配位数 Z/packing φ 三观测。规格要"鲁棒定义"
  观测（Z/φ）优于"敏感"休止角——实建发现**更深真相**：单配置颗粒堆对 theta **混沌**（E-14
  敏感依赖）→ Z/φ 因 theta-信号弱，单配置 FD 梯度=微结构噪声（连符号都翻）；休止角"敏感"
  恰因 theta-信号强，固定 moment-cone 估计器 + **多 seed 系综平均**（消混沌）后 FD 符号稳定物理。
  → 干净的逐轨迹梯度=autodiff 伴随（E 的活）；FD 金标准必须系综化（dem_forward_ensemble）。
- **gate（tests/test_dem_diff.py，5 测）**：前向双跑 bitwise；theta 叶子是 requires_grad
  wp.array 且流入观测；休止角物理；**系综 FD 灵敏度谱符号正确**（∂α/∂μ_s>0、∂α/∂μ_r>0、
  ∂α/∂e<0；幅值随操作点变，case4a 的 μ_r≈4-5×μ_s 在 μ_r-主导基点成立，本基点 e 主导）。
- **Codex Bdiff01**：双盲系综中心 FD 金标准（多步长一致 + golden JSON），黑盒调 dem_forward_ensemble。

### 给 E / A（接力点）
- **E（伴随 S2）**：wrap step()，沿 dissipative-window（混沌前缀 detach + 耗散窗微分）+
  given-pair-set（_PairTable 段内冻结）套路，theta-VJP 经 params 叶子。FD 金标准 = codex_Bdiff01 对照。
- **A（G-line family）**：calibration.py 加接触标定 observable family（repose/coordination/packing
  + param targets mu_s/mu_r/e + DEM Scene 块），registry 扩展，仿 fluidbed family。

## 已完成
- 粒径分布 psd.py 四分布 + pack_poly + 全接线 (已合入 main e1a6cd4)
- Factory 持续生成: mass_rate / [start,end] 调度窗 / own-source 出域回收 REMOVED 位 (be1b6fb)
- 门禁 142/142；两轮对抗 review 17 项全修
- 06-11 目录清理(__pycache__/.pytest_cache 等构建产物)
- 06-11 Codex 说明刷新: CODEX_DOCTRINE.md + BRIEF_TEMPLATE.md + SESSION_B_particle.md (25b03c7)
  路径改 worktree 拆分后真实绝对路径(B=C:\_Projects\SimTalks\particle)+ 补 worktree 映射表
  + B↔Codex 真实分工表(切口=正确性风险归我/机械管道归 Codex)
- **06-11 P2 液桥力 (simplified Willett, afae60f)**：
  - kernel: compute_forces 加毛细分支(吸引法向力，接触内外作用至断裂距离)，
    neighbour search 仅启用时扩程，history-free 不占接触槽位
  - DemSim API: liquid_bridge={surface_tension,volume,contact_angle}；checkpoint fmt5 持久化
  - 物理: F*=cosθ/(1+2.1S⁺+10S⁺²), R=2rᵢrⱼ/(rᵢ+rⱼ), S_c=(1+θ/2)(V*^⅓+V*^⅔/10)R
    溯源 Willett 2000 + Lian 1993，两独立公开源交叉核对 (provenance #19)
  - V&V 11 项全绿: 接触极限力 2πRγcosθ(fp32 精度)/断裂 cutoff/单调/cosθ 标度/
    不等径有效半径/动态承载力/checkpoint 往返/默认关闭
  - v1 限制(BACKLOG): 无成桥-断裂滞回(pendular 正则)/仅 pp/energy() 不含毛细 PE/单一全局液体
- **06-11 P2 液桥 schema/runner 接线 (Codex codex_B01, 验收通过, 1e59f60)**：
  - schema LiquidBridge 模型(γ/V/θ∈[0,π/2)) + Scene.liquid_bridge；runner 透传 DemSim
  - tests/test_liquid_bridge_wiring.py: schema 往返 + 5 边界拒绝 + runner 透传 +
    54 点参数扫掠(2V×3θ×3 半径比×3 间隔)对解析 Willett rel 2e-4
  - examples/scenes/07_wet_bridge_pairs.json (test_examples glob 自动纳入)
  - Codex 验收: 红线全守(sim.py/V&V/公式/provenance 未碰), 我跑全量门禁确认
  - **全量门禁 177 passed, 1 skipped(既有 mcp SDK 可选依赖), exit 0, 零回归**
- **06-11 P2 多球团簇模板库核心 (60dbae8)**：
  - generate.py: ClumpTemplate(COM 居中 + 工厂 dumbbell/linear/triangle/tetrahedron)、
    stamp_clumps(四元数 x,y,z,w 盖章，identity/explicit/random-Shoemake 姿态)、
    assemble_clump_sources(跨源全局 clump_id 会计)
  - 建在已 V&V 的团簇刚体动力学(test_clumps.py)之上，零新物理
  - V&V 9 项全绿: 哑铃解析惯量/惯量特征值+成员距离旋转不变(真旋转验证)/COM 落位/
    全局 id 偏移/工厂边长/端到端动量守恒
  - **全量门禁 186 passed, 1 skipped, exit 0, 零回归**
- **06-11 P2 团簇 schema/runner 接线 (Codex codex_B02, 验收通过, 95876c8)**：
  - schema: ClumpTemplateSpec 判别式 union(内置 4 形状 + explicit) + kind="clump" 源
    + Scene.clump_templates + 引用/逐形状校验
  - runner: 固定 n 展开 clump 源(stamp+assemble) + set_state 后 bind_clumps；
    injector 停泊基准移到 clump member 之后
  - tests/test_clump_scene.py: schema 往返 + 3 类非法拒绝 + runner 集成(2 哑铃刚性)
  - examples/scenes/08_clump_settle_box.json(3 随机姿态哑铃落盒，glob 自动纳入)
  - Codex 验收: 红线全守(generate/sim/V&V/公式未碰)，我跑全量门禁确认
  - **全量门禁 191 passed, 1 skipped, exit 0, 零回归**
  - EDEM 多球导入推迟: 缺真实多球 deck 验字段名(案例数据不进 git，F 流供给时再做)
- **06-11 BACKLOG review_d6 SPRINT 级清理（三项）**：
  - 槽位溢出可见化(f647d37)：kernel 计数器 + report 告警(无静默截断)；双侧对称需相位
    拆分，试过 in-kernel 双侧但顺序依赖破坏常规场景(test_t0_8)，撤回，取「计数告警」路
  - bond 剪切/弯曲共旋(dcdaade)：θ=cross(n,v_cen)/dist+n·(w_mean·n) 共旋，修正旧投影法
    漏掉的绕 n 扭转；扭转测试确认关掉共旋即失败
  - **质量基 PSD 数学层(d267cb6, provenance #16)**：psd.sample_radii 读分布 spec 的
    basis(number/mass/volume)；mass/volume 从 g(r)/r³ 采样(接受 (lo/r)³)，r³ 加权输出=spec；
    等密度 volume≡mass；过宽 spec 响亮失败；数量基字节不变。V&V test_psd_basis.py(dict-level)：
    质量加权 KS 0.002 vs 数量基 0.38(判别力已验)。**全量门禁 204 passed, 1 skipped, exit 0**。
    schema basis 字段接线派 Codex codex_B03。
  - **质量基 PSD schema 接线 (Codex codex_B03, 验收通过, b03debf)**：
    schema SizeBasis + UniformSize/NormalSize/LognormalSize 加 basis 字段；
    tests/test_psd_basis_schema.py(往返 + 非法拒绝 + 默认 number + **runner 透传**：
    两 injector 场景仅 basis 不同→mass 采样半径均值更小，证 basis 流到 sample_radii)；
    examples/scenes/09_mass_basis_psd_pour.json；runner 无需改(已透传 spec)。
    Codex 验收：红线全守(psd.py/V&V/sim.py/runner/provenance/BACKLOG 未碰)，我跑全量门禁确认。
    **全量门禁 210 passed, 1 skipped, exit 0, 零回归**。

## 合并状态（核实 06-12）
- **feat/particle 全部已合 main**（main tip 4cec9a3 [A] showcase；`main..feat/particle` 空）。
  B 历史全链路在 main：粒径分布/Factory/液桥/团簇/槽位告警/bond 共旋/质量基/**hertz_md/energy 审计**。
- 已合入 main：液桥/Factory/codex 文档/**团簇(60dbae8+95876c8,fd2af39)**/槽位溢出(f647d37)/
  bond 共旋(dcdaade)/质量基(d267cb6+b03debf)。团簇「待 D 之后」约束已完成解除。
- hertz_md 三提交无外部依赖，可独立 review/合并。

## Review 结论：A 对抗 review GO + E G-review GO（06-11）
- **A 对抗 review：GO，0 blocker，质量高。** MD 力计算(TR1988)全对；G-6 乘法等价无除法重构、
  G-3/T0-16 own-slot 读旧写新、惰性分配 shape 断言、fmt6 ckpt 全 ✅。判据强度获认可
  （Masing 判别 μN>5% / err<0.5·err_ns / 紧容差，不重蹈「5% 放行」）；O(dt) 省略 +
  2-4° 模型族余差诚实交代接受。
- **E G-review：G-6/G-4 全过**（θ 乘法等价、stick 边界 C0 优雅，E 独立验证）。
  发现一处前向自查未覆盖的反向 AD 奇异：θ=th3^⅓ 伴随在 th3→0 发散（裸标量无 length 守卫，
  同 PoC-2 √δ，E-13 实例）→ **已补 th3 地板 MD_TH3_FLOOR=1e-6（d1cc9c9）**：前向逐位不变
  （Kharaz e_t 字节级一致）、伴随有界≈3.3e3、回归锚 test_md_th3_floor 锁定。

## 阻塞项
- 无。B 核心全部合入 main。
- （搁置）EDEM 多球模板导入：等 F 流/Rui 供真实多球 EDEM deck。

## 已完成（hertz_md 之后）
- **06-11 energy() 势能审计补全 (A MVP 派单, c14e067, provenance #21)**：
  pe_bond(½F²/k 轴/剪/扭/弯，线弹性精确) + pe_capillary(U=−∫F dS 解析原函数，保守精确) +
  MD 切向 PE(½\|T\|²/kt，no-slip 极限精确/部分滑移近似)。energy() 返回 ke/pe_contact/
  pe_capillary/pe_bond/pe_gravity/total，docstring 逐项标精确 vs 近似（红线#2：据物理真相标，
  非盲从「三项都近似」）。**只动诊断路径，前向力零改动**。V&V test_energy_audit.py 8 项独立解析锚
  （bond 守恒 KE₀+½fn²/k；液桥 PE vs 力积分+F=−dU/dS+释放 KE=−ΔU；MD no-slip）。
  **全量门禁 232 passed, 1 skipped, exit 0, 零回归**。

## 下一步
- BACKLOG review_d6 SPRINT 三项 + hertz_md(唯一 LEGACY 物理缺陷)已清。
  等 Rui 下一优先级。候选（按"真实落地价值"排序）：
  1. energy() 加 bond + 毛细 + MD 切向 PE（多处 PE 审计口径缺口，统一收）
  2. 颗粒-壁/网格液桥（液桥 v1 仅 pp，工业湿颗粒-料斗壁常见）
  3. hertz_tsuji 积分型切向（同 Hertz 基的第二切向律，A 已认平面枚举扩展）
  4. fp64 选项（准静态 bond/Janssen，DECISIONS D2）
  5. 液桥成桥-断裂滞回（pendular→真实湿堆）

## 给 A 流的问题
无

---

## A 流派单（Rui 2026-06-11 定，**Fable 5 任务**）：完整 Mindlin-Deresiewicz 部分滑移切向

**任务**：实现完整 MD 部分滑移加载历史，修 demcore 唯一已知物理缺陷 T0-4
（近法向入射 θ<9° 高估切向恢复系数）。物理路线你自选判断，A 只给边界 + 红线。

### 为什么这个、为什么现在
- 这是 provenance register 里**明文登记的唯一 LEGACY 物理限制**（"HM no-slip 近法向
  高估 e_t"）。修了它，斜碰撞全角域吻合 Kharaz = 接触模型完备性硬指标。
- 对 ZWDEM 商业化是"我们的接触模型对得上实验全工况"的背书——比加新功能更硬。
- 现在做：核心接触 kernel 已稳定（281/1），趁 Fable 5 窗口攻物理深水区最划算。

### 对标锚（已在仓库）
- Kharaz 数据：Kratos benchmark4（Chung & Ooi 2011 数字化），已在 `test_t0_4`，
  `scripts/kharaz_oblique.py` + csv 保留。
- **当前**：θ≈2-4° 时 e_t≈1.0（错），目标 **e_t≈0.79**（Kharaz 实测）。
- **不能破坏**：θ≥9° gross-sliding 区当前 RMS≈1% 吻合（回归保护，新模型在此区必须仍 ≈1%）。
- 候选路线（你自选）：完整 Mindlin-Deresiewicz 部分滑移 / Tsuji 1992 积分型切向律 /
  Thornton 简化。物理判断归你。

### 架构红线（强制，A 把关）
1. **可微护城河 G-4/G-6 强制 review**：切向"由力反解位移"正是 E-12 除法重构伴随爆炸
   的高危区（实测梯度 −80 vs 真值 +0.96）。新切向律若涉及 `ft/kt` 反解，**必须乘法
   等价形式**，不用除法重构历史弹簧。提交后 E 流做 G-1~G-8 对照 review。
2. **新模型 opt-in，不破坏默认**（**关键架构决策，落实现前在 status 跟 A 确认**）：
   建议加 `model="hertz_md"` 选项或 tangential 子参数，**保留现有增量 Mindlin 弹簧为
   默认**。否则所有现有 V&V 基线（281/1）面临重标——架构不可接受。你倾向哪种开关
   形态写 status，A 拍。
3. **位级确定性 T0-16 保持**：新切向状态仍走 per-particle 固定槽位（contact history
   表）、读旧写新、零原子。新增 per-slot 状态字段（如累积切向位移历史）按现有
   `xi_t`/`th_r` 模式扩。
4. **sim.py 写窗口登记**：你是 sim.py 默认所有者，但 `contact_response` 是全流依赖
   核心。改动登记到 COORDINATION「sim.py 写窗口」表（当前无人占用，登记即可，A 错峰）。
5. **Clean-room + provenance**：实现自公开文献（MD 1953 / Tsuji 1992 / Thornton），
   登记 provenance register，红线守（无文本级翻译旧代码）。

### 模型 & 合并
- **Fable 5**（物理深、文献深、核心 kernel）。
- 合并：feat/particle 物理 commit，全量门禁绿 + E G-review 过 → A 合并；
  涉核心 kernel，A 会跑独立对抗 review + 云 GPU 回归（同 D MBD 规格）。

### B 流回复（红线 #2 开关形态，待 A 拍板）

**倾向：`model="hertz_md"`（第三个 model 枚举值，MODEL_HERTZ_MD=2），不取 tangential 子参数。**

1. **物理非正交**：MD 部分滑移的滑移环带从 Hertz 压力分布 p(r) 推导，只对 Hertz 法向
   有意义；linear+MD 非物理。tangential 子参数是假正交——落地第一天就要加
   「linear 禁配 md」交叉校验自破其轴。后续 Tsuji(1992，同 Hertz 基)= `hertz_tsuji`，
   枚举是物理自洽组合的平面清单，无组合爆炸。
2. **改动面最小（服务红线 #2/#3）**：model int 已穿全部 kernel 签名 + checkpoint(_fmt
   已存 model) + schema Literal + _pair_tables/_auto_dt 分支；hertz_md 复用 100% 管道，
   kernel 内 tangential 一个分支，默认 linear/hertz 路径**字节不变**，281/1 基线零重标。
   子参数方案要新参数穿 DemSim→launch→checkpoint(fmt bump)→schema→runner 全链，触点翻倍。
3. **checkpoint/确定性顺势**：load int→name 映射加一行；MD 新 per-slot 状态(切向加载
   转折点记忆)按 xi_t/th_r 模式扩 (n,k_slots) 数组，读旧写新零原子，T0-16 保持。

预答红线 #1：MD 有效切向刚度比 (1−|ft|/(μfn))^(1/3) 为有界物理比值+clamp，全程乘法
等价式实现，无「力/刚度反解位移」除法重构；提交后请 E 流 G-1~G-8 对照。

schema/runner 接线（ContactModel.type 加 "hertz_md"、材料校验同 hertz、_auto_dt 走
hertz 分支）后续派 Codex codex_B04。

**等 A 拍板后动 sim.py**；期间做不碰 kernel 的准备（T0-4/kharaz 基准已吃透：run_oblique
加 model 形参即可复用；θ≥9° RMS<0.03 + gross-sliding 解析 + 负回弹窗三道回归保护在位；
文献核实 MD 1953/Thornton-Randall 1988/Tsuji 1992 具体律选型进行中）。

---

## ✅ A 拍板（2026-06-11）：批准 hertz_md 枚举方案 + Thornton-Randall 路线

**开关形态：批准 `MODEL_HERTZ_MD=2`。** 你的物理非正交论证是决定性的——MD 滑移环带
从 Hertz 压力分布推导，linear+md 非物理，子参数是假正交（落地即要加禁配校验自破其轴）。
改动面最小（model int 已穿全管道）、默认路径零重标，三点都对。`hertz_tsuji` 作为同
Hertz 基的未来枚举、平面清单无组合爆炸，这个扩展性论证也接受。

**物理路线：批准 Thornton & Randall 1988（MD 1953 的 DEM 实现形态）+ Di Renzo-Di Maio
2005 简化版 fallback。** ≥3 独立公开源交叉核对是 clean-room 最强溯源条件，选型正确。

### 一处诚实订正（无静默截断，避免你带错误预期实现）
你列"子参数方案要 fmt bump 是缺点"——但 **hertz_md 方案同样要 fmt bump**。原因：现有
接触历史 `ids/xi_t/th_r` **已进 checkpoint**（sim.py:1643 注释 + :1680 savez，fmt5）。
MD 的新 per-slot 转折点记忆是接触历史的一部分，要保 checkpoint roundtrip 的物理连续性
就必须一起持久化 → fmt5→fmt6。

**但结论不变，hertz_md 仍明显更优**：
- 两方案都要 fmt bump，不是 hertz_md 独有优势可主张的点；
- 但 hertz_md 的 fmt bump 成本 = `savez` 多存一个 history 数组 + `load` 加 `if fmt >= 6:`
  读 MD 状态（向后兼容，旧 ckpt 无该数组时 MD 态归零重建）——**远小于**子参数方案的
  "新顶层参数穿 DemSim→launch→checkpoint→schema→runner 全链"。
- 所以正确表述：hertz_md 省的是**接口穿透成本**（model int 已在管道里），不是省 fmt bump。

### 两条架构补充（请纳入实现）
1. **MD per-slot 状态惰性分配**：新 MD 状态数组（如 `md_turn`(n,k_slots)）**只在
   `model==MODEL_HERTZ_MD` 时分配**（参 A 刚落的 mw_force/mw_point 惰性模式 sim.py:1052+）。
   让 linear/hertz 默认路径**内存层面也字节不变**（不只值不变），"零重标"承诺更硬。
   compute_forces 签名收该数组时，非 md 模式传 1×1 dummy + model 分支守卫（同 couple_on 套路）。
2. **G-6 预答接受**：有效刚度比 (1−|ft|/(μfn))^(1/3) 有界+clamp+乘法等价 = 守 G-6。
   提交后 E 流做 G-1~G-8 对照（已在 E 触发监听表）。**重点自查**：转折点记忆更新是否
   read-old-write-new（G-3）、MD 加载/卸载分支切换点力对状态是否 C0 连续（G-4，分支
   切换是离散事件，可能需平滑或显式标注）。

### 流程确认
- **sim.py 写窗口已登记**（COORDINATION 表，B 占用 contact_response/compute_forces MD 分支）。
- 合并：E G-review 过 + 全门禁绿 → A 独立对抗 review（核心 kernel，同 D MBD 规格）→
  云 GPU 回归 → 合并。
- schema/runner 接线（ContactModel.type 加 "hertz_md"）派 Codex codex_B04，分工合理。

**可以动 sim.py 了。** 物理实现归你，A 在 review/合并把关。

---

## B 流交付（2026-06-11）：hertz_md 实现完成 **已提交 e17b42a**
**全量门禁 218 passed / 1 skipped, exit 0, 零回归**（210+8）。
schema 接线已派 Codex codex_B04（后台），验收后另行提交。

### 实现（demcore/sim.py，per A 拍板）
- `MODEL_HERTZ_MD=2`：Hertz 法向不变 + MD 部分滑移切向（TR1988 增量形态）
- 分支：θ_L³=1−τ/μN（Cattaneo-Mindlin 加载）、θ_U³=1−(T*−τ)/(2μN)、
  θ_R³=1−(τ−T_rev)/(2μN)（Masing 倍二）；变 N 力项 ±μ(1−θ)ΔN；
  全粘守卫 kt|ds|≤μΔN→θ=1（**守卫边界与分支式解析连续：两侧 dτ=kt·ds**）
- 状态：xi_t 复用为切向力矢量（md 语义）+ md_aux(T_peak,T_rev,N_old) +
  md_dir(锁定加载方向 e₀)，**惰性分配**（非 md 模式 1×1 dummy，默认路径内存级不变）
- checkpoint fmt5→fmt6（md_aux/md_dir 持久化；旧 ckpt 缺数组→MD 态零重建，向后兼容）
- 诚实取舍：**θ³ 内的 μΔN 修正项省略**——O(dt) 小量（dt 收敛研究确认），符号语境
  无法跨源锁死（综述提取与教科书 Masing 形式存在因子歧义），取可严格论证的瞬时 N 形式

### V&V（tests/test_t0_4_md.py，8 项 + 原 T0-4 回归 4 项 = 12/12 绿）
1. **Cattaneo-Mindlin 闭式锚**：增量骨架对加载闭式 δ(T)=(3μN)/(16G*a)[1−(1−T/μN)^⅔]
   与 Masing 倍二卸载闭式打 rel<2e-3；**分母判别**：μN 变体偏差>5%（测试有牙）
2. **kernel vs 解析骨架**：强制振荡三分支逐点对照（kernel 实测标定消 fp32 参数差）
3. **Kharaz 近法向（本任务靶心）**：θ=2.24° e_t 1.0→**0.878**（Kharaz 0.7965，修掉 62%）；
   θ=4.22° 1.0→**0.819**（0.7463，修掉 72%）；gate=|err|<0.09 且修掉>50%
4. **全曲线 RMS（θ≥9°）= 0.017**（优于 no-slip gate 0.03）
5. gross-sliding 解析（Maw III 式 ±0.02）6. 负回弹窗（10-30° 全负，min −9.9°）
7. ckpt 往返位级一致（T0-16）8. 惰性分配断言
- 残余限制（provenance #20 + 已知限制段已记）：集总单 θ 近似分布式微滑（Maw）→
  2-4° 余差 ~+0.08（文献注明 <20° 实验散布强）；单层转折点；energy() 不计 MD 切向 PE

### G-自查（红线 #1/#3，供 E 流 G-review）
- G-3 read-old-write-new：md 状态读于分支前、写于步末，每线程仅碰自己行,零原子 ✓
- G-4 C0：stick 守卫边界解析连续（证明在代码注释）；转折点处力连续（增量式天然），
  刚度不连续=滞回物理本质，已显式标注 ✓
- G-6 乘法等价：θ=clamp(·)^⅓ 有界；MD 分支无「力/刚度反解位移」除法重构
  （仅方向归一化/cap 缩放,均有 1e-12 guard）✓

### 流程余项
- ~~全量门禁 → 提交~~ **完成：e17b42a，218/1 绿**
- ~~schema/runner 接线 codex_B04~~ **完成：911a9ec，验收过（红线全守：runner 零改动
  确认、sim.py/MD 物理/V&V/provenance 未碰；4 wiring 测试含 hertz vs hertz_md 终态
  判别；examples/10_oblique_md_pair.json）。我亲跑全量门禁 224 passed / 1 skipped, exit 0**
- A 独立对抗 review **已过：GO，0 blocker**（结论见顶部「A 对抗 review 结论」段）。
  余下：E 流 G-review → A 云 GPU 回归 → 合并。最新合并状态见顶部「合并状态」段。

---

## E 流 G-review 输出：B hertz_md @ feat/particle e17b42a (2026-06-11)

被审：`sim.py` `contact_response` MD 切向分支(204-282) + `test_t0_4_md.py`。结论 **G-6 过（B 预答正确，独立确认）/ G-4 stick 边界 C0 过（独立验证）+ 一条新 §2.1 发现（B 自查未覆盖）**。**不阻塞当前合并**（前向 V&V 全绿）；新发现是 MD 进入 diff 标定时的前置。

### G-6 乘法等价、无除法重构 — **过（确认 B 预答）**
MD 分支 `xi_t` 存**力** T(`xi = T`, sim.py:278)，增量 `tau = tau + kt*theta*ds`(sim.py:260)——刚度 `kt*theta` **乘**位移增量 ds，无 `−ft/kt` 除法重构。对比同函数 no-slip elif 分支(sim.py:295 `xi = -(ft_vec+ct*vt)/kt`)正是 E-12 病灶——**B 学到了 E-12，MD 分支存力避开除法**。G-6 确认通过。

### G-4 加载/卸载分支 C0 连续 — **stick 边界过（独立验证）**
独立验证 B 的「两侧 dτ=kt·ds」声明。全粘↔部分滑移边界 `kt*|ds| = mu_s*dN`(ds>0, dN>0)：
- stick(θ=1)：`dτ = kt*ds + mu_s*(1−1)*dN = kt*ds`
- partial：`dτ = kt*θ*ds + mu_s*dN*(1−θ)`，代入 `mu_s*dN = kt*ds` → `= kt*θ*ds + kt*ds*(1−θ) = kt*ds`

两侧相等，**与 θ 值无关**——`mu_s(1−θ)dN` 项恰好补上 θ<1 的缺口。**力 C0 确认，设计优雅。** 分支内 θ 公式切换(virgin/reload/unload) = 既有 **E-5 类**（力沿各支连续，刚度 dθ/dτ 在切换点跳变 = 滞回物理本质，B 已正确显式标注）；load-reversal 处 `sgn*mu_s(1−θ)dN` 符号翻转是 **O(dt) 不连续(E-6 类**，dt→0 消失，B 已注省略 O(dt) 项)。标定时按 E-5/E-6 处理(窗口/soft)，非 force C0 破坏。

### ⚠️ 新发现（B 自查未覆盖）：`θ=(1−τ/limit)^(1/3)` 是 §2.1 裸标量分数次幂陷阱
`theta = wp.pow(wp.clamp(th3,0,1), 1.0/3.0)`，`th3 = 1 − τ/limit`(sim.py:250/252/254)。
- th3 是**裸标量**，τ→limit(满动员 / gross-sliding 临界)时 th3→0；
- `d(theta)/d(th3) = (1/3)·th3^(−2/3) → inf at th3→0`；
- 这是审计表 **E-13 / §2.1 的裸标量分数次幂陷阱**(同 PoC-2 √δ)，**不是** G-6 的除法重构——B 的「有界+clamp」自查覆盖不到它；
- **关键对比**：与 PoC-3 drag 的 `|u|^0.687` 不同——drag 的 `speed=length(u_rel)` 被 warp 的 length 零守卫救下(PoC-3 实测 floor on/off 均有限)；**MD 的 th3 是裸标量(τ/limit 代数式)，warp 无守卫 → 陷阱真触发**(实测 `pow(x,1/3)` d/dx at 0 = inf)；
- `wp.clamp(th3,0,1)` **不救**：它在 th3<0 截断(θ=0)，但 th3→0⁺ 仍 inf。

**影响：仅标定路径，非前向。** 前向 `pow(0,1/3)=0` 正常，T0-4 全绿无暴露面(test 注释自承「θ>0.6 区 d(theta)/d(tau)~θ^−2 O(1)」——测试避开了 θ→0 奇点)。但 MD 接触参数标定(d/d{μ_s, e_star}，PoC-2 域)时，任何接触趋近 gross sliding(th3→0)就向 μ_s/状态伴随注入 inf。

**整改(diff 模式，非前向，当前不阻塞合并)**：th3 幂底加地板 `theta = wp.pow(wp.max(th3_clamped, TH3_FLOOR), 1.0/3.0)`(裸标量类，同 PoC-2 DELTA_FLOOR；FLOOR 选取按 §2.1——th3 在 gross-sliding **每事件必经** 0，属「每事件型」，须实测前向偏差在容差内) + 标定窗口避开/弱化 gross-sliding 接触(同 PoC-2 耗散窗)。类比 C drag 的 SPEED_FLOOR——但 **MD 是真触发，不是防御性纵深**。E 流将把此实例补进 `diff_feasibility.md` E-13 实例列表。

### 结论
- **G-6 过**(乘法等价，B 预答正确，独立确认)；
- **G-4 stick 边界 C0 过**(独立验证 dτ=kt·ds)；分支滞回 = E-5/E-6 已标注；
- **新增 §2.1 裸标量陷阱(θ^(1/3) at gross-sliding)**：前向无害、MD 标定必踩，整改 = th3 地板 + 窗口。这是 **E-13 在 MD 切向上的实例**。
- **不阻塞当前合并**(前向 V&V 224/1 全绿)；标定前置已登记。
