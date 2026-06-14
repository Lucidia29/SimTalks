# MBD M0 设计文档（D 流）

状态：2026-06-11 初稿，随实现演进。范围 = 冲刺二 D 流 M0：铰接 + 驱动刚体 +
网格皮肤接触回馈。FEM（M1+）窗口期外，不在本文档。

## 1. 定位与架构约束

按 docs/ARCHITECTURE.md：

- `simtalks/mbd/` = 独立物理域子包：刚体 + 约束 + 驱动。**不 import sim.py / particles**。
  可独立构造、独立推进、独立测试（M0 的摆/曲柄 V&V 完全不依赖 DEM）。
- `simtalks/coupling/particle_mbd.py` = 唯一桥接算子（FieldPlugin 实现）：
  MBD 体 = 动力学化网格边界。下行驱动皮肤顶点，上行接收接触 wrench。
- 接口改动经 A 流评审；本文档 §5 即给 A 流的接口提案。

## 2. 动力学公式选型（已定，可逆）

**最大坐标系 + 约束方程 + 加速度级 Lagrange 乘子 + Baumgarte 稳定化。**
出处：Nikravesh《Computer-Aided Analysis of Mechanical Systems》(1988)、
Haug《Computer Aided Kinematics and Dynamics of Mechanical Systems Vol.1》(1989)、
Baumgarte (1972)。溯源已登记 provenance_register。

不选广义（reduced）坐标的理由：曲柄滑块含闭环，广义坐标需环闭合方程，失去普适性；
最大坐标 + 约束行的公式对树/环拓扑统一，且乘子 λ 直接给出铰反力——后续振动筛、
耦合力审计都要它。代价（约束漂移）由 Baumgarte + V&V 漂移指标看住。

**每体状态**（世界系，fp64）：x∈R³, q（单位四元数，Warp 约定 (x,y,z,w)）,
v∈R³, ω∈R³（世界系角速度）。体固连惯量 I_b（主轴或满 3×3），世界系
I_w = R I_b Rᵀ。

**运动方程**：
- M u̇ = F_ext + Jᵀλ，u = [v; ω]，M = diag(m·1₃, I_w)
- 转动方程含陀螺项：I_w ω̇ = τ - ω×(I_w ω)（陀螺项并入 F_ext 右端）
- 约束：Φ(pos, t) = 0；速度级 Φ̇ = J u + ∂Φ/∂t；加速度级 J u̇ = γ
- Baumgarte：J u̇ = γ - 2α Φ̇ - β² Φ（默认 α = β，量级 ~ 0.05/dt，参数存 wp.array）

**求解**（每 DEM 步）：M 块对角易逆 → Schur 补
S = J M⁻¹ Jᵀ（m×m 稠密，m = 约束行数，M0 规模 m ≤ 64），
S λ = rhs_c - J M⁻¹ F，单线程 kernel 内 LDLT/部分主元 LU，fp64，
对角加微正则 εI（鲁棒 + 平滑，E 流友好）。然后 u̇ = M⁻¹(F + Jᵀλ)。

**积分**：semi-implicit Euler（与 DEM 同款同 dt）：
v += v̇ dt → x += v dt；ω += ω̇ dt → q += ½ Ω(ω) q dt → 归一化。
M0 不做 subcycling（MBD 体量小，per-step 解的成本对 M0 工况可忽略；
性能优化进 backlog，挂 core/scheduler 时间编排）。

**fp64 决策**：MBD 体数 ≤ 几十，全 fp64 成本可忽略，而约束漂移/长时稳定敏感。
与 DEM 的 fp32 在耦合边界转换（皮肤顶点写 fp32 vec3）。呼应 DECISIONS D2 的
dtype 参数化方向。

## 3. M0 约束类型库

| 类型 | 行数 | 公式（Nikravesh 标准式） |
|------|------|--------------------------|
| spherical | 3 | r_a + R_a s_a − r_b − R_b s_b = 0 |
| revolute | 5 | spherical + 两个 dot-1：轴 d_a 与 b 系两正交向量 n1_b, n2_b 点积为零 |
| prismatic | 5 | 相对转动锁定（3，体固连三轴对偶 dot-1）+ 横向位移锁定（2，dot-2） |
| driver(revolute angle) | 1 | θ(q) − f(t) = 0，θ 由体固连三元组 atan2 求出，跨步解绕（存上步 θ 连续化） |
| ground | - | body 索引 −1 = 世界系（x=0, q=单位, v=ω=0, 不进未知量） |

γ 右端项按 Nikravesh 各基本约束（dot-1/dot-2/spherical）的标准二阶导公式实现。
驱动 f(t) = θ0 + ω t + ½ a t²（j_drv 三系数：偏置/角速度/角加速度）；γ 在运动学项
−J̇u 之上加 +f''(t) = +a。a≠0 让电机跟踪恒角加速度，乘子据此携带惯性力矩
I_axis·a（不止重力平衡支）——这是 T0-M2b 与 A review HIGH#2 的钉死对象。γ 各项由
T0-Mγ 白盒有限差分残差直测钉死（无 Baumgarte），不再被稳定化掩盖（A review HIGH#1）。

固定体：inv_mass = 0 处理（与 DEM flags 惯例一致），不引入额外约束行。

## 4. 模块与文件

```
simtalks/mbd/__init__.py        # 导出 MbdSystem, Body, Revolute, Prismatic, Driver
simtalks/mbd/system.py          # MbdSystem：状态数组、装配、步进（纯 mbd 域）
simtalks/mbd/kernels.py         # Warp kernels：力/雅可比装配、Schur 求解、积分
simtalks/coupling/__init__.py
simtalks/coupling/particle_mbd.py  # ParticleMbdCoupling(FieldPlugin)
tests/test_mbd_pendulum.py     # T0-M1/M2
tests/test_mbd_crank.py        # T0-M3
tests/test_mbd_double.py       # T0-M4
tests/test_mbd_coupling.py     # T0-M5/M6（M0.2/M0.3）
scripts/mbd_ref.py             # 解析参考（codex_D01，已派单）
```

pyproject `packages` 目前是手写清单 `["simtalks"]`，core/ 都没列——子包靠
editable 安装侥幸可用。随 M0 提交改为 `packages.find` + `include = ["simtalks*"]`
（对 A 流提案，附在 status）。

## 5. 耦合设计（给 A 流的接口提案）

### 5.1 下行（MBD → 皮肤），不碰 sim.py，M0.2 即可做

绑定：MBD body ↔ sim.meshes[i]（Scene 里 mesh boundary 声明 velocity=omega=0，
sim._advance_meshes 对零运动 mesh `continue`（sim.py:1261），不会与我双写）。
绑定时把 mesh 基准顶点拉到体坐标系：r_local[j] = Rᵀ(q₀)(p₀[j] − x₀)。

每步 post_force 钩子内（compute_forces 之后、integrate 之前）：
1. （M0.3）读上行 wrench 累加数组 → 作为 F_ext 给 MbdSystem；
2. MbdSystem.step(dt)；
3. kernel 写皮肤：msh.points[j] = x + R(q) r_local[j]（fp64→fp32），msh.refit()；
4. kernel 写 sim._mesh_vels[i]=v、_mesh_omegas[i]=ω、_mesh_pivots[i]=x
   （现有接触 kernel 用 v + ω×(cp − pivot) 算表面速度，机制零改动复用）；
5. （M0.3）清零 wrench 累加数组。
全部 device-side，无 host 往返（E-9 守则）。refit 频率先随 mesh_advance_every
对齐，性能再调。

### 5.2 上行（接触 → MBD）——**权威设计已由 A 流裁决**

> **本节历史提案已被取代**。权威接口 = main 分支 `docs/coupling_mesh_feedback.md`
> （A 流 2026-06-11，3 路设计 + 对抗验证）。sim.py 写窗口由 A 流在 D 到 M0.3
> 时落地（该文档 §6 已精确到行）。

我方两版提案的演进与 A 裁决的差异，留痕备查：
- v1 atomic_add 累加：**自我否决 + A 独立否决**（破坏位级确定性 T0-16 + 可微 E-1/E-9）；
- v2 逐颗粒绑定槽 + 绕世界原点力矩：方向对（atomic-free 定序归约），但两处被 A 校正：
  1. **cell 键复用既有 history 槽位 k**（`find_or_claim_slot` 已给），免新映射，
     prune_slots 顺带清零——优于我的"绑定槽 + 先置零再覆写"；
  2. **存接触点 cp 而非绕世界原点力矩**：|pivot| ≫ 体尺寸时 `M − pivot×F` 有
     fp32 灾难性抵消；gather 内 `(cp − pivot)×f` 先减后叉乘，天然规避。已采纳。
- 归约两段式镜像 clump_reduce（per-particle staging 行独占 + per-body 升序列求和），
  与我"固定顺序归约"同思路，形态更优。
- M0.3 时 coupling/particle_mbd.py 按该文档 §3/§7 实现 staging + reduce 与
  Coupler ABC 迁移（现 FieldPlugin 形态被 A 确认方向正确，§7 落地后机械迁移）。

### 5.3 下行实现状态（M0.2 已落地，超前满足 §4 缺口）

coupling_mesh_feedback.md §4 指出"mesh 速度表必须设备 kernel 更新，否则可微性
主张不成立（host 路径仅 M0.2 可接受）"。**本流 M0.2 实现从第一版就是设备
kernel**（`_surface_motion_update`，dim=bindings，fp64 体状态→fp32 表面运动表，
零 host 往返），无需 M2+ 返工。皮肤顶点同理（`_skin_update` 设备 kernel +
refit）。绑定 mesh 声明零规定运动，_advance_meshes 自然跳过（sim.py:1261）——
等 A 落 driven-mesh mask 后切换为显式 mask。

## 6. V&V 定义（M0 验收线）

| 编号 | 算例 | 判据 | 实测（06-11，dt 见测试） |
|------|------|------|--------------------------|
| T0-M1 | 均匀杆物理摆，θ₀=60°，静止释放 | 10 周期平均周期 vs 4√(I_O/mgd)·K(sin θ₀/2) 相对误差 < 0.5%；能量漂移 < 1e-3；‖Φ‖∞ < 1e-6 | 周期 1.2e-6；能量 ~1e-4；Φ 3.5e-7 |
| T0-M2 | 同摆恒速驱动 | λ 给出的驱动力矩 vs m g d sin(θ(t)) 相对 RMS < 1%（验证乘子=可信反力，是耦合审计的地基） | 2.1e-4 |
| T0-M2b | 恒角加速度 a 驱动，零重力，绕主轴，**Baumgarte 关 (α=β=0)** | λ = I_axis·a（纯惯性力矩，无重力/陀螺可藏）相对 < 1%；‖Φ‖∞ < 1e-4（无稳定化下漂移仅积分截断级，错 f'' 会发散到 ~1e-1） | ~1e-4（钉死 A HIGH#2） |
| T0-Mγ | 单步白盒：spherical+revolute+prismatic 富姿态富速度，γ vs 沿冻结速度运动学路径的 Φ̈ 中心差分 | 各行相对残差 < 1e-5（Φ̈ = (dJ/dt)u = −γ 纯运动学恒等式，无 Baumgarte） | ~1e-9（钉死 A HIGH#1 + MEDIUM#3 Coriolis；变异验证：翻 prismatic dot-2 符号该测试挂、T0-M3 仍过） |
| T0-M3 | 曲柄滑块（revolute×3 + prismatic + driver，平面机构冗余约束回归） | 滑块 x RMS/冲程 < 1e-4，v < 1e-3，a（采样中心差分）< 1e-2；冲程端点精确 ±1e-4；‖Φ‖∞ < 1e-6 | x 1.5e-6；端点精确 |
| T0-M4 | 双摆（两均匀杆），t=2s | vs 独立广义坐标 RK4 参考（codex_D01），θ 轨迹 RMS < 1e-3 rad；能量漂移 < 1e-3 | 绿（dt=2e-5） |
| T0-M5 | 滚筒等价（M0.2）：MBD 驱动转箱 vs 现有 kinematic 路径，0.2s/2000 步含颗粒接触 | 皮肤顶点差 < 5e-6 m；颗粒终态差 < 1e-5 m | 顶点 1.1e-8；颗粒 1.3e-6 |
| T0-M6 | 静载回馈（M0.3）：颗粒堆在恒速驱动水平板上 | 驱动力矩 ≈ Σmᵢg·dᵢ + 板自重项，相对误差 < 5%；系统能量收支有限性审计 | 待 A 窗口 |

判据数字允许收紧（只紧不松）；松动必须留痕注明原因。
**留痕**：‖Φ‖∞ 判据由草案 1e-8 放宽至 1e-6——Baumgarte 位置漂移在 dt=1e-4、
α=β=0.2/dt 下稳定于 ~3.5e-7 m。增益扫描的稳定漂移 ∝ 1/factor（**非 1/factor²**）：
factor 0.05→1.4e-6，0.2→3.5e-7，0.5→1.4e-7（0.05→0.5 增 10×、漂移降 10×）。
属公式固有水平而非缺陷；耦合工况 dt~1e-6 时按 ~dt² 缩放将远低于此。位置投影
（精确消漂）入 backlog。

**Baumgarte 增益守卫**（A review MEDIUM#4）：稳定化项显式积分，α=β（临界阻尼 ξ=1）
下 per-step 增益 α·dt 趋近 ~0.83 时反馈发散并静默 NaN。step() 在 α·dt > 0.5 响亮
raise（仿驱动 Nyquist 守卫），默认 factor 0.2 与扫描上限 0.5 均通过。

**γ 钉死**（A review HIGH#1）：T0-M1..M5 仅经 Baumgarte 稳定后的约束漂移间接看到
γ——稳定化会把错 γ 拉回，符号翻转（如 prismatic dot-2 Coriolis）能逃过所有黑盒。
T0-Mγ 以白盒、无 Baumgarte 的有限差分残差直钉每个 γ 公式；T0-M2b 以 Baumgarte 关
的乘子直钉驱动 f''。另：T0-M1..M4 全套在 CPU 上 ~89 s，门禁可承受。

## 7. E 流可微性预埋（不为 M0 增负，只避免将来返工）

**措辞校正（A review MEDIUM#5）：当前 MBD 步进路径不可直接可微，验收/设计不得声称
"MBD 路径可微"。** 原因：mbd_solve 是带部分主元的 in-place LU；Warp autodiff 穿过
原地写 + 主元行交换给出**错误梯度**（非仅非光滑，是数值错）。要可微须像 C 流 GMG
那样用 **adjoint-at-convergence**（对收敛解用隐函数定理：S λ = rhs ⟹ Sᵀ μ = ∂L/∂λ，
绕开对 LU 内部的反传），而非朴素 wp.Tape 穿 LU。这是给 E 流的明确输入。

本节"预埋"只是让**设计就绪**、避免将来返工，不等于已可微：
- 等式约束 + 驱动 + 正则化稠密解：对状态/参数光滑，无事件跳变（对照 E-6 病理，
  MBD 域天然友好——指前向解光滑，**不**指 autodiff 即正确）；
- 物性/驱动参数（质量、惯量、α/β、驱动 ω/a）一律存 wp.array 而非 Python float
  捕获（E-10：留 requires_grad 通道）；
- 主循环零 host 回读（E-9）；诊断走显式 read_state() 出口，与步进分离；
- 已知非光滑/不可微点记录在案：driver 解绕的整数绕数（拓扑量，按 E-3 冻结于 diff
  窗口）；LU 部分主元行交换 + in-place 写（必须由 adjoint-at-convergence 替代，
  不能靠 autodiff 直穿）。

## 8. 里程碑与提交序列

1. **M0.1** mbd 核心 + T0-M1..M4 绿（不碰 DEM 任何文件）→ commit + status
2. **M0.2** coupling 下行 + T0-M5 绿 → commit + status
3. **M0.3** 等 A 窗口 → sim.py 最小 diff + 上行 + T0-M6 绿 → commit + status
4. 全量门禁绿 → 请求 A 合并；M0 验收单一页给 Rui（物理验收 30 分钟）

每步全量门禁绿才提交；Codex 对抗 review 在 M0.1 完成后立即派单（codex_D02）。
