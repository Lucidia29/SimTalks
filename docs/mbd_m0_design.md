# MBD M0 设计文档（D 流）

状态：2026-06-11 初稿，随实现演进。范围 = 冲刺二 D 流 M0：铰接 + 驱动刚体 +
网格皮肤接触回馈。FEM（M1+）窗口期外，不在本文档。

## 1. 定位与架构约束

按 docs/ARCHITECTURE.md：

- `demcore/mbd/` = 独立物理域子包：刚体 + 约束 + 驱动。**不 import sim.py / particles**。
  可独立构造、独立推进、独立测试（M0 的摆/曲柄 V&V 完全不依赖 DEM）。
- `demcore/coupling/particle_mbd.py` = 唯一桥接算子（FieldPlugin 实现）：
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
驱动 f(t) M0 支持常角速度与多项式/谐波（θ0 + ω t 起步）。

固定体：inv_mass = 0 处理（与 DEM flags 惯例一致），不引入额外约束行。

## 4. 模块与文件

```
demcore/mbd/__init__.py        # 导出 MbdSystem, Body, Revolute, Prismatic, Driver
demcore/mbd/system.py          # MbdSystem：状态数组、装配、步进（纯 mbd 域）
demcore/mbd/kernels.py         # Warp kernels：力/雅可比装配、Schur 求解、积分
demcore/coupling/__init__.py
demcore/coupling/particle_mbd.py  # ParticleMbdCoupling(FieldPlugin)
tests/test_mbd_pendulum.py     # T0-M1/M2
tests/test_mbd_crank.py        # T0-M3
tests/test_mbd_double.py       # T0-M4
tests/test_mbd_coupling.py     # T0-M5/M6（M0.2/M0.3）
scripts/mbd_ref.py             # 解析参考（codex_D01，已派单）
```

pyproject `packages` 目前是手写清单 `["demcore"]`，core/ 都没列——子包靠
editable 安装侥幸可用。随 M0 提交改为 `packages.find` + `include = ["demcore*"]`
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

### 5.2 上行（接触 → MBD），需要 sim.py 写窗口（M0.3 前提）

**设计修正（06-11）**：第一版提案用 `wp.atomic_add` 直接累加——被否决，因为
浮点原子加的求和顺序不确定，会把**位级确定性**（仓库核心性质，T0 确定性测试
50 万颗粒 bitwise=YES）在 MBD 耦合路径上破坏掉。改为逐颗粒贡献 + 固定顺序归约，
顺带把求和精度升到 fp64。

提案（sim.py 最小 diff，~15 行，零开销可关断）：
1. compute_forces 增加输入：`mesh_bound_slot: wp.array(dtype=wp.int32)`
   （n_mesh，绑定槽号，未绑定 = -1）、`pw_f / pw_t: wp.array2d(dtype=wp.vec3)`
   （形状 (n, n_bound)，无绑定时传 (1,1) 哑数组）；
2. mesh 接触分支（sim.py:313-336）改动：每 (颗粒 i, mesh) 闭点查询每步恰好
   命中一次，故无需原子操作，直接赋值：
   ```
   bs = mesh_bound_slot[mesh_i]
   if bs >= 0:
       # 接触则写反作用，否则写零（同一线程独占 (i,bs)，无竞争）
       pw_f[i, bs] = rf          # rf = -wp.spatial_bottom(ft)，无接触时 = 0
       pw_t[i, bs] = wp.cross(cp, rf)   # 力矩绕世界原点
   ```
   注意：查询不命中也要清零（上一步残留），实现上在 mesh_i 循环里 bound mesh
   先置零、命中再覆写。
3. 归约（在 coupling/particle_mbd.py 里做，不占 sim.py）：每绑定槽一个固定顺序
   fp64 求和 kernel（M0 规模单线程扫 n 即可，1e6 级颗粒后续换固定树形归约），
   得 F_total 与 τ_origin；换算 τ_com = τ_origin − x_com × F_total 写入
   mbd.t_ext / f_ext。颗粒自旋力矩的反作用已含在 cp×(-f) 中（切向力臂）。

确定性论证：写入按 (i, bs) 独占无竞争；归约顺序固定 → 全链路 bitwise 可复现。
精度论证：千级接触 fp32 逐项 + fp64 归约，相对误差 ~1e-7 量级，满足 T0-M6 5%
判据余量 5 个数量级。

等 A 流批窗口；批前 M0.1/M0.2 不受阻。

## 6. V&V 定义（M0 验收线）

| 编号 | 算例 | 判据 | 实测（06-11，dt 见测试） |
|------|------|------|--------------------------|
| T0-M1 | 均匀杆物理摆，θ₀=60°，静止释放 | 10 周期平均周期 vs 4√(I_O/mgd)·K(sin θ₀/2) 相对误差 < 0.5%；能量漂移 < 1e-3；‖Φ‖∞ < 1e-6 | 周期 1.2e-6；能量 ~1e-4；Φ 3.5e-7 |
| T0-M2 | 同摆恒速驱动 | λ 给出的驱动力矩 vs m g d sin(θ(t)) 相对 RMS < 1%（验证乘子=可信反力，是耦合审计的地基） | 2.1e-4 |
| T0-M3 | 曲柄滑块（revolute×3 + prismatic + driver，平面机构冗余约束回归） | 滑块 x RMS/冲程 < 1e-4，v < 1e-3，a（采样中心差分）< 1e-2；冲程端点精确 ±1e-4；‖Φ‖∞ < 1e-6 | x 1.5e-6；端点精确 |
| T0-M4 | 双摆（两均匀杆），t=2s | vs 独立广义坐标 RK4 参考（codex_D01），θ 轨迹 RMS < 1e-3 rad；能量漂移 < 1e-3 | 绿（dt=2e-5） |
| T0-M5 | 滚筒等价（M0.2）：MBD 驱动转箱 vs 现有 kinematic 路径，0.2s/2000 步含颗粒接触 | 皮肤顶点差 < 5e-6 m；颗粒终态差 < 1e-5 m | 顶点 1.1e-8；颗粒 1.3e-6 |
| T0-M6 | 静载回馈（M0.3）：颗粒堆在恒速驱动水平板上 | 驱动力矩 ≈ Σmᵢg·dᵢ + 板自重项，相对误差 < 5%；系统能量收支有限性审计 | 待 A 窗口 |

判据数字允许收紧（只紧不松）；松动必须留痕注明原因。
**留痕**：‖Φ‖∞ 判据由草案 1e-8 放宽至 1e-6——Baumgarte 位置漂移在 dt=1e-4、
α=β=0.2/dt 下稳定于 ~3.5e-7 m（增益扫描：0.05→1.4e-6，0.2→3.5e-7，0.5→1.4e-7），
属公式固有水平而非缺陷；耦合工况 dt~1e-6 时按 ~dt² 缩放将远低于此。位置投影
（精确消漂）入 backlog。另：T0-M1..M4 全套在 CPU 上 ~89 s，门禁可承受。

## 7. E 流可微性预埋（不为 M0 增负，只避免将来返工）

- 等式约束 + 驱动 + 正则化稠密解：对状态/参数光滑，无事件跳变（对照 E-6 病理，
  MBD 域天然友好）；
- 物性/驱动参数（质量、惯量、α/β、驱动 ω）一律存 wp.array 而非 Python float
  捕获（E-10：留 requires_grad 通道）；
- 主循环零 host 回读（E-9）；诊断走显式 read_state() 出口，与步进分离；
- 已知非光滑点记录在案：driver 解绕的整数绕数（拓扑量，按 E-3 处理方式冻结于
  diff 窗口）；LU 部分主元的行交换（可微模式可切无主元+强正则）。

## 8. 里程碑与提交序列

1. **M0.1** mbd 核心 + T0-M1..M4 绿（不碰 DEM 任何文件）→ commit + status
2. **M0.2** coupling 下行 + T0-M5 绿 → commit + status
3. **M0.3** 等 A 窗口 → sim.py 最小 diff + 上行 + T0-M6 绿 → commit + status
4. 全量门禁绿 → 请求 A 合并；M0 验收单一页给 Rui（物理验收 30 分钟）

每步全量门禁绿才提交；Codex 对抗 review 在 M0.1 完成后立即派单（codex_D02）。
