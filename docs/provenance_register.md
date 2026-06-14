# 算法溯源登记表（Provenance Register）

> 目的：所有进入新代码的非平凡算法在此登记来源，使"后续法律论证"成为
> 一次表格审计而不是代码考古。**任何借鉴旧代码的算法级吸收必须在合并前登记。**

## 借鉴分级制度（2026-06-09 Rui 确认）

| 级别 | 允许动作 | 落地要求 |
|------|---------|---------|
| L1 知识级（默认） | 从旧代码提取特性清单/参数语义/数值经验 → 规格文档 | `docs/feature_inventory.md`，不入代码 |
| L2 算法级（关键算法） | 详读旧实现 → 理解消化 → 在新代码中重新实现 | 本表登记 + 代码注释标注出处状态 |
| 红线（不变） | 禁止代码文本级翻译/复制、禁止照搬标识符与文件格式布局 | — |

## 出处状态标记

- `PUBLIC` — 算法有公开文献支持，引文随注；法律风险按既定结论视为已消除。
- `LEGACY-NO-PUBLIC-REF` — **旧代码中习得、暂未找到公开文献支持**。
  合并允许，但必须保留本表条目，后续逐条论证（找到文献→升级为 PUBLIC；
  找不到→评估替换或法律确认）。代码内对应位置加注释 `# provenance: see register #NN`。

## 登记表

| # | 算法/技巧 | 所在模块 | 状态 | 公开文献 / 备注 | 登记日 |
|---|----------|---------|------|----------------|--------|
| 1 | hash-grid 空间哈希邻居搜索 | simtalks/sim.py | PUBLIC | 标准方法；Warp 内置基础设施（Apache 2.0） | 06-09 |
| 2 | 线性弹簧-阻尼 / Hertz 接触 | simtalks/sim.py | PUBLIC | Cundall & Strack 1979; Johnson 1985 | 06-09 |
| 3 | Mindlin 切向历史弹簧 + 摩擦锥投影回缩 | simtalks/sim.py | PUBLIC | Mindlin & Deresiewicz 1953; Cundall & Strack 1979; Luding 2008（投影做法亦见旧代码经验点#3，公开文献已覆盖） | 06-10 |
| 4 | EPSD 滚动阻力（弹簧+饱和帽） | simtalks/sim.py | PUBLIC | Ai, Chen, Rotter & Ooi 2011 | 06-10 |
| 5 | 每颗粒固定槽位接触历史表（双侧独立弹簧免原子操作） | simtalks/sim.py | PUBLIC | GPU DEM 通行做法（如 Govender et al. Blaze-DEM 系列公开描述）；本实现细节为独立设计 | 06-10 |
| 6 | 材料对组合规则（E*/G* 串联、摩擦取小、阻尼几何平均） | simtalks/sim.py `_pair_tables` | PUBLIC | Johnson 1985；DEM 通行做法 | 06-10 |
| 7 | Rayleigh 时间步判据 / 线性接触半周期时间步 | simtalks/sim.py `stable_timestep` | PUBLIC | Li, Xu & Thornton 2005；O'Sullivan & Bray 2004；标准公式 | 06-10 |
| 15 | 多球团簇刚体动力学（四元数姿态、体坐标 Euler 方程含陀螺项、成员散射） | simtalks/sim.py clump_* kernels | PUBLIC | 刚体动力学标准方法（Goldstein 经典力学）；multi-sphere DEM 通行做法（Favier et al. 1999） | 06-11 |
| 8 | 三角网格边界接触（最近点查询，face/edge/vertex 统一处理） | simtalks/sim.py mesh block | PUBLIC | 最近点-球接触为 DEM-mesh 通行做法；Warp BVH 最近点查询（Apache 2.0）；几何法向 (center-cp)/d 为标准构造 | 06-10 |
| 9 | 网格边界刚体规定运动（接触点表面速度 v+ω×r） | simtalks/sim.py `_advance_mesh` | PUBLIC | 刚体运动学标准公式 | 06-10 |
| 10 | 半径生长法体积填充（生长+松弛至 jamming） | simtalks/generate.py `pack_box` | PUBLIC | Lubachevsky & Stillinger 1990 方法族；He, Ekere & Cai 1999 | 06-10 |
| 11 | 注入器（盘面源、栅格出生防重叠、批间隔保间距） | simtalks/generate.py `DiskInjector` | PUBLIC | 工程常规设计；需求语义来自 feature_inventory（L1 知识级） | 06-10 |
| 12 | 周期边界 v1（位置回卷+周期轴禁壁） | simtalks/sim.py integrate | PUBLIC | 标准做法 | 06-10 |
| 13 | 平行键 BPM（轴/剪/扭/弯增量更新 + 最大应力断裂判据；剪切/弯曲矢量共旋 θ=cross(n,v_cen)/dist + n·(w_mean·n)） | simtalks/sim.py `bond_forces` | PUBLIC | Potyondy & Cundall, IJRMMS 41 (2004)；共旋（剪切随轴倾转+绕 n 扭转旋转）为 BPM/共旋梁通行做法，标准刚体矢量随体旋转（06-11 补共旋项，原仅平面投影） | 06-10 |
| 14 | 全局粘性阻尼（准静态松弛） | simtalks/sim.py `integrate` | PUBLIC | DEM 通行做法；仅用于静力松弛，动力学验证算例不启用 | 06-10 |
| 16 | 粒径分布采样（均匀/截断正态/对数正态；解析窗口质量预核验 + 拒绝采样截断；数量/质量/体积基，质量基按 r³ 加权采样 g(r)/r³） | simtalks/psd.py | PUBLIC | 标准统计学；对数正态 PSD 为粉体教科书做法（Allen, Particle Size Measurement）；数量↔质量基的 r³ 换算为教科书做法（Hatch-Choate）；拒绝采样而非 clip，避免边界质量堆积（需求语义来自 feature_inventory §2.3/经验点13，L1 知识级；06-11 补质量/体积基） | 06-10 |
| 17 | 多分散指定半径填充（比例尺度生长 s·r_i → s=1，jamming 时响亮失败） | simtalks/generate.py `pack_poly` | PUBLIC | Lubachevsky & Stillinger 1990 生长法天然支持任意尺寸混合；He, Ekere & Cai 1999；与 #10 同族，绝对半径语义为本实现独立设计 | 06-10 |
| 18 | 工厂持续生成（质量流率配额逐颗粒扣减、[start,end] 调度窗口、own-source 出域回收 REMOVED 位） | simtalks/generate.py `DiskInjector`、simtalks/sim.py REMOVED | PUBLIC | 工程常规设计；质量流率/调度需求语义来自 feature_inventory §2.1（L1 知识级）；回收语义为稳态输送的标准做法，own-source 限制为本实现独立设计（保出生无重叠+不碰键合） | 06-10 |
| 19 | 简化 Willett 液桥毛细力（无量纲力拟合 F*=cosθ/(1+2.1S⁺+10S⁺²)、Willett 有效半径 R=2rᵢrⱼ/(rᵢ+rⱼ)、断裂距离 S_c=(1+θ/2)(V*^⅓+V*^⅔/10)R） | simtalks/sim.py `capillary_willett` | PUBLIC | 力拟合：Willett, Adams, Johnson & Seville, Langmuir 16 (2000) 9396；断裂距离：Lian, Thornton & Adams, JCIS 161 (1993) 138。两公式经两个独立公开源交叉核对（MercuryDPM arXiv:2411.02042 实现 + 文献检索一致）。v1 限制：无状态 pendular 正则（每对 S_c 内近邻均视为已成桥，不追踪成桥-断裂滞回）、仅 particle-particle（不含颗粒-壁/网格毛细）、energy() 不含毛细势能——均为本实现 v1 范围，已在代码与 BACKLOG 注明 | 06-11 |
| 20 | 最大坐标系多刚体动力学：约束方程（spherical/dot-1/dot-2 基元组装 revolute/prismatic）、加速度级 Lagrange 乘子、角度驱动约束 | simtalks/mbd/ | PUBLIC | Nikravesh《Computer-Aided Analysis of Mechanical Systems》1988（ch.6-7 基元约束及其 γ 二阶导）；Haug《Computer Aided Kinematics and Dynamics of Mechanical Systems Vol.1》1989（驱动约束）；公式按教科书独立重推导 | 06-11 |
| 21 | Baumgarte 约束稳定化（加速度级 2αΦ̇+β²Φ 反馈） | simtalks/mbd/kernels.py `mbd_assemble` | PUBLIC | Baumgarte, Comput. Methods Appl. Mech. Eng. 1 (1972) | 06-11 |
| 22 | Schur 补约束求解（M 块对角 → S=JM⁻¹Jᵀ 稠密 LU 部分主元 + 对角正则处理一致冗余约束） | simtalks/mbd/kernels.py `mbd_schur/mbd_solve` | PUBLIC | 标准数值线性代数（Golub & Van Loan）；MBD 中为通行做法（Nikravesh 1988） | 06-11 |
| 23 | MBD 解析参考解（大摆角椭圆积分周期 AGM 求 K、曲柄滑块闭式运动学、复摆双摆广义坐标方程+RK4） | scripts/mbd_ref.py | PUBLIC | 经典力学教科书（Goldstein; Meirovitch）；AGM 求 K 见 Abramowitz & Stegun §17.6 | 06-11 |
| 24 | 接触热传导：收缩热导 H=4a/(1/k_eq+R_c)（a=√(R_eff·δ)，k_eq=k_i·k_j/(k_i+k_j)）+ lumped 颗粒温度 + 显式更新（Gershgorin 稳定界） | simtalks/fields_thermal.py | PUBLIC | Batchelor & O'Brien, Proc. R. Soc. A 355 (1977)；Feng, Han, Li & Owen 管网模型（JCP 227, 2008 及后续，3D 单接触管即退化为 B&O）；Vargas & McCarthy, AIChE J. 47 (2001) lumped TPD。旧代码 solver/thermal.cu 经 **L2 详读**：吸收其 3D 公式形态与界面热阻系数 R_c 参数语义（均有公开文献覆盖），Warp 实现为独立重写（per-particle 双侧遍历免原子操作，与旧 atomicAdd 结构不同） | 06-11 |
| 25 | 几何多重网格 V-cycle 解 cell-centred 纯-Neumann 压力泊松，2D+3D（红黑 GS 光滑、full-weighting 限制、双线性 (9,3,3,1)/16 / 三线性 (27,9,3,1)/64 延拓、奇异系统零空间投影：每层 RHS 零均值 + 最粗网格平滑代替奇异直解 + 解去均值定规范） | simtalks/fluid/poisson_gmg.py | PUBLIC | 纯公开多重网格理论 clean-room 实现，无旧代码借鉴：Brandt, Math. Comp. 31 (1977)；Trottenberg, Oosterlee & Schüller, *Multigrid* (2001) Ch.2-3（cell-centred 传输算子）；纯-Neumann 相容性/零空间处理为教科书做法。MMS 验证 2D（p=cosπx·cosπy）：9 V-cycle h-无关至残差~1e-11，误差比 4.00（二阶），n=32→256；3D（p=cosπx·cosπy·cosπz，7点拉氏）：10-11 V-cycle h-无关，误差比 4.01/4.00/4.00，n=16→128。**变系数扩展** ∇·(c∇p)（两相投影算子）：面系数=调和平均、壁面 c_f=0 即零通量（无位置分支）、粗层 8 胞均值重离散（光滑场适用，强间断需算子诱导粗化，文档化）；V&V：c=1 与常系数解一致 <1e-9；c=1+0.3cosπx MMS 二阶（16→64 比 4.0）；c∈[0.1,1.9]（19:1）仍 h-无关收敛。**定序归约（06-13）**：残差范数/规范化均值原用 wp.atomic_add 求和（GPU 累加序不定→fp64 末位漂移，实测 n=16 改变外层迭代数，平台报告 §7）；改为 atomic-free 固定升序树形归约 redk→redj→redi（同 DEM 接触归约风格），同设备双跑逐位一致 + CPU/GPU parity rel<1e-12，MMS 二阶不退化（tests/test_fluid_gpu_determinism.py；Codex C02 双盲对抗审） | 06-11 |
| 26 | MAC 交错网格不可压 NS 分步投影，2D+3D（u/v/w 面心错列、p 胞心；FTCS 中心预测子；MAC 散度/梯度对使投影算子退化为 #25 的纯-Neumann 拉氏；壁面 no-penetration + 切向 ghost，3D spanwise 壁可选 no-slip/free-slip；投影暖启动） | simtalks/fluid/mac2d.py, mac3d.py | PUBLIC | 纯公开文献 clean-room：Harlow & Welch, Phys. Fluids 8 (1965) MAC；Chorin, Math. Comp. 22 (1968) 投影法；交错网格有限体积标准离散。V&V 2D：lid-driven cavity vs Ghia 1982，Re=100 中心线内点偏差 <1.2%U，极值锚点值与位置 ~1-3% 吻合（角点奇异性码间散布，非 bug）。V&V 3D：z-不变交叉验证——free-slip spanwise 下 2D 解是 3D 精确解，32³ Re=100 实测 w<1e-9、各平面 vs 2D <2e-4、层间散布 <1e-9（离散同一性级，强于查表对标）；no-slip 立方腔镜像对称 <1e-6 + 次级流存在 + 中平面邻近 2D（端壁效应 Re=100 仅~1.5%，方向不作门） | 06-11 |
| 27 | 单向流体→颗粒曳力+浮力耦合（F=3πμd·u_rel·φ(Re)，φ=1 或 1+0.15Re^0.687；浮力 -ρ_f·V·g；经 FieldPlugin post_force 注入） | simtalks/coupling/particle_fluid.py | PUBLIC | Stokes (1851) 蠕流曳力；Schiller & Naumann (1933)，标准化见 Clift, Grace & Weber 1978（Re≲800）；浮力=静水压梯度力（Anderson & Jackson 1967 set-II 在均匀静流体的退化）。V&V T0-13：Stokes 终端速度 vs 解析 <0.5%（Re_t≈0.1）；SN 终端速度 vs 独立二分法解力平衡 <1%（Re_t≈4.6，修正量43%）；中性浮力静止；无重力背景流弛豫 vs 指数解 | 06-11 |
| 28 | 准1D 多孔床曳力耦合：PCM 质心法 P2G 孔隙率（slab 单元）+ Gidaspow 闭合（ε<0.8 Ergun 支 / ε≥0.8 Wen-Yu 支，F_i=β·V_p/(1-ε)·u_rel）+ 动量汇 back-reaction（原子累加）+ 稳态局部平均动量平衡 ε∇p=-S 积分压力剖面；ε 钳位带响亮计数 | simtalks/coupling/porous_drag.py | PUBLIC | Ergun, Chem. Eng. Prog. 48 (1952)；Wen & Yu (1966)；Gidaspow, *Multiphase Flow and Fluidization* (1994)；Anderson & Jackson, I&EC Fund. 6 (1967) 局部平均两相动量平衡；PCM 孔隙率映射为 unresolved CFD-DEM 通行做法（Zhu et al. CES 62 (2007) 综述）。V&V T0-14：SC 晶格床（ε 解析精确）积分压降 vs Ergun 解析 <0.5%；抖动床 slab-wise Ergun 和一致 <0.5% + Jensen 凸性效应定性正确；稀疏床 Wen-Yu 支 per-particle 力 vs 独立 float64 教科书式 <0.5%。E 流注记：ε=0.8 硬分支在准静态场上，需要时可换 Lu & Gidaspow 2003 平滑缝合 | 06-11 |
| 29 | Mindlin-Deresiewicz 部分滑移切向（`model="hertz_md"`：恒 N 三分支粘滞因子 θ_L³=1−τ/μN、θ_U³=1−(T*−τ)/(2μN)、θ_R³=1−(τ−T_rev)/(2μN)（Masing 倍二）；变 N 力增量项 ±μ(1−θ)ΔN；全粘守卫 kt·\|ds\|≤μΔN→θ=1（守卫边界与分支式解析连续，dτ 两侧均 = kt·ds）；峰/谷转折点连续追踪；带符号标量骨架 + 锁定加载方向 e₀；**反向 AD 守卫 MD_TH3_FLOOR=1e-6**：θ=th3^⅓ 的伴随 ⅓·th3^(−2/3) 在 th3→0(gross-sliding)发散，裸标量无 warp length 守卫，地板于 fp32 ulp(1.0)≈1.2e-7 之上→前向<1ulp(被 Coulomb cap 吸收)、伴随有界≈3.3e3；E 流 G-review 验，E-13/diff_feasibility 登记） | simtalks/sim.py `contact_response` MD 分支 | PUBLIC | 分支理论：Mindlin & Deresiewicz 1953；Cattaneo-Mindlin 加载闭式 + Masing 倍二卸载（教科书结果，V&V 以闭式曲线为解析锚，test_t0_4_md 含分母判别测试）；DEM 增量形态：Thornton & Randall 1988（经 DEM 接触模型综述 arXiv:2509.07461 Eqs.2-4 转述）；力增量 ±μ(1−θ)ΔN 自 TR 位移式反解（滑移环 traction∝μp 论证自洽）。**θ³ 内的 μΔN 修正项省略**：O(dt) 小量（dt→0 消失，V&V dt 收敛研究确认），其符号语境无法跨源锁死——诚实取瞬时 N 形式。对标：Kharaz 2001（Chung & Ooi 2011 数字化）全角域，见已知限制 | 06-11 |
| 31 | 两相瞬态流体求解器（3D MAC）：局部平均不可压 N-S（Model A 压力分裂，ε 步内冻结）；分步法 FTCS 预测（含重力）→ **Patankar 点隐式曳力** u\*\*=(u\*+dtKv_p)/(1+dtK)（无条件稳定，K=β/(ρ_f·ε) 面值）→ 变系数投影 ∇·(ε∇p)=(ρ_f/dt)∇·(εu\*\*)（#25 变系数 GMG，出口 top_open Dirichlet p=0 非奇异）→ 校正；流化床柱 BC：入口 Dirichlet v=u_s、出口零梯度+压力锚、四侧 free-slip（保准1D 精确解为 V&V 锚）；β 场每步由 Gidaspow 闭合重建（slip 速度含 v_p；闭合常数读 #32 的共享 params 块——E-INFO-1；Wen-Yu 预消去式——E-INFO-2） | simtalks/fluid/two_phase.py | PUBLIC | Anderson & Jackson, I&EC Fund. 6 (1967)；Patankar, *Numerical Heat Transfer and Fluid Flow* (1980) 点隐式源项；Gidaspow (1994)；Harlow & Welch (1965)；Chorin (1968)。V&V T0-15（参考仅共享闭合公式，不共享求解路径）：准1D 精确性（u,w<1e-10·u_s，ε·v=u_s 全柱 <1e-6）；全柱压力剖面 vs 解析模型细网格积分 <2%；**Umf：解算器二点二次拟合根 vs 积分+二分独立参考 <2%**（500μm 玻璃珠/水 Umf≈3.9mm/s 量级正确）；Patankar 实证 dt/τ_drag>10 仍稳收敛 | 06-11 |
| 32 | 双向 unresolved CFD-DEM 耦合：**hash-grid gather P2G**（流体胞中心定序遍历颗粒、atomic-free（fp 全 gather，仅诊断计数用 int 原子）、位级可复现）孔隙率+体积加权颗粒速度场 → 子循环流体步（dt_CFD=n_sub·dt_DEM）→ G2P 每颗粒力 F=βF·V_p·(u_f−v_i)−V_p∇p（压力梯度力含浮力，set-II）经 FieldPlugin post_force；**βF=β/(1-ε) 乘法等价形式**（两支解析约去 (1-ε)，无分母——G-6）；**CIC 三线性双向体积分割**（位置连续权重，超越 PCM——晶格整层同步跨胞下 PCM 致 ε 阶跃冲击压力场）；闭合级动量守恒（流体经 (ε,v_p) 看到与颗粒同一 Gidaspow 闭合）。**E-INFO-1**：G2P 与流体侧 β 读同一 params 块（标定一致）；**E-INFO-2**：Wen-Yu 预消去式 βF=18μ/d²(1+0.15·Re^0.687)ε^-2.65（消 24/Re·speed 的 fp32 伴随相消，案例 4b 曳力反解叶子前置） | simtalks/coupling/fluid_dem.py | PUBLIC | Tsuji, Kawaguchi & Tanaka, Powder Technol. 77 (1993) 子循环 DEM-CFD 范式；Gidaspow (1994)；Anderson & Jackson (1967) set-II 力分解；CIC 映射 Zhu et al. CES 62 (2007) 综述。V&V T0-17：P2G 晶格解析精确（fp32 累加级）+ 双独立构建位级一致；稀极限单球悬浮（Wen-Yu ε→1 解析退化 SN 单球曳力+静水∇p=浮力）：u_s=v_t 悬浮 0.3s 漂移 <3d、残速 <5%v_t、Re 诊断 ±10%；小流化床全局力平衡（512 球 2×Umf：颗粒真动 + 时均超额压降=床浮重/面积）。Showcase 案例2 T0-18：medium 床（2048球）Δp-u_s 扫描复现 Ergun 固定床线/Umf 拐点/流化平台=床浮重（0.1% 闭合）+ sub-Umf 近静 + 双跑位级 | 06-11 |

- **PBC v1 限制**（T0-15）：仅位置回卷；**跨周期面的接触对不生效**（hash-grid 不跨界搜索，
  需 ghost 颗粒机制，已入 BACKLOG）。当前适用：稀疏流/单颗粒回卷场景；不适用：跨界密集接触。

## 已知模型限制（非溯源，供后续改进）

- **HM no-slip 在近法向入射高估切向恢复系数**（T0-4，入射角<9°）→ **已修 06-11**：
  `model="hertz_md"`（provenance #29，opt-in，默认 hertz/linear 路径不变）。
  修后（dt/4）：θ=2.24° e_t 1.0→0.878（Kharaz 0.7965，no-slip 误差修掉 62%）；
  θ=4.22° 1.0→0.819（0.7463，修掉 72%）；θ≥9° 全曲线 RMS 0.017（优于 no-slip gate 0.03）；
  gross-sliding 解析、负回弹窗均保持。
  **残余限制（hertz_md v1）**：①集总单 θ 近似分布式微滑环带（Maw 理论）→ 2-4° 仍高估
  ~+0.08（文献注明 <20° 实验散布本身强，材料瑕疵所致）；②单层转折点记忆（无嵌套环栈，
  TR1988 同款近似）；③方向快速旋转时分支因子退化为加载近似（锁定 e₀ 设计）；
  ④energy() 不计 MD 切向弹性能（路径依赖，同 bond PE 口径）。
  Kharaz 数据来源：Kratos benchmark4（Chung & Ooi 2011 数字化），DIGITIZED 级。

| 30 | 势能审计补全：①bond 弹性 PE ½F²/k(轴/剪/扭/弯，线弹性精确)②液桥毛细 PE U=−∫_S^{Sc}F dS(简化 Willett 力的解析原函数，∫dS⁺/(1+2.1S⁺+10S⁺²)=(2/√D)atan((20S⁺+2.1)/√D)、D=4·10−2.1²=35.59；保守单值精确)③MD 切向 PE ½\|T\|²/kt(no-slip 极限精确，部分滑移近似) | simtalks/sim.py `compute_bond_energy`/`capillary_pe`/`contact_elastic_pe`、`energy()` | PUBLIC | ½F²/k 与保守势 U=−∫F dS 为经典力学（线弹簧储能、势能定义）；液桥力溯源见 #19，其解析积分为标准 arctan 型不定积分；MD 见 #29。诚实标注：bond/液桥精确、MD 切向为部分滑移近似（energy() docstring + 代码注明）。**只动诊断路径(energy/compute_energy/新 PE kernel)，前向力计算零改动**。V&V test_energy_audit.py 8 项：每项独立解析锚（bond ke+pe=KE₀ 守恒 + ½fn²/k 公式；液桥 PE vs 力梯形积分 + F=−dU/dS + 释放 KE=−ΔU；MD no-slip 极限）。仅 particle-particle 液桥（同 #19 v1 范围） | 06-11 |

### F0/F1 — 显式动力学 FEM + DEM→FEM 耦合（solid 线，feat/solid 分支）

> ✅ **编号 #33-#38 已由主线 A 随 feat/solid 合并定案**（merge `36ddcd5`，2026-06-13）。
> 保留 #33-#38（renumber 会破坏 #37/#38 对 #8/#20/#32 的交叉引用及代码 `# provenance` 注释）。
> #33-#36 = F0（Tet4/Hooke/lumped mass/central diff）；#37 = F1（FemCoupler 单向）；
> #38 = F2（FemCoupler 双向，owned-mesh 写回，零 sim.py）。均公开教科书，状态 `PUBLIC`。
>
> **该遗留债已消解（feat/fields 已 merge main，2026-06-13）**：C 流 CFD-DEM 流体 provenance
> 随 feat/fields 合并定案——#31=two_phase、#32=fluid_dem(CFD-DEM) 采用 C 流当前正文（CIC 三线性
> 双向插值、E-INFO-1/2、Showcase 案例2 T0-18），编号沿用主线（#29=MD、#30=势能审计、#31/#32=C 流体），
> 无跨分支撞号。#37 正文引用的 "#32" 现指实际 fluid_dem 条目（已生效，不再悬挂）。

| # | 算法/技巧 | 所在模块 | 状态 | 公开文献 / 备注 | 登记日 |
|---|----------|---------|------|----------------|--------|
| 33 | Tet4 线性四面体（常应变 B：常量形函数梯度 ∇N_a，由参考坐标解出；正体积 V_e=\|det\|/6；张量形态内力 f_a=V_e·σ·∇N_a，避 Voigt） | simtalks/solid/fem_explicit.py | PUBLIC | Hughes《The Finite Element Method》1987；Zienkiewicz & Taylor；Cook《Concepts and Applications of FEA》。∇N 由 Je⁻¹（重心映射）独立推导；金标准（scripts/fem_ref.py）以插值矩阵 [1,x,y,z] 解逆独立复算，patch test 双实现 fp64 机器精度（~1e-15）+ fp32 机器精度（~3e-6）交叉验证 | 06-13 |
| 34 | 各向同性线弹性 Hooke（Lamé μ=E/2(1+ν)、λ=Eν/((1+ν)(1−2ν))；σ=λtr(ε)I+2μ ε 张量形态） | simtalks/solid/fem_explicit.py | PUBLIC | 标准连续介质力学（教科书）；C² 连续无屈服面（G-4） | 06-13 |
| 35 | lumped mass（体积均分对角化 m_node=Σ ρV_e/4） | simtalks/solid/fem_explicit.py | PUBLIC | Hughes 1987 ch.7；Belytschko《Nonlinear FE》ch.6 | 06-13 |
| 36 | central difference 显式积分（leapfrog：v+=dt·a，x+=dt·v；m_inv 预存只乘 G-6；双缓冲读旧写新 G-3）+ CFL 稳定界（元素特征值真界 2/√(λ_max(M⁻¹K)) + 阻尼限 2·m_node/c） | simtalks/solid/fem_explicit.py | PUBLIC | Belytschko ch.6；Hughes ch.9；Courant-Friedrichs-Lewy；Fried（元素谱半径界全局界）。V&V F0：弹性杆纵波速 ν=0 c=√(E/ρ) 实测 2.07%（lumped 偏低，收敛）；同步速度能量漂移 <1e-3 | 06-13 |
| 37 | DEM→FEM 单向耦合一致节点载荷（颗粒-面接触力按三角重心坐标分配到 FEM 表面 3 节点，Σw=1 力守恒精确；atomic-free per-particle stage→per-node 定序 reduce；FEM/DEM 时标错位子循环；单向不写 DEM mesh） | simtalks/coupling/particle_fem.py `FemCoupler` | PUBLIC | 一致节点载荷/面载荷形函数加权为标准 FEM 做法（Hughes）；重心坐标插值为标准几何；最近点查询 Warp mesh_query_point_no_sign（Apache 2.0，同 #8）；atomic-free staging+定序 reduce 镜像 #20/coupling_mesh_feedback（本实现独立设计）；子循环为 CFD-DEM 通行（Tsuji 1993，#32）。V&V F1：力守恒精确(Σ节点力=Σ接触反作用)、重心分配 vs 独立 numpy fp64 逐节点 3.6e-8、压缩沉降 FEM-only vs δ=FH/(EA) <5%、单向 DEM mesh 字节不变。**双盲交叉腿修正**：原误用 Warp mesh_query (u,v) 当 (1-u-v,u,v) 重心（约定不符），改为 cp+顶点显式算重心 | 06-13 |
| 38 | DEM⇄FEM 双向耦合（FEM 变形后表面顶点写回 DEM mesh + BVH refit，下一步接触变形几何；owned-mesh 机制，零 sim.py 改动） | simtalks/coupling/particle_fem.py `FemCoupler(bidirectional=True)` `_fem_to_skin` | PUBLIC | 可变形网格边界=顶点驱动 DEM mesh（mesh #8/9 + owned-mesh 机制 #20 的复用）；coupler 写 msh.points+refit 镜像 ParticleMbdCoupling skin（已合并机制）；F2 复用此机制零 sim.py 核心改动。V&V F2：颗粒骑变形面下沉(F2−F1 沉降=表面挠度 δ rel 0、力=mg)、mesh 回写 vs FEM 节点 <1e-5、F1(mesh 字节不变) vs F2(变形>5e-5)差异、力守恒、bidirectional=False 回退 F1、**git diff sim.py 零改动**。v1 限制：表面变形速度反馈近似 0（DEM 接触只支持刚体 mesh 速度，per-vertex 速度需改 sim.py，backlog） | 06-13 |

> **本实现独立设计点**（非借鉴，登记备案）：①张量形态内力 f_a=V_e·σ·∇N_a（非 Voigt B 矩阵）；
> ②atomic-free node-centric gather 装配（per-element 出力 → per-node 经 CSR 关联表定序累加，
> 位级确定，同 thermal #24「per-particle 免原子」风格）；③构造时坐标重心化消 fp32 远原点抵消
> （∇N/体积/质量平移不变，positions() 还原绝对，同 mw_point 相对坐标技巧 #8）。

（后续条目按合并顺序追加；`LEGACY-NO-PUBLIC-REF` 条目每周汇总给 Rui。）
