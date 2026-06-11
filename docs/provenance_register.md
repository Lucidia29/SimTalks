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
| 1 | hash-grid 空间哈希邻居搜索 | demcore/sim.py | PUBLIC | 标准方法；Warp 内置基础设施（Apache 2.0） | 06-09 |
| 2 | 线性弹簧-阻尼 / Hertz 接触 | demcore/sim.py | PUBLIC | Cundall & Strack 1979; Johnson 1985 | 06-09 |
| 3 | Mindlin 切向历史弹簧 + 摩擦锥投影回缩 | demcore/sim.py | PUBLIC | Mindlin & Deresiewicz 1953; Cundall & Strack 1979; Luding 2008（投影做法亦见旧代码经验点#3，公开文献已覆盖） | 06-10 |
| 4 | EPSD 滚动阻力（弹簧+饱和帽） | demcore/sim.py | PUBLIC | Ai, Chen, Rotter & Ooi 2011 | 06-10 |
| 5 | 每颗粒固定槽位接触历史表（双侧独立弹簧免原子操作） | demcore/sim.py | PUBLIC | GPU DEM 通行做法（如 Govender et al. Blaze-DEM 系列公开描述）；本实现细节为独立设计 | 06-10 |
| 6 | 材料对组合规则（E*/G* 串联、摩擦取小、阻尼几何平均） | demcore/sim.py `_pair_tables` | PUBLIC | Johnson 1985；DEM 通行做法 | 06-10 |
| 7 | Rayleigh 时间步判据 / 线性接触半周期时间步 | demcore/sim.py `stable_timestep` | PUBLIC | Li, Xu & Thornton 2005；O'Sullivan & Bray 2004；标准公式 | 06-10 |
| 15 | 多球团簇刚体动力学（四元数姿态、体坐标 Euler 方程含陀螺项、成员散射） | demcore/sim.py clump_* kernels | PUBLIC | 刚体动力学标准方法（Goldstein 经典力学）；multi-sphere DEM 通行做法（Favier et al. 1999） | 06-11 |
| 8 | 三角网格边界接触（最近点查询，face/edge/vertex 统一处理） | demcore/sim.py mesh block | PUBLIC | 最近点-球接触为 DEM-mesh 通行做法；Warp BVH 最近点查询（Apache 2.0）；几何法向 (center-cp)/d 为标准构造 | 06-10 |
| 9 | 网格边界刚体规定运动（接触点表面速度 v+ω×r） | demcore/sim.py `_advance_mesh` | PUBLIC | 刚体运动学标准公式 | 06-10 |
| 10 | 半径生长法体积填充（生长+松弛至 jamming） | demcore/generate.py `pack_box` | PUBLIC | Lubachevsky & Stillinger 1990 方法族；He, Ekere & Cai 1999 | 06-10 |
| 11 | 注入器（盘面源、栅格出生防重叠、批间隔保间距） | demcore/generate.py `DiskInjector` | PUBLIC | 工程常规设计；需求语义来自 feature_inventory（L1 知识级） | 06-10 |
| 12 | 周期边界 v1（位置回卷+周期轴禁壁） | demcore/sim.py integrate | PUBLIC | 标准做法 | 06-10 |
| 13 | 平行键 BPM（轴/剪/扭/弯增量更新 + 最大应力断裂判据；剪切/弯曲矢量共旋 θ=cross(n,v_cen)/dist + n·(w_mean·n)） | demcore/sim.py `bond_forces` | PUBLIC | Potyondy & Cundall, IJRMMS 41 (2004)；共旋（剪切随轴倾转+绕 n 扭转旋转）为 BPM/共旋梁通行做法，标准刚体矢量随体旋转（06-11 补共旋项，原仅平面投影） | 06-10 |
| 14 | 全局粘性阻尼（准静态松弛） | demcore/sim.py `integrate` | PUBLIC | DEM 通行做法；仅用于静力松弛，动力学验证算例不启用 | 06-10 |
| 16 | 粒径分布采样（均匀/截断正态/对数正态；解析窗口质量预核验 + 拒绝采样截断，数量基） | demcore/psd.py | PUBLIC | 标准统计学；对数正态 PSD 为粉体教科书做法（Allen, Particle Size Measurement）；拒绝采样而非 clip，避免边界质量堆积（需求语义来自 feature_inventory 经验点13，L1 知识级） | 06-10 |
| 17 | 多分散指定半径填充（比例尺度生长 s·r_i → s=1，jamming 时响亮失败） | demcore/generate.py `pack_poly` | PUBLIC | Lubachevsky & Stillinger 1990 生长法天然支持任意尺寸混合；He, Ekere & Cai 1999；与 #10 同族，绝对半径语义为本实现独立设计 | 06-10 |
| 18 | 工厂持续生成（质量流率配额逐颗粒扣减、[start,end] 调度窗口、own-source 出域回收 REMOVED 位） | demcore/generate.py `DiskInjector`、demcore/sim.py REMOVED | PUBLIC | 工程常规设计；质量流率/调度需求语义来自 feature_inventory §2.1（L1 知识级）；回收语义为稳态输送的标准做法，own-source 限制为本实现独立设计（保出生无重叠+不碰键合） | 06-10 |
| 19 | 简化 Willett 液桥毛细力（无量纲力拟合 F*=cosθ/(1+2.1S⁺+10S⁺²)、Willett 有效半径 R=2rᵢrⱼ/(rᵢ+rⱼ)、断裂距离 S_c=(1+θ/2)(V*^⅓+V*^⅔/10)R） | demcore/sim.py `capillary_willett` | PUBLIC | 力拟合：Willett, Adams, Johnson & Seville, Langmuir 16 (2000) 9396；断裂距离：Lian, Thornton & Adams, JCIS 161 (1993) 138。两公式经两个独立公开源交叉核对（MercuryDPM arXiv:2411.02042 实现 + 文献检索一致）。v1 限制：无状态 pendular 正则（每对 S_c 内近邻均视为已成桥，不追踪成桥-断裂滞回）、仅 particle-particle（不含颗粒-壁/网格毛细）、energy() 不含毛细势能——均为本实现 v1 范围，已在代码与 BACKLOG 注明 | 06-11 |
| 20 | 最大坐标系多刚体动力学：约束方程（spherical/dot-1/dot-2 基元组装 revolute/prismatic）、加速度级 Lagrange 乘子、角度驱动约束 | demcore/mbd/ | PUBLIC | Nikravesh《Computer-Aided Analysis of Mechanical Systems》1988（ch.6-7 基元约束及其 γ 二阶导）；Haug《Computer Aided Kinematics and Dynamics of Mechanical Systems Vol.1》1989（驱动约束）；公式按教科书独立重推导 | 06-11 |
| 21 | Baumgarte 约束稳定化（加速度级 2αΦ̇+β²Φ 反馈） | demcore/mbd/kernels.py `mbd_assemble` | PUBLIC | Baumgarte, Comput. Methods Appl. Mech. Eng. 1 (1972) | 06-11 |
| 22 | Schur 补约束求解（M 块对角 → S=JM⁻¹Jᵀ 稠密 LU 部分主元 + 对角正则处理一致冗余约束） | demcore/mbd/kernels.py `mbd_schur/mbd_solve` | PUBLIC | 标准数值线性代数（Golub & Van Loan）；MBD 中为通行做法（Nikravesh 1988） | 06-11 |
| 23 | MBD 解析参考解（大摆角椭圆积分周期 AGM 求 K、曲柄滑块闭式运动学、复摆双摆广义坐标方程+RK4） | scripts/mbd_ref.py | PUBLIC | 经典力学教科书（Goldstein; Meirovitch）；AGM 求 K 见 Abramowitz & Stegun §17.6 | 06-11 |

- **PBC v1 限制**（T0-15）：仅位置回卷；**跨周期面的接触对不生效**（hash-grid 不跨界搜索，
  需 ghost 颗粒机制，已入 BACKLOG）。当前适用：稀疏流/单颗粒回卷场景；不适用：跨界密集接触。

## 已知模型限制（非溯源，供后续改进）

- **HM no-slip 在近法向入射高估切向恢复系数**（T0-4，入射角<9°）：当前 Mindlin 切向模型为
  增量 no-slip 弹簧，缺少完整 Mindlin-Deresiewicz 部分滑移加载历史。表现：θ≈2-4° 时 e_t≈1.0
  而 Kharaz 实验≈0.79。gross-sliding 区（θ≥9°）吻合 RMS≈1%。文献（arXiv:2509.07461 综述）确认
  各接触模型仅在 gross-sliding 区一致。改进项：实现完整 MD 模型或 Tsuji 积分型切向律 →
  [[BACKLOG]] 已记。Kharaz 数据来源：Kratos benchmark4（Chung & Ooi 2011 数字化），DIGITIZED 级。

（后续条目按合并顺序追加；`LEGACY-NO-PUBLIC-REF` 条目每周汇总给 Rui。）
