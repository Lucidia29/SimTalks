# SimTalks DEM 求解器 — 能力清单

> 基于代码梳理(2026-06-15),非印象。引擎核心 `simtalks/sim.py`(`DemSim`),
> 对外可声明面 `simtalks/schema.py`(`Scene`),执行 `simtalks/runner.py`。
> 目的:对现有能力"心里有数",据此规划做/不做。

## ✅ 已有能力

### 接触力学核心
- **接触模型**(`schema.ContactModel`,`sim.contact_response`):
  - `linear` — 线性弹簧-阻尼
  - `hertz` — Hertz 法向 + Mindlin no-slip 切向
  - `hertz_md` — Hertz + Mindlin-Deresiewicz partial-slip 切向历史(降低近法向斜碰切向恢复过预测)
- **滚动阻力**(`sim.py:317`):`epsd`(弹塑性弹簧+饱和,默认)/ `cdt`(常定向力矩,EDEM "standard rolling friction" 对齐,`auto/09`)
- **滑动摩擦**:Coulomb |**法向阻尼**:Tsuji/EDEM 标准式(`restitution`→β,`auto/10` 修正)|**切向阻尼** `ct`
- **积分**:辛欧拉;自动 dt(Rayleigh 比例)`solver.dt="auto"`;全局阻尼 `global_damping`(准静态)
- **平台**:NVIDIA Warp,GPU,fp32 生产;CPU 回退

### 颗粒形状与级配
- **球形单颗粒**(基本单元)
- **多球 clump**(刚性多球聚合,`schema.ClumpParticles`):内置 dumbbell/linear/triangle/tetrahedron + explicit 自定义 → **非球形的多球近似**
- **粒径分布 PSD**(`SizeDistribution`):fixed / uniform / normal / lognormal;数量基 or 质量基

### 键合与破碎
- **平行键 parallel bond**(`schema.Bonds`,`sim.bond_forces`):法/切/扭/弯弹性;**拉强度 `sigma_c` + 剪强度 `tau_c` → 键超限即断**(`sim.py:887`)
  - = **粘结团聚体破碎 / 胶结固体断裂**(cohesive solids、岩石/团粒断裂)
  - ⚠️ 注意:这是**键合体破碎**,**不是单颗粒破碎**(见"未有")

### 湿 / 热 / 场(插件式 `core/plugins.py FieldPlugin`)
- **液桥**(`sim.capillary_willett`,简化 Willett):毛细内聚 → 湿/内聚颗粒、pendular bridge
- **接触热传导**(`fields_thermal.py ThermalField`):per-particle 温度,接触斑导热 + 界面热阻

### 边界与生成
- **AABB 箱壁**;**周期轴**(v1 仅 wrap 位置);**开放面 outflow**(`domain.open_faces`,EDEM 式离域删除 + 计数)
- **STL 三角网格边界**(`schema.MeshBoundary`):静止 + 运动(平移 `velocity` / 旋转 `omega`+`pivot`)
- **disk 工厂注入**(`schema.PourInjector`):rate 或 mass_rate;`recycle` 稳态输送
- **mesh broad-phase 门控**(`auto/11`,opt-in):占用体素跳过远端 BVH 查询,物理 bitwise 不变

### 多物理耦合(`coupling/`)
- **CFD-DEM**:`fluid_dem` + `porous_drag`(多孔曳力)+ FieldPlugin
- **FEM-DEM**:`particle_fem`(颗粒↔可变形固体)
- **MBD-DEM**:`particle_mbd`(颗粒↔多体机构)
- 经 `core/couplers.py`(mesh↔外部求解器反作用力 staging)

### 可微 / 标定 + 工程化
- **可微标定**(G-line 4 family:CFD-DEM / DEM-FEM / DEM-contact / MBD):`compute_gradient` / `run_calibration`(LM 阻尼 + box projection)
- **输出**:VTP、HDF5(`h5io`)、能量审计(动/势/接触/液桥/键/重力)、agent 可读 report(无声截断警告)

## ❌ 未有(及对印象的更正)

| 缺项 | 状态 | 备注 |
|---|---|---|
| **真多面体颗粒** | ❌ | 仅多球 clump 近似;无多面体接触检测 — **印象正确** |
| **单颗粒破碎 / crushing** | ❌ | 单颗粒不碎;但**键合团聚体会断** — **印象半对** |
| superquadric / 其他非球基元 | ❌ | — |
| 干粘附(JKR / DMT) | ❌ | 仅液桥湿粘 |
| 周期边界**跨界接触** | ❌ | v1 仅 wrap 位置,不跨界算接触力 |
| 静电 / 磁、磨损(wear)、coarse-graining/parcel | ❌ | — |

## 规划判断(做 / 不做)

护城河 = **agent-native + 可微**,不是功能对标 EDEM/Rocky。据此:

1. **多面体颗粒** — GPU 多面体接触检测是大工程,商业软件已成熟。**建议缓**,除非具体应用(碎石/块石/异形料)硬拉动;clump 覆盖大多非球需求。"重而不差异化"。
2. **单颗粒破碎** — 细分(粉磨 comminution),通常配 population balance,独立建模层。键合体破碎已覆盖"胶结物断裂"。**建议缓**,除非瞄准磨机类应用。
3. **若要补,优先级更高的**(仍应由落地场景拉动,非为对标):
   - 周期**跨界接触**(RVE/微观力学、剪切盒标定常需)
   - 干粘附 **JKR**(细粉、药粉)
   - 热已有,可深化(对流/辐射、热-力耦合)
4. **差异化方向**(贴护城河,优先):把现有能力的**可微面**做深、agent-native 工作流、多物理耦合的稳健化 —— 而非补"重资产"功能。

**一句话**:DEM 核心已相当完整(接触/滚阻/键合破碎/湿/热/PSD/clump/移动网格/三场耦合/可微);真缺的是**多面体 + 单颗粒破碎**,二者"重而不差异化",**按应用需求决定,不默认做**。

---
相关:`docs/GUIDE.md`(操作+架构)、`docs/MPM_PLAN.md`(显式动力学新方向)。
