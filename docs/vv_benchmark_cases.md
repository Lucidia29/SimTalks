# 新一代颗粒仿真系统 — V&V 基准算例清单（v0.1 草案）

> 定位：本清单是新系统的**第一份设计文档**，先于任何 kernel 代码。
> 三重作用：
> 1. **Agent 修改门禁**——任何（人或 agent 发起的）代码修改必须通过对应层级算例才能合入；
> 2. **求解器质量回归**——精度与性能的持续基线；
> 3. **独立实现证据**——所有对标基准均来自公开文献，开发过程记录可证明实现独立性。
>
> 纪律：所有算例的物理对标值**只引用本清单所列公开文献**，不得引用任何内部代码、内部测试数据或未公开文件格式。
> 所有算例输入用新系统的声明式场景 Schema 编写——算例库同时就是 API 的验收规范。

---

## 分级与触发策略

| 层级 | 性质 | 总时长目标 | 触发时机 |
|------|------|-----------|---------|
| T0 | 单元验证（解析解/守恒律） | < 60 s（GPU 单卡） | 每次提交（agent 修改的硬门禁） |
| T1 | 系统验证（实验/经验关联式） | < 30 min | 每日 + 任何物理模型变更 |
| T2 | 性能与规模 | 1–8 h | 每周 + 发版 |
| T3 | 工业验证 | 按需 | 里程碑 |

通过判据全部写成自动化断言（数值容差），禁止人工目视判定进入门禁链路。

---

## T0 — 单元验证（Verification，解析解对标）

| 编号 | 算例 | 验证对象 | 对标基准（公开来源） | 通过判据 |
|------|------|---------|---------------------|---------|
| T0-1 | 单球自由落体/抛体 | 时间积分器 | 解析运动学 | 相对位置误差 < 1e-10（double） |
| T0-2 | 球-平面法向碰撞（线性弹簧-阻尼） | 法向接触模型、阻尼-恢复系数关系 | e–η 解析关系（Schwager & Pöschel 2007） | e 误差 < 0.5% |
| T0-3 | 两球 Hertz 正碰 | 非线性法向刚度 | 接触时间与最大重叠解析解（Hertz 1882; Johnson 1985） | 均 < 1% |
| T0-4 | 球-平面斜碰撞 | 切向模型（Mindlin-Deresiewicz 简化） | Maw-Barber-Fawcett 理论；Kharaz et al. 2001 实验反弹角曲线 | 曲线 RMS 偏差 < 5% |
| T0-5 | 斜面静摩擦临界角 | 滑动判据 | tan θc = μs | 临界角误差 < 0.5° |
| T0-6 | 斜面滚动启动与稳态 | 滚动阻力模型 | Ai et al. 2011 各模型基准工况 | 按该文各工况判据 |
| T0-7 | 无阻尼弹性多球系统 | 能量审计（通用不变量） | 能量守恒 | 相对漂移 < 1e-6 / 1e4 步 |
| T0-8 | 无外矩自旋系统 | 角动量守恒 | 守恒律 | 相对漂移 < 1e-8 |
| T0-9 | Bonded 悬臂梁静挠度 | bond 刚度（BPM） | Euler–Bernoulli 解析（Potyondy & Cundall 2004 框架） | 细长梁挠度误差 < 2% |
| T0-10 | Bonded 梁三点弯断裂 | bond 强度/断裂判据 | 与单轴标定结果的自洽性 | 断裂载荷自洽 < 5% |
| T0-11 | 两球接触热传导 | 热管模型 | Batchelor & O'Brien 1977 接触热导 | < 1% |
| T0-12 | 一维颗粒链热传导 | 热场系统行为 | 1D 连续介质解析解 | 稳态温度分布 < 2% |
| T0-13 | 时间步收敛阶 | 积分格式 | 理论收敛阶（含 Rayleigh 时间步合理性） | 收敛斜率符合标称阶 |
| T0-14 | 多面体-平面静置/球-多面体接触点 | 非球形几何接触（GJK/EPA 等） | 解析几何 | 穿透 < 容差，静置不漂移 |
| T0-15 | 周期边界单球穿越 | PBC | 解析 | 动量/能量逐位不变 |
| T0-16 | 确定性双跑（同 seed） | 可重复性（agent 门禁先决条件） | 自身 | 单卡位级一致或统计量一致（声明其一） |

## T1 — 系统验证（Validation，实验与经验关联式对标）

| 编号 | 算例 | 验证对象 | 对标基准（公开来源） | 通过判据 |
|------|------|---------|---------------------|---------|
| T1-1 | 玻璃珠堆积休止角 | 摩擦+滚阻的集成准静态行为 | Zhou et al. 2002 实验与关联式 | ±3° |
| T1-2 | 平底料斗卸料流率 | 密集流 | Beverloo 关联式（Beverloo et al. 1961; Nedderman 1992） | ±10%；D/d < 5 时呈堵塞 |
| T1-3 | 旋转滚筒流型 | 动态行为全谱 | Mellmann 2001 流型图；GDR MiDi 2004 | 流型分区正确；rolling 区动态休止角 ±3° |
| T1-4 | 单分散球随机密堆 | 填充算法+松弛 | RCP ≈ 0.64（Scott & Kilgour 1969） | 0.63–0.65 |
| T1-5 | 颗粒柱坍塌（granular column collapse） | 瞬态密集流 | Lube et al. 2004 / Lajeunesse et al. 2005 runout 标度律 | 标度指数与系数落入文献区间 |
| T1-6 | 筒仓壁压饱和 | 准静态长时应力 | Janssen 1895 解析 | 饱和压力 ±10% |
| T1-7 | 多面体颗粒休止角 | 非球形系统行为 | Höhner et al. 2012 等公开数据 | 与球形差值趋势正确，角度 ±5° |
| T1-8 | 单球流体中沉降（若含曳力模块） | drag law | Stokes 解析 / Schiller–Naumann | 终端速度 < 2% |
| T1-9 | Bonded 试样单轴压缩 | BPM 宏观标定链路 | Potyondy & Cundall 2004 标定方法学 | 模量/强度标定收敛、可重复 |

## T2 — 性能与规模（Benchmark & 回归）

| 编号 | 算例 | 目的 | 基线 | 判据 |
|------|------|------|------|------|
| T2-1 | 1e5 / 1e6 / 1e7 单分散球重力填充箱 | 吞吐量基线（particle-steps/s）与扩展性 | 自身历史基线；公开 GPU DEM 数据（Govender et al. Blaze-DEM 系列、LIGGGHTS 公开 benchmark）作参考 | 回归劣化 > 5% 即 fail |
| T2-2 | 粒径比 1:5 多分散填充 | 负载不均衡、邻居表退化 | 自身基线 | 同上 |
| T2-3 | 三角网格回转磨机（公开 liner 几何） | 复杂边界网格接触 + 功率验证 | Cleary 2001 磨机功率公开算例 | 功率 draw ±15%（兼具 T1 性质） |
| T2-4 | Bonded 块体冲击破碎 | 接触历史高密度场景 | 自身基线 | 吞吐与显存回归 |
| T2-5 | 1e6 球 × 1e6 步长时运行 | 显存泄漏、数值漂移、I/O 稳定性 | — | 显存平稳、无 NaN、能量行为合理 |
| T2-6 | 注入器持续注入/删除 | 动态颗粒数管理 | 自身基线 | 无碎片化退化 |

## T3 — 工业验证（里程碑制，列举备选）

- 转鼓混合均匀度（RSD 演化）对标公开实验（如 制药混合文献）；
- 螺旋输送机输送量-转速曲线；
- 流化床最小流化速度（需 CFD-DEM，对标 Ergun/Wen-Yu 公开关联式）——作为流体扩展的首个耦合算例。

---

## 执行规范

1. **先写算例，后写代码**：每个 T0 算例在对应物理模块实现前以 schema + 期望值形式入库（红灯先行）。
2. **门禁规则**：agent 发起的任何修改 → 编译 + T0 全绿才可合入；触碰接触模型 → 附加 T1 相关子集。
3. **报告产物**：每次运行生成机器可读结果（JSON：算例、版本、容差、实测值、通过/失败），供 agent 读取与解释。
4. **溯源**：每个算例文件头部注明对标文献的完整出处；过程证据（spec → 实现 → 验证）随提交历史留存。

## 文献清单（对标来源，均为公开出版物）

1. Cundall, P.A. & Strack, O.D.L. (1979). A discrete numerical model for granular assemblies. *Géotechnique*, 29(1), 47–65.
2. Johnson, K.L. (1985). *Contact Mechanics*. Cambridge University Press.
3. Schwager, T. & Pöschel, T. (2007). Coefficient of restitution and linear-dashpot model revisited. *Granular Matter*, 9, 465–469.
4. Maw, N., Barber, J.R. & Fawcett, J.N. (1976). The oblique impact of elastic spheres. *Wear*, 38(1), 101–114.
5. Kharaz, A.H., Gorham, D.A. & Salman, A.D. (2001). An experimental study of the elastic rebound of spheres. *Powder Technology*, 120(3), 281–291.
6. Ai, J., Chen, J.F., Rotter, J.M. & Ooi, J.Y. (2011). Assessment of rolling resistance models in discrete element simulations. *Powder Technology*, 206(3), 269–282.
7. Potyondy, D.O. & Cundall, P.A. (2004). A bonded-particle model for rock. *Int. J. Rock Mech. Min. Sci.*, 41(8), 1329–1364.
8. Batchelor, G.K. & O'Brien, R.W. (1977). Thermal or electrical conduction through a granular material. *Proc. R. Soc. Lond. A*, 355, 313–333.
9. Zhou, Y.C., Xu, B.H., Yu, A.B. & Zulli, P. (2002). An experimental and numerical study of the angle of repose of coarse spheres. *Powder Technology*, 125(1), 45–54.
10. Beverloo, W.A., Leniger, H.A. & van de Velde, J. (1961). The flow of granular solids through orifices. *Chemical Engineering Science*, 15(3-4), 260–269.
11. Nedderman, R.M. (1992). *Statics and Kinematics of Granular Materials*. Cambridge University Press.
12. Mellmann, J. (2001). The transverse motion of solids in rotating cylinders—forms of motion and transition behavior. *Powder Technology*, 118(3), 251–270.
13. GDR MiDi (2004). On dense granular flows. *Eur. Phys. J. E*, 14, 341–365.
14. Scott, G.D. & Kilgour, D.M. (1969). The density of random close packing of spheres. *J. Phys. D*, 2(6), 863.
15. Lube, G., Huppert, H.E., Sparks, R.S.J. & Hallworth, M.A. (2004). Axisymmetric collapses of granular columns. *J. Fluid Mech.*, 508, 175–199.
16. Lajeunesse, E., Monnier, J.B. & Homsy, G.M. (2005). Granular slumping on a horizontal surface. *Physics of Fluids*, 17, 103302.
17. Janssen, H.A. (1895). Versuche über Getreidedruck in Silozellen. *Z. Ver. Dtsch. Ing.*, 39, 1045–1049.
18. Höhner, D., Wirtz, S. & Scherer, V. (2012). A numerical study on the influence of particle shape on hopper discharge. *Powder Technology*, 226, 16–28.
19. Cleary, P.W. (2001). Charge behaviour and power consumption in ball mills. *Int. J. Mineral Processing*, 63(2), 79–114.
20. Govender, N., Wilke, D.N. & Kok, S. (2015–). Blaze-DEM GPU 系列论文（多面体 GPU DEM 性能公开数据）。
21. Mindlin, R.D. & Deresiewicz, H. (1953). Elastic spheres in contact under varying oblique forces. *J. Applied Mechanics*, 20, 327–344.
