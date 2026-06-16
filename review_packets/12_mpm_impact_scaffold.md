# Review Packet ⑫ — MPM impact solver: plan + Phase-0 MVP (working)

> 分支 `auto/12-mpm-impact`(off main)。**状态:构思(Codex)+ 规划(`docs/MPM_PLAN.md`)+ Phase-0 MVP 实现并验证(7 测试绿,Codex 交叉审)。** 对应 Rui 06-15 新方向(高速冲击/弹体侵彻),Rui 确认走 MPM + 跟 Codex 协作。

## 做了什么

- **`docs/MPM_PLAN.md`**:方法选定 MPM(APIC/MLS-MPM + 多材料网格接触 + 损伤点;否决 FEM-erosion/SPH/peridynamics 附理由)、复用 vs 新增、**5 阶段计划**、难点/风险。
- **`simtalks/solid/mpm_impact.py`**(Phase-0 **可运行**):
  - `MpmMaterial`:E/nu → Lamé + P 波速 + CFL dt。
  - `j2_radial_return`:单点 J2 径向返回(numpy 金标准,供未来 Warp 本构复现)。
  - **MLS-MPM 核心(Warp kernel)**:`_mpm_p2g`(APIC + Neo-Hookean Kirchhoff 应力作 affine 力)/ `_mpm_grid_update`(动量→速度+重力)/ `_mpm_g2p`(APIC affine + 平流 + 更新 F)/ `_quad_weights`(二次 B 样条)。`MpmImpact` 管理网格+粒子、`seed_block` 撒点、`step`、诊断(动量/质量/动能)。
- **`tests/test_mpm_impact.py`**:**7 passed**。

## Gate 证据(Phase-0 三关全过)

| gate | 结果 |
|---|---|
| **动量守恒**(均匀平移 P2G→grid→G2P)| rel drift **6e-8**;质量精确守恒 ✅ |
| **弹性波速**(ν=0,Riemann 速度阶跃测波前)| 测得 31.0 vs 解析 √(E/ρ)=31.6,**err ~2%**(<5% 目标)✅ |
| **单点 J2 径向返回** vs numpy 金标准 | 返回屈服面/保体积/保偏方向/幂等 ✅ |
| 材料 Lamé + 波速推导 | ✅(Al ~6.2km/s sanity)|
| Codex 跨模型审 MLS-MPM 实现 | 见提交记录(权重/affine/Dinv/F 更新/APIC)|

## 人工校验清单(给 Rui)

- [ ] 认可 MPM 方法选型 + 5 阶段计划 + Phase-0 实现。
- [ ] **下一步 Phase 1**:Taylor bar impact(rigid wall + J2/Johnson-Cook),把 numpy J2 金标准接进 Warp 本构。
- [ ] 已知限制(诚实):弹性波速测试用 ν=0 解耦侧向约束(一般 ν 需正确约束 BC);Neo-Hookean 弹性、无塑性/损伤/接触(后续阶段);诊断未更新体积 J。

相关:[[project_explicit_dynamics]]。
