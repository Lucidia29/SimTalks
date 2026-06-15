# Review Packet ⑫ — MPM impact solver: plan + Phase-0 scaffold

> 分支 `auto/12-mpm-impact`(off main)。**状态:构思(Codex)+ 规划(`docs/MPM_PLAN.md`)+ 起步(脚手架,2 个验证件绿)。物理 MPM transfer 留首个焦点 loop session。** 对应 Rui 06-15 的新方向(高速冲击/弹体侵彻),"不急、loop+Codex"。

## 做了什么(诚实:脚手架,非可用求解器)

- **`docs/MPM_PLAN.md`**:方法选定 MPM(APIC/MLS-MPM + 多材料网格接触 + 损伤点;否决 FEM-erosion/SPH/peridynamics 并附理由)、复用 vs 新增、**5 阶段计划**(每阶段机器可判 gate)、难点/风险。Codex 独立构思 + 我综合。
- **`simtalks/solid/mpm_impact.py`**(脚手架):
  - `MpmMaterial`:E/nu → Lamé(λ,μ)+ P 波速 c=√((λ+2μ)/ρ)+ CFL dt。**已验证**。
  - `j2_radial_return`:单点 von-Mises 完美塑性径向返回(纯 numpy)——**这是未来 Warp 本构 kernel 必须复现的金标准**(Codex Phase-0 gate #3)。**已验证**。
  - `MpmImpact.step`:MPM 主循环(reset→P2G→grid→G2P→constitutive)= **文档化 stub**(`NotImplementedError`,不假装能跑)。
- **`tests/test_mpm_impact.py`**:**5 passed**(材料/CFL/J2 弹性/J2 返回到屈服面/J2 幂等)+ **2 skipped**(动量守恒 + 弹性波速 = 下个 session 的 spec gate)。

## Gate 证据

| gate | 结果 |
|---|---|
| 材料 Lamé + 波速推导 | ✅(Al ~6.2km/s sanity)|
| J2 径向返回(返回屈服面/保体积/保偏方向/幂等)| ✅ 解析验证 |
| MPM transfer 动量守恒 / 弹性波速 | ⏭ skip(spec,下个 session 实现 P2G/G2P)|

## 人工校验清单(给 Rui)

- [ ] 认可 MPM 方法选型 + 5 阶段计划(`docs/MPM_PLAN.md`)。
- [ ] Phase-0 首个 artifact(elastic MPM wave + J2 point)作为下个焦点 loop session 的目标。
- [ ] 复用 `simtalks/solid/fem_explicit.py` 的 CFL/V&V 约定(Codex 指出已存在)。

相关:[[project_explicit_dynamics]]。
