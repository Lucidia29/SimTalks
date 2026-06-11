# MBD M0 验收单（给 Rui，30 分钟）

日期：2026-06-11 ｜ 流：D ｜ 分支：feat/mbd ｜ 范围：M0.1 核心 + M0.2 耦合下行
（M0.3 上行力回馈等 A 流 sim.py 写窗口，不在本单）

## 一句话
铰接 + 驱动刚体的 MBD 域已落地并通过全套解析 V&V；MBD 体可以驱动 DEM 网格边界
（替代规定运动），与既有 kinematic 路径等价到 1e-8 m（顶点）/1e-6 m（颗粒端到端）。

## 公式体系（30 秒版）
最大坐标系 + 加速度级 Lagrange 乘子 + Baumgarte 稳定化（Nikravesh 1988/Haug 1989/
Baumgarte 1972，溯源 #18-21）；fp64；semi-implicit Euler 与 DEM 同 dt；
Schur 补稠密 LU + 对角正则（平面机构一致冗余约束可解）；全 gather 无浮点原子加
——MBD 路径保位级确定性。关节库：revolute / prismatic / spherical / 角度驱动。

## 验收证据表（全部在门禁内自动跑，CPU）

| 算例 | 对照 | 判据 | 实测 |
|------|------|------|------|
| T0-M1 物理摆 θ₀=60°，10 周期 | 椭圆积分周期 4√(I/mgd)K(k) | <0.5% | **1.2e-6** |
| 同上能量漂移 | 守恒 | <1e-3 | ~1e-4 |
| T0-M2 恒速驱动摆 | 驱动力矩 λ vs mgd·sinθ(t) | RMS<1% | **2.1e-4** |
| T0-M2b 恒角加速度驱动（Baumgarte 关） | λ = I_axis·a 纯惯性力矩 | 相对<1% | **~1e-4** |
| T0-Mγ γ 白盒残差（无 Baumgarte） | γ vs 运动学 Φ̈ 有限差分 | 各行<1e-5 | **~1e-9** |
| T0-M3 曲柄滑块（闭环+冗余） | 滑块闭式 x(θ) | RMS/冲程<1e-4 | **1.5e-6** |
| 同上冲程端点 | l±r 精确值 | <1e-4 | 精确 |
| T0-M4 双摆 2s | 独立广义坐标 RK4（跨公式体系） | θ RMS<1e-3 rad | 绿 |
| T0-M5 转箱等价（含颗粒接触 2000 步） | MBD 驱动 vs kinematic 路径 | 顶点<5e-6 m | **1.1e-8** |
| 同上颗粒终态 | 同上 | <1e-5 m | 1.3e-6 |
| 约束漂移 ‖Φ‖∞ | Baumgarte 稳定水平 | <1e-6（dt=1e-4） | ~3.5e-7 |

对抗 review（codex_D02）：4 findings（诊断时刻错位/解绕 Nyquist/绑定首步速度/
fixed 体语义）全部确认并修复，含回归测试；γ 公式经 1000 随机样本独立数值对照。

A 流独立 review（5 维对抗，18 findings/13 确认）：**GO，0 blocker**。主线"V&V 测试比
验收数字弱"已闭环——补两条 HIGH：T0-Mγ 白盒钉死 γ（变异验证翻 Coriolis 符号该测试挂、
T0-M3 仍过），T0-M2b 钉死驱动惯性支；两条 MEDIUM：Baumgarte 增益守卫（α·dt>0.5 响亮
raise）、驱动 accel 解绕守卫。门禁 160 passed +1 skip（mcp 可选依赖）。

## 建议抽查点（如果只看三处）
1. T0-M2 的物理含义：驱动力矩乘子与解析吻合到 2e-4 ⇒ 约束反力可信，
   这是后续"接触力回馈到机构"的审计地基；
2. T0-M5 等价性 1.1e-8 m：MBD 驱动路径没有引入任何额外物理，纯替代品；
3. docs/mbd_m0_design.md §5.2：M0.3 的 sim.py 最小 diff 提案
   （逐颗粒 wrench + 固定序 fp64 归约，明确拒绝了破坏位级确定性的浮点原子加）。

## 边界与未覆盖（诚实清单）
- 驱动单步转角 |rate|·dt ≥ ~1.5 rad 触发显式 raise/看门狗（含 accel 时按当前角速度
  逐步重判，解绕物理极限，非缺陷）；
- Baumgarte per-step 增益 α·dt > 0.5 触发显式 raise（显式积分 ~0.83 发散前留余量）；
- 球关节已有独立算例（3D 球摆出平面进动，能量守恒 + 球面锁定）；
- 约束漂移无位置投影（Baumgarte 稳态 ~3.5e-7 m @ dt=1e-4，按 dt² 缩放），入 backlog；
- 角度驱动 J/γ 是对齐轴近似，仅 z_a‖z_b 流形精确（off-manifold 静默，A LOW，入 backlog）；
- **MBD 步进路径当前不可直接 autodiff**：mbd_solve 的 in-place LU + 主元交换给错梯度，
  需 adjoint-at-convergence（隐函数定理，像 C 的 GMG）才可微——给 E 流的明确输入，
  设计/验收不声称可微（A MEDIUM#5）；
- 接触→MBD 上行回馈未实现（M0.3，等 A 窗口）；
- GPU 路径未跑（本机无 CUDA；kernel 同源，云上回归在 M0 合并前做一次）。

## 决定请求
- [x] **M0.1/M0.2 物理验收通过（Rui 2026-06-11）** + A review GO + 测试硬化完成 →
      可并入 main（A 流执行合并，前置仅剩云上 GPU 回归一次）
- [ ] M0.3 sim.py 写窗口提案（设计文档 §5.2）批准/驳回
