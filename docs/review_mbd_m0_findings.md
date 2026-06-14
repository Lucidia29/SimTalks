# MBD M0 对抗审查 findings (codex_D02)

| # | 严重度(CRITICAL/HIGH/MEDIUM/LOW/INFO) | 位置(file:line) | 问题 | 论证/推导 | 建议修复 |
|---|---|---|---|---|---|
| 1 | MEDIUM | `simtalks/mbd/system.py:267`, `simtalks/mbd/system.py:285`, `simtalks/mbd/system.py:297` | `constraint_violation()` 返回的是上一次装配时刻的 `phi`，不是 `step()` 结束后的当前约束误差；测试/诊断可能漏掉积分后漂移。 | `step()` 先在 `mbd_assemble` 写 `self.phi`，随后 `mbd_integrate` 更新 `x/q/v/w`，但没有在积分后重装配 `phi`。小复现实验：单摆 `dt=1e-2` 做一步后，`constraint_violation()` 报 `0.0`，而用当前 `x + R(q) s` 直接算球铰点范数为 `4.067318832972251e-07`。这不是数值大小问题，而是诊断时刻错位。 | 增加 post-step diagnostic assemble（可只算 `phi_out`，不求解），或把函数改名/文档化为 `last_assembled_constraint_violation()`；验收测试中若要判断当前漂移，应在积分后重算当前 `Phi`。 |
| 2 | MEDIUM | `simtalks/mbd/kernels.py:240` | angle driver 解绕没有 Nyquist 类 guard；当单步相对转角超过 `pi` 时会选错分支，连续角度可瞬间差一整圈。 | 当前逻辑 `dth = th_raw - th_prev; dth -= 2*pi*round(dth/2*pi)` 强制取主值区间。思想实验：恒速驱动或外力导致一小步内真实 `omega*dt = 4 rad > pi`，从 `th_prev=0` 到下一步的 raw angle 为 `-2.283185 rad`，解绕后 `th=-2.283185`，而目标连续角应为 `4.0`，误差正好 `2*pi`。随后 `phi = th - f(t)` 会给驱动行注入错误的大位置残差。 | host 层在 `step(dt)` 对 driver 做显式限制/警告（至少 `abs(omega_cmd)*dt < pi`，建议留安全系数），并在文档写清楚；若要支持高速驱动，用命令角维护 winding 或子步进，而不是只靠 raw atan2 最近分支。 |
| 3 | MEDIUM | `simtalks/coupling/particle_mbd.py:87`, `simtalks/coupling/particle_mbd.py:121`, `simtalks/sim.py:1300` | MBD coupling 绑定后的首个 DEM `compute_forces` 会看到旧的 mesh surface velocity；典型情况下是零速度，导致首步接触速度错误。 | `bind()` 只捕获 `r_local`，不写 `sim._mesh_vels/_mesh_omegas/_mesh_pivots`。`DemSim.step()` 先调用 `compute_forces`，该 kernel 用这些数组算 `vmesh = v + omega x (cp - pivot)`，之后才进入插件 `post_force()` 更新数组。小复现实验：body 初始 `w=(0,0,10)`，`bind()+attach_plugin()` 后、第一次 `sim.step()` 前 `sim._mesh_omegas[0] == [0,0,0]`；第一次 `post_force` 后才变为 `[0,0,10]`。若 t=0 已有接触，首步切向相对速度少了 `omega x (cp-x_com)`。 | 在 `bind()` 或插件 attach/register 阶段立即初始化 surface motion arrays；或者增加 pre-force hook。若保持现有 post-force 时序，至少在首步前调用一次 `_surface_motion_update`，使第一个 `compute_forces` 使用 MBD 初始姿态/速度。 |
| 4 | LOW | `simtalks/mbd/system.py:66`, `simtalks/mbd/system.py:138`, `simtalks/mbd/kernels.py:422` | `fixed=True` 只杀加速度，不保证体静止；若初始 `v/w` 非零，所谓 fixed body 会继续匀速/匀角速运动。 | fixed 体的 `inv_m=0`、`inv_inertia=0`，所以力和力矩不会改变速度；但 `mbd_integrate` 仍执行 `x += v_new*dt` 和 quaternion 更新。复现实验：`fixed=True, v=(1,2,3), w=(0,0,10), dt=0.1`，一步后 `x=[0.1,0.2,0.3]` 且 `q` 已旋转。若 fixed 语义是“固定体/ground-like body”，这是 API 陷阱；若语义是 prescribed kinematic body，当前命名和测试覆盖都不清楚。 | 二选一：固定体严格要求 `v=w=0`（`add_body` 直接校验或 `finalize` 清零），或把该路径明确命名/文档化为 kinematic prescribed body，并为固定静止体另设不可动语义。 |

## 已核对无误项

- `spherical` Jacobian/γ：对 `phi = x_a + d_a - x_b - d_b`，行向量 `e` 给出 `Jwa = d_a x e`、`Jwb = e x d_b`；`gamma = -omega_a x (omega_a x d_a) + omega_b x (omega_b x d_b)`，与 `simtalks/mbd/kernels.py:140` 一致。
- `dot-1` Jacobian/γ：对 `phi = a . b - c`，`cab = a x b`，速度级为 `(omega_a - omega_b) . cab`；二阶速度项为 `b . omega_a x (omega_a x a) + 2(omega_a x a) . (omega_b x b) + a . omega_b x (omega_b x b)`，代码外层负号正确。
- `dot-2` Jacobian/γ：对 `phi = a . h`，`h = p_b - p_a`，代码的 `Jva=-a, Jvb=a, Jwa=a x h - d_a x a, Jwb=d_b x a` 与二阶导一致；我用 1000 个非对称随机样本做 NumPy 对照，`gamma = -velocity_terms` 和 `phi_dot = Ju` 均通过到 `1e-11`。
- Schur 装配索引覆盖了 `ai==aj`、`ai==bj`、`bi==aj`、`bi==bj` 四种配对；固定体通过 `inv_m=0` 与零 `inv_iw` 不向 `S` 和 `rhs_c` 贡献惯性响应。
- 单线程 LU：rhs 随 pivot 行交换；当前直接消元写法只交换 `k..m-1` 列不会影响后续回代；`m=1` 边界循环成立。正则化加在对角后用一般 LU，不依赖保持矩阵对称。
- quaternion 约定：host `_quat_to_mat_np`、Warp `quat_rotate/quat_to_matrix`、积分中的 `dq=(omega,0)⊗q` 都按 scalar-last 和世界系角速度自洽；`add_body` 会归一化非单位初始四元数。
- coupling 几何：`r_local = (pts - x) @ rot` 在 row-vector 记法下等价于 `R^T(p-x)`；表面速度使用 COM pivot 时，接触 kernel 的 `v + omega x (cp - pivot)` 与刚体速度场一致。
- 数值类型：MBD 状态、惯量、Jacobian、Schur、rhs 均为 fp64；确认到的 fp64→fp32 截断只发生在 mesh points 和 DEM surface motion arrays 的写出边界。

<!-- codex_D02 done -->

## 处置（D 流，06-11）

4 条 findings 逐条甄别后**全部确认成立，全部已修**：

| # | 处置 |
|---|------|
| 1 | `constraint_violation()` 改为诊断时按当前状态重装配 φ（解绕更新在固定状态下幂等，重复装配安全）；docstring 写明语义 |
| 2 | 双层防护：host 端 step() 校验驱动命令速率 `|ω|·dt < 1.5` 超限即 raise；kernel 内解绕看门狗 `|dth| > 1.5` 置 j_alarm，诊断读取时响亮失败（无静默截断原则）。回归测试 test_driver_nyquist_guard |
| 3 | bind() 末尾立即 launch 一次 `_surface_motion_update`，首个 compute_forces 即见正确初始表面速度场 |
| 4 | add_body 校验：fixed 体初始 v/w 非零直接 raise（规定运动走 driver 路径）。回归测试入 test_api_contracts |

"已核对无误项"清单与我方推导一致，γ 公式经其 1000 随机样本 numpy 对照独立确认。

---

# MBD M0 独立 review (A 流, 2026-06-11, feat/mbd @ d5c3fca) — GO, 0 blocker

5 维对抗 review + 逐项对抗验证：18 findings，13 确认，**0 阻塞**。核心物理可靠
（γ 公式经 codex_D02 1000 样本 1e-11 + A 一阶独立复核双重确认）。主线：**V&V 测试
比验收数字弱**——公式对，但黑盒回归测试抓不住未来 γ 回归（同 Factory 那条"声称变异
测试实则没钉死"教训）。处置如下（HIGH 合并前补，已全部补完并门禁绿）：

| # | 严重度 | 问题 | 处置（D 流，06-11 测试硬化） |
|---|---|---|---|
| 1 | HIGH | γ 项未被钉死：Baumgarte 掩盖 γ 误差，仅 constraint_violation(~2.8x 余量)能间接抓 | **T0-Mγ**（tests/test_mbd_gamma.py）：白盒、无 Baumgarte 的有限差分残差直钉 spherical/revolute/prismatic 每个 γ 公式（Φ̈ = (dJ/dt)u = −γ 纯运动学恒等式）。变异验证：翻 prismatic dot-2 Coriolis 符号 → 该测试挂（rows 0.59/0.33）、T0-M3 仍过，正中 A 担心 |
| 2 | HIGH | 驱动乘子 T0-M2 仅测重力平衡支；惯性/角加速度 γ 未测 | 驱动器扩展恒角加速度 f(t)=θ0+ωt+½at²（γ 加 +f''）；**T0-M2b**（Baumgarte 关，零重力，绕主轴）λ=I_axis·a 纯惯性力矩，相对 ~1e-4。变异验证：翻 f'' 符号 → 乘子 −0.4 vs +0.4 该测试挂 |
| 3 | MEDIUM | prismatic dot-2 γ 未验证：Coriolis 符号翻转能过 T0-M3 | 并入 T0-Mγ（见 #1，已变异验证钉死该项） |
| 4 | MEDIUM | Baumgarte 增益无 NaN 看门狗：factor≳0.83 静默 NaN | step() 加显式守卫 α·dt > 0.5 响亮 raise（仿驱动 Nyquist），文档写明 ξ=1 临界阻尼耦合。回归 test_baumgarte_gain_guard；驱动 accel 解绕守卫 test_driver_accel_nyquist_guard |
| 5 | MEDIUM | 可微姿态被高估：Warp autodiff 穿 in-place LU(mbd_solve) 出错梯度 | 改文档措辞：设计 §7 + 验收边界明确 **MBD 路径当前不可直接 autodiff**，需 adjoint-at-convergence（隐函数定理，像 C 的 GMG）；给 E 流明确输入。无代码改动 |

**LOW/INFO（入 backlog 不阻塞）**：角度驱动 off-manifold 近似（finalize 强制 driver↔同轴
revolute 配对或 kernel 注释，已在 §3/验收边界注明）；Schur 无条件数守卫；能量两点采样
无法分辨 bounded 振荡 vs secular 漂移（改时间序列包络判据）；spherical 出平面进动已有
显式断言（test_spherical_pendulum_energy）；doc 增益扫描 ∝1/factor 已在 §6 写明（非 1/factor²）。

门禁：160 passed + 1 skip（mcp 可选依赖），baseline 157 + 4 新硬化测试。
合并前置仅剩：云上 GPU 回归一次（kernel 同源，本机无 CUDA）。
