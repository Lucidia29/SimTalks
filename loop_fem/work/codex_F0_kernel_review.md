# F0 Kernel Adversarial Review

审查对象：`simtalks/solid/fem_explicit.py`

本轮按 `loop_fem/tasks/codex_F0_review.md` 做敌意 review。没有修改核心实现；只新增复现脚本：
`loop_fem/work/codex_F0_kernel_repros.py`。

## 验收/复现命令

- `python -m pytest -q tests/test_fem_explicit.py` -> `4 passed`
- `python loop_fem/gate/F0_gate.py` -> PASS；本机无 CUDA driver，只跑 CPU；写 `F0_result.md` 仍有 `PermissionError` warning，但 gate 数值返回码为 0。
- `python loop_fem/work/codex_F0_kernel_repros.py` -> 复现下列问题。

## Findings

### 1. blocker — `stable_dt()` 默认返回不稳定步长

位置：`simtalks/solid/fem_explicit.py:441`

实现默认 `stable_dt(safety=0.9)`，但 F0 spec §2.5 写默认 safety 应为 `0.5`。更关键的是，`h_min/c_d` 对当前 Tet4 + lumped mass 不是真实中心差分稳定上界；单个规则 Tet4 已经能反例。

最小复现：

```text
python loop_fem/work/codex_F0_kernel_repros.py

[1] stable_dt default safety=0.9 can be unstable
  h/cd estimate=5.270462767e-01, true dtcrit=4.402428672e-01, ratio=1.197172
  safety=0.5, dt=2.635231383e-01, emax/e0=1.091e+00, finite
  safety=0.9, dt=4.743416490e-01, emax/e0=3.111e+47, nonfinite at step 72
```

论证：真实 `dtcrit=2/sqrt(lambda_max(M^-1 K))`，单 Tet4 规则单元下 `h/c_d` 比真实上界大约 19.7%。默认 0.9 后仍大于真实上界，随机高频初始位移 72 步内能量非有限。

建议修法：

- 立即把默认 `stable_dt()` safety 改回 spec 的 `0.5`。
- 文档里把 `h_min/c_d` 明确为 heuristic estimate，不要命名成真实 `dt_crit`。
- 加门禁：单 Tet4 随机小位移用 `dt=stable_dt()` 跑若干百步，能量必须有限且有界。
- 如要支持 0.9，需要换成谱半径上界或更保守的元素级 CFL 常数。

### 2. major — fixed/driven BC 状态机顺序敏感，固定节点可被移动

位置：`simtalks/solid/fem_explicit.py:151`、`simtalks/solid/fem_explicit.py:448`、`simtalks/solid/fem_explicit.py:458`、`simtalks/solid/fem_explicit.py:466`

`free_mask=0` 同时表示 fixed 和 driven。`_integrate` 对 mask=0 的节点仍执行 `x_new = x + dt * vn`，因此 fixed 节点只要 velocity 非零就会移动。setter 又没有区分 fixed/driven，导致交叉调用顺序改变语义。

最小复现输出：

```text
[2] BC setter order/state-machine issues
  fixed + set_displacement -> node0 pos [0.2 0.  0. ], disp [0.2 0.  0. ]
  fixed + set_driven_velocity -> node0 pos [0.09999999 0.         0.        ], vel [1. 0. 0.]
  driven then set_velocity -> node0 pos [0. 0. 0.], vel [0. 0. 0.]
  set_driven_velocity([-1]) -> last node pos [0.09999999 0.         1.        ], vel [1. 0. 0.]
```

具体问题：

- `fixed_nodes=[0]` 后调用 `set_displacement()`，fixed 节点保持在非零位移，不回到参考位置。
- `fixed_nodes=[0]` 后调用 `set_driven_velocity([0], ...)`，fixed 节点会按 driven 速度平移。
- 先 `set_driven_velocity()` 再 `set_velocity()`，driven 速度被清零，节点不再 driven。
- `set_driven_velocity([-1], ...)` 接受 NumPy 负索引，悄悄驱动最后一个节点。

建议修法：

- 分离 `fixed_mask` 与 `driven_mask`；fixed 优先级最高，不能被 driven 覆盖。
- `set_velocity()` 只应清零 fixed，不应把 driven 当 fixed 静默清零；或者明确拒绝在 active driven 节点上整场覆盖。
- `set_displacement()`/`set_state(x=...)` 对 fixed 节点应 clamp 到 `X`，或对 fixed 非零位移直接 `ValueError`。
- `set_driven_velocity()` 加节点范围校验，拒绝负索引和 fixed 节点。
- 增加 setter 顺序组合测试。

### 3. major — 大刚体平移会产生 fp32 伪应变/伪内力

位置：`simtalks/solid/fem_explicit.py:104`

kernel 用 `ub = x[nb] - X[nb]` 后直接累加 `sum ub outer grad_N`。虽然 `__init__` 把参考坐标重心化，消除了绝对坐标 offset，但没有消除当前位移里的大刚体平移。理论上纯刚体平移应变恒为 0；fp32 下靠 `sum grad_N = 0` 抵消大常量，会留下伪应变。

最小复现输出：

```text
[3] Large rigid translation creates nonzero fp32 pseudo-strain
  shift=0e+00, max|sigma|=0.000000e+00, max|f_int|=0.000000e+00, interior|f|=0.000000e+00
  shift=1e+00, max|sigma|=6.848376e-06, max|f_int|=1.556802e-06, interior|f|=1.556802e-06
  shift=1e+03, max|sigma|=1.352512e-02, max|f_int|=1.689150e-03, interior|f|=1.689150e-03
  shift=1e+06, max|sigma|=9.125475e+00, max|f_int|=1.855270e+00, interior|f|=1.855270e+00
```

这会漏过现有 rigid gate，因为现有刚体平动时间短、累计位移小。长时间漂移、输运坐标系、或用户用全局 affine `u=G X_global` 做 patch 时会触发。

建议修法：

- 在每个 element 内先减去一个局部刚体位移常量，例如：
  `u0 = x[n0] - X[n0]`，然后 `ub = (x[nb] - X[nb]) - u0`。
- `sum grad_N = 0` 保证数学等价；数值上避免大常量抵消。
- 同步修改 `_element_internal_force`、`_elem_strain_energy`、`_element_stress`。
- 增加大刚体平移 test：`x = X + [1e3,1e3,1e3]` 时 `max|f_int|` 应接近 origin case。

### 4. major — 材料参数未 fail-fast，`E<0` 可静默生成 `nan` 步长

位置：`simtalks/solid/fem_explicit.py:311`

当前没有校验 `E > 0`、`rho > 0`、`-1 < nu < 0.5`。复现输出：

```text
[5] Degenerate/material input validation
  E<0: no error, stable_dt=nan
  nu=0.5: ZeroDivisionError: division by zero
  rho=0: ZeroDivisionError: division by zero
```

`E<0` 最危险：构造成功，只在 `stable_dt()` 暴露 `nan`，后续可污染 step。

建议修法：在 `__init__` 开头显式 `ValueError`：

- `E <= 0`
- `rho <= 0`
- `not (-1.0 < nu < 0.5)`
- `global_damping < 0` 是否允许也要明确。

### 5. minor — 退化单元错误类型不一致

位置：`simtalks/solid/fem_explicit.py:320`

孤儿节点和越界节点能给出清晰 `ValueError`；但重复节点/共面零体积在 `_tet_grad_volume()` 的 `np.linalg.inv()` 处泄漏 `LinAlgError: Singular matrix`，没有转成 API 层一致错误。

复现：

```text
orphan: ValueError: node with zero lumped mass (orphan node?)
repeat-node: LinAlgError: Singular matrix
coplanar: LinAlgError: Singular matrix
out-of-range: ValueError: element node index out of range
```

建议修法：先算 `detJ` 并检查 `abs(detJ) > tol`，再 `inv`；或 catch `np.linalg.LinAlgError` 后抛 `ValueError(f"degenerate element {e}")`。

## 审过但暂未发现新问题

- 确定性/atomic-free：CSR 构建按 element index 升序、local node 升序填充；CPU 上重复 `internal_force()` 和三次完整 rerun 的 `positions/velocities/f_int` 都 bitwise 一致。GPU 本机无 driver，未能实测。
- G-3 双缓冲：`step()` 的 K1/K2/K3 读写路径清晰，`x_new/v_new` 每节点全覆盖后 swap，`fe/f_int` 每次重算覆盖；未发现 stale buffer 串味。
- 负定向单元：用 `[0,2,1,3]` 单 Tet4 测 affine stress，结果与正定向一致；`abs(vol)` 配合当前梯度公式可用。
- `total_energy_sync`：符号与 numpy `kinetic_energy_centered()` 口径一致。当前状态若视为 `x^n, v^{n-1/2}`，同步到 `v^n` 应为 `v + 0.5 dt a(x^n)`。
