# 任务编号: codex_L1_gmg_fd_ref

## 目标
写一个**独立的**有限差分金标准对照器 `loop/work/fd_reference_gmg.py`：对**真实 simtalks 变系数
GMG 求解器**（`PoissonGMGVar3D`）的一个标量泛函 L(p(θ)) 关于单参数 θ 的导数 dL/dθ，
用多步长中心差分 + 平台检测，输出带不确定度的金标准值。它用于双盲验证另一份（你不可查看的）
收敛点伴随实现是否正确。

## 上下文
本项目在做 CFD-DEM 求解器的 autodiff 标定（NVIDIA Warp）。L1 验证"adjoint-at-convergence"
（穿过迭代 GMG 求解器的收敛点伴随）。你这一侧用**最朴素可靠的方式**——把 GMG 当黑盒，
反复整解、对 θ 做多步长中心差分——给出金标准 dL/dθ，与伴随侧双盲比对。fp64 全程。

## Problem Contract（必须严格按此，与伴随侧共享；两侧调同一个真实 GMG，但 dL/dθ 各自独立求）
- 求解器：`from simtalks.fluid.poisson_gmg import PoissonGMGVar3D`；构造
  `s = PoissonGMGVar3D(n=16, h=1.0/16, device="cpu", top_open=True)`。
- 网格：n=16，立方 16×16×16，h=1/16。cell 中心坐标沿各轴 = `(arange(16)+0.5)/16` ∈ [0,1]。
- 系数场：`c(x,y,z;θ) = 1 + θ*cos(pi*x)`，x 是**沿 axis 0**（i 方向）的 cell 中心坐标；
  即 `c[i,j,k] = 1 + θ*cos(pi*((i+0.5)/16))`，只随 i 变。**评估点 θ0 = 0.3**（c∈[0.7,1.3]>0）。
- 右端项（与 θ 无关，固定）：`b[i,j,k] = sin(pi*x_i) * cos(pi*y_j)`，
  x_i=(i+0.5)/16 沿 axis0，y_j=(j+0.5)/16 沿 axis1。
- 观测泛函：`L(p) = sum_i p_i^2 * h**3`（对全场 p 平方和乘 h³）。
- 每次前向评估 = **恰好一次** `solve`。

## simtalks API（已核实，直接用）
- `s.set_coefficients(c_wp)`：c_wp 是 `wp.array` 形状 (16,16,16) dtype fp64。**每次改 θ 必须重调**
  （它重建面系数/粗层层级；忘了 → 所有 FD 用旧系数 → 梯度≈0）。
- `p_wp, info = s.solve(b_wp, tol=1e-12, max_cycles=60)`：b_wp 是 (16,16,16) fp64 wp.array；
  返回 `(p_wp, info)`，info 含 `info["converged"]`(bool)、`info["cycles"]`。
  **p_wp 是求解器内部 buffer**——下次 solve 会覆盖它，所以拿到后立刻 `p = p_wp.numpy().copy()`。

## 交付物
唯一文件 `loop/work/fd_reference_gmg.py`（numpy + warp + simtalks，见红线），含：
1. `solve_forward(theta) -> np.ndarray`：构造 c(θ)、b，调 set_coefficients + solve（tol=1e-12,
   max_cycles=60），返回 p 的 (16,16,16) numpy 拷贝。
2. `objective(theta) -> float`：f(θ)=L(solve_forward(θ))=Σp²·h³。
3. `fd_report(f, theta, h_rels=(1e-1,3e-2,1e-2,3e-3,1e-3), tol=0.05) -> dict`：单参数中心差分
   扫描（h=h_rel*|theta|）+ 平台检测，返回键：`value`（相邻最一致一对的均值）、`uncertainty`
   （半差）、`consistent`（相邻最小相对离差<tol 为 True）、`n_evals`（对 f 的总调用数=2*len(h_rels)）。
   可参考 feat/diff 分支 experiments/diff/fd_check.py 的 fd_report 思路（git show 读，别 import）。
4. `gradient(theta) -> dict`：返回 `{"dL_dtheta": {value, uncertainty, consistent, n_evals}}`。
5. 自检门禁 `python loop/work/fd_reference_gmg.py`：
   - **gate-forward**：θ=0.3 前向 solve `info["converged"]==True`，且做一个 sanity（如常系数
     c=1 即 θ=0 时 solve 收敛、L 有限为正），打印数值，PASS/FAIL。
   - **gate-grad**：打印 θ=0.3 处 dL/dθ 的 value/uncertainty/consistent，要求 `consistent==True`。
   - 全过 exit 0、每个 gate 打印数值；任一失败 exit 1。

## 红线
- **只允许创建** `loop/work/fd_reference_gmg.py` 一个文件，不得碰仓库其他任何文件；
- **绝对不要查看/打开/import `loop/work/adjoint_gmg.py`**（双盲；看了金标准失效）；
- **你的文件中绝对不能出现这些 token：`dA/dtheta`、`lambda`、`lam`、`adjoint`**
  （双盲接缝；出现即视为偷看了伴随思路）；
- 允许 import：numpy、warp、simtalks（驱动真实 GMG 必需）；**禁止** scipy、随机数、git、联网；
- device 一律 "cpu"（沙箱无 GPU）；全程确定性；
- θ 固定 0.3，FD 步长保证 θ±h 后 c 处处 >0（h_rel ≤ 1e-1 在 θ=0.3 安全）；
- **tol=1e-12, max_cycles=60**（比默认 1e-10 紧）——否则最小步长 FD 落进求解器残差噪声、平台判 inconsistent；
- 三个陷阱务必避开（否则 FD 假性不收敛）：(1) 每次改 θ 重调 set_coefficients；
  (2) solve 返回内部 buffer，立刻 .numpy().copy()；(3) 首次 solve 含 kernel 编译预热，别算进收敛/计时判断。

## 验收标准
- `python loop/work/fd_reference_gmg.py` 退出码 0，两个 gate 均打印 PASS；
- `from fd_reference_gmg import gradient` 可用，gradient(0.3) 返回上述结构，consistent==True。
- 时间预算：n=16 约 60ms/解，5 步 FD ≈ 10 次解 ≈ 0.6s（即使沙箱慢 10× 也才 ~6s）。**不要**升到 n=32/64。

## 完成动作
文件末尾追加 `# codex_L1 done`，并在 stdout 末尾打印 `CODEX_L1_DONE dL/dtheta=<value>`（供 orchestrator 抓取）。
