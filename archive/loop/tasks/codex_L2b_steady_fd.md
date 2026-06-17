# 任务编号: codex_L2b_steady_fd

## 目标
写独立的有限差分金标准 `loop/work/fd_reference_steady.py`：对**真实 flow 版 TwoPhaseFluid3D
跑到稳态（run_to_steady）的入口超额压降 excess Δp**，求其对 Gidaspow Ergun 双系数
params[0]=150、params[1]=1.75 的 dL/dθ，用多步长中心差分 + 平台检测输出金标准。
用于双盲验证另一份（你不可查看的）稳态不动点伴随实现。

## 上下文
这是 Case 4b（端到端可微两相 CFD-DEM 反解）的金标准侧。前向 = 把冻结床流化求解器
跑到稳态不动点（run_to_steady），取入口面超额压降作观测量；你对闭合系数 θ 做有限差分
给真值。冻结床、CPU、fp64。run_to_steady 在 n=4 约 200-300 步收敛。

## Problem Contract（与伴随侧双盲共享；两侧同一 setup，dL/dθ 各自独立求）
基线必须用 **flow worktree** 的 simtalks（params 块可标定）。文件在 main 的 loop/work/，
开头：
```python
import sys
sys.path.insert(0, r"C:\_Projects\SimTalks\flow")     # flow 版 simtalks（params 可标定）
from simtalks.fluid.two_phase import TwoPhaseFluid3D
import warp as wp
```
构造与场（与 codex_L2a 完全相同的冻结床，确保两阶段一致）：
- 物性：RHO_F=1000.0, MU_F=1.0e-3, RHO_P=2500.0, G=9.81, d=1.0e-3（r=5e-4）。
- 几何：n=4, spc=2.1, a=spc*r=1.05e-3, L=8*a/0.95=8.8421052631e-3, h=L/n。
- u_superficial=0.025（固定）。
- 构造：`f = TwoPhaseFluid3D(n=4, L=L, rho_f=RHO_F, mu_f=MU_F, d_p=d, u_superficial=0.025, g=G, device="cpu")`。
- 孔隙场（阶跃冻结床，避开 ε=0.8）：`eps_bed = 1.0 - (4/3*math.pi*r**3)/a**3`（≈0.547797）；
  h_bed=layers*a，layers=4 → h_bed=4.2e-3；fluid cell (i,j,k) 的 y_j=(j+0.5)*h；
  `eps[i,j,k] = eps_bed if y_j < h_bed else 1.0`；调 `f.set_porosity(eps)`（(4,4,4) numpy）。
- 参数：θ=(params[0],params[1])，基准 (150.0,1.75)。改 θ：
  `f.params = wp.array([t0,t1,0.15,0.687,2.65,0.44,MU_F,RHO_F], dtype=float, device="cpu")`。

【前向 = 跑到稳态】`f.run_to_steady(steady_tol=1e-9, max_steps=2000, check_every=50)`。
（n=4 约 200 步收敛到 res<1e-9。每次 FD 评估用**全新构造的 fluid** + set_porosity + 设 params
+ run_to_steady，避免上次状态污染。）

【观测量 = 入口面超额压降 excess Δp（标量）】稳态后：
`prof = f.p.numpy().mean(axis=(0, 2))`（沿 y 的列平均压力剖面，长度 n=4；出口面钉 0）
`p_face = 1.5*prof[0] - 0.5*prof[1]`（单元心压力到入口面的二阶外推）
`excess_dp = p_face - RHO_F*G*L`（减静水头，隔离床的曳力贡献）
观测量 L = excess_dp（单标量）。

## 交付物
唯一文件 `loop/work/fd_reference_steady.py`（numpy + math + warp + simtalks），含：
1. `objective(t0, t1) -> float`：构造 fluid、set_porosity、设 params、run_to_steady、返回 excess_dp。
2. `fd_report(f1, base, idx, h_rels=(1e-1,3e-2,1e-2,3e-3,1e-3), tol=0.05) -> dict`：对第 idx 参
   中心差分扫描（h=h_rel*|base[idx]|）+ 平台检测，返回 value/uncertainty/consistent/n_evals。
   参考 feat/diff:experiments/diff/fd_check.py 思路（git show 读，别 import）。
3. `gradient() -> dict`：在 (150,1.75) 处对两参各 fd_report，返回 {"dL_dp0":{...}, "dL_dp1":{...}}。
4. 自检门禁 `python loop/work/fd_reference_steady.py`：
   - gate-forward：基准 (150,1.75) run_to_steady 收敛（residual<1e-8），excess_dp 有限，打印数值 PASS/FAIL。
   - gate-grad：打印两参 dL/dθ 的 value/uncertainty/consistent，要求两参 consistent==True。
   - 全过 exit 0、每 gate 打印数值；任一失败 exit 1。

## 红线
- **只创建** `loop/work/fd_reference_steady.py`，不碰其他任何文件；
- **绝不查看/import 任何 loop/work/adjoint_* 文件**（双盲）；
- **文件中绝不出现 token：`adjoint`、`lambda`、`lam`、`dA`、`record_func`、`tape`、`fixed-point`、`CG`、`Jacobian`**（双盲接缝）；
- 允许 import：numpy、math、warp、simtalks；禁止 scipy、随机数、git、联网；device="cpu"，全程确定性；
- θ 扰动保证 t0,t1>0（h_rel≤1e-1 安全）；
- run_to_steady 的 steady_tol=1e-9 必须远紧于最小步长 FD 诱发的 Δp 变化（否则残差淹没信号致 inconsistent）。

## 验收标准
- `python loop/work/fd_reference_steady.py` 退出码 0，两 gate 打印 PASS；
- `from fd_reference_steady import gradient` 可用，gradient() 两参 consistent==True。
- 时间预算：n=4 run_to_steady ~200 步亚秒-秒级，2参×5步长×2=20 次稳态求解 ≈ 数十秒-数分钟，<10 min。

## 完成动作
文件末尾追加 `# codex_L2b done`，stdout 末尾打印 `CODEX_L2B_DONE dL/dp0=<v0> dL/dp1=<v1>`。
