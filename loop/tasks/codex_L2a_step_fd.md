# 任务编号: codex_L2a_step_fd

## 目标
写独立的有限差分金标准 `loop/work/fd_reference_step.py`：对**真实 flow 版 TwoPhaseFluid3D
的一次 step()**，反解 Gidaspow Ergun 双系数 params[0]=150、params[1]=1.75 的 dL/dθ，
用多步长中心差分 + 平台检测输出金标准。它用于双盲验证另一份（你不可查看的）混合伴随实现。

## 上下文
项目在做 CFD-DEM 求解器 autodiff 标定。L2a 验证"单步双支链可微"：闭合系数 θ 经
_beta_gidaspow 进 β，β 同时进 drag 力 和 变系数压力算子。你这一侧把 step() 当黑盒、
对 θ 做有限差分给金标准。冻结床（颗粒不动、孔隙场固定），单步，CPU，fp64。

## Problem Contract（与伴随侧双盲共享；两侧同一 setup，dL/dθ 各自独立求）
基线必须用 **flow worktree** 的 simtalks（params 块可标定，main 版是硬编码常数不可用）。
文件在 main 的 loop/work/ 下，但 import flow 版 simtalks，开头写：
```python
import sys
sys.path.insert(0, r"C:\_Projects\SimTalks\flow")   # flow 版 simtalks（params 可标定）在最前
from simtalks.fluid.two_phase import TwoPhaseFluid3D
import warp as wp
```

构造与场（全部固定、确定）：
- 物性：RHO_F=1000.0, MU_F=1.0e-3, RHO_P=2500.0, G=9.81, d=1.0e-3（=2r, r=5e-4）。
- 几何：n=4, spc=2.1, a=spc*r=1.05e-3, L=row*a/0.95 其中 row=8 → L=8*1.05e-3/0.95=8.8421052631e-3, h=L/n。
- u_superficial=0.025（固定，Umf≈0.0226 略上）。
- 构造：`f = TwoPhaseFluid3D(n=4, L=L, rho_f=RHO_F, mu_f=MU_F, d_p=d, u_superficial=0.025, g=G, device="cpu")`。
- 孔隙场（阶跃冻结床，避开 ε=0.8 硬分支）：
  `eps_bed = 1.0 - (4.0/3.0*math.pi*r**3)/a**3`（≈0.547797）；h_bed=layers*a，layers=4 → h_bed=4.2e-3。
  fluid cell (i,j,k) 的 y_j=(j+0.5)*h；`eps[i,j,k] = eps_bed if y_j < h_bed else 1.0`。
  调 `f.set_porosity(eps)`（eps 是 (4,4,4) numpy）。**两侧用同一公式构造，确保双盲一致。**
- 参数：θ = (params[0], params[1])，基准 (150.0, 1.75)。改 θ 的方式：
  `f.params = wp.array([t0, t1, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F], dtype=float, device="cpu")`。
- 前向 = **恰好一次** `f.step()`（从静止初态：u=v=w=p=0，构造后即是）。冻结床 → vp 场保持 0（构造默认）。

观测泛函：`L = sum(p_i^2) * h**3`，p = f.p.numpy()（单步后累积压力场）。

## simtalks 行为提醒（避免假性失败）
- 每次 FD 评估必须用**全新构造的 fluid**（或彻底重置 u/v/w/us/vs/ws/p/phi 全部归零），否则上次 step 的状态污染；最稳是每次评估重新 `TwoPhaseFluid3D(...)` + set_porosity + 设 params + 一次 step。
- 改 θ 后直接替换 f.params（如上），不需要额外刷新（_beta_gidaspow 每步读 f.params）。
- 首次 step 含 kernel 编译预热，别算进计时判断（数值不受影响）。

## 交付物
唯一文件 `loop/work/fd_reference_step.py`（numpy + warp + simtalks），含：
1. `objective(t0, t1) -> float`：按 Contract 构造 fluid、set_porosity、设 params=[t0,t1,...]、一次 step、返回 L。
2. `fd_report(f1, base, idx, h_rels=(1e-1,3e-2,1e-2,3e-3,1e-3), tol=0.05) -> dict`：对第 idx 个参数
   （0 或 1）中心差分扫描（h=h_rel*|base[idx]|）+ 平台检测，返回 value/uncertainty/consistent/n_evals。
   可参考 feat/diff 分支 experiments/diff/fd_check.py 思路（git show 读，别 import）。
3. `gradient() -> dict`：在 (150,1.75) 处对两参各 fd_report，返回
   `{"dL_dp0": {...}, "dL_dp1": {...}}`。
4. 自检门禁 `python loop/work/fd_reference_step.py`：
   - gate-forward：基准 (150,1.75) 单步 step 的 GMG info["converged"]==True、L 有限为正，打印数值 PASS/FAIL。
   - gate-grad：打印两参 dL/dθ 的 value/uncertainty/consistent，要求两参 consistent==True。
   - 全过 exit 0、每 gate 打印数值；任一失败 exit 1。

## 红线
- **只创建** `loop/work/fd_reference_step.py` 一个文件，不碰其他任何文件；
- **绝不查看/import 任何 loop/work/adjoint_* 文件**（双盲）；
- **文件中绝不出现 token：`adjoint`、`lambda`、`lam`、`dA`、`record_func`、`tape`**（双盲接缝；出现即视为偷看）；
- 允许 import：numpy、math、warp、simtalks；禁止 scipy、随机数、git、联网；device 一律 "cpu"，全程确定性；
- θ 扰动保证 t0,t1 > 0（h_rel ≤ 1e-1 在 150/1.75 安全）；
- 求解 tol 用 step() 默认（p_tol=1e-8），若最小步长 FD 落进残差噪声致 inconsistent，可在 fd_report 里调用 `f.step(p_tol=1e-10, p_max_cycles=40)` 收紧（注意两参一致）。

## 验收标准
- `python loop/work/fd_reference_step.py` 退出码 0，两 gate 打印 PASS；
- `from fd_reference_step import gradient` 可用，gradient() 返回上述结构，两参 consistent==True。
- 时间预算：n=4 单步很快（亚秒级），2参×5步长×2=20 次 step ≈ 数十秒，<10 min 充裕。

## 完成动作
文件末尾追加 `# codex_L2a done`，stdout 末尾打印 `CODEX_L2A_DONE dL/dp0=<v0> dL/dp1=<v1>`（供 orchestrator 抓取）。
