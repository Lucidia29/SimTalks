# 任务编号: codex_L0_poisson_fd_ref

## 目标
写一个**独立的**有限差分金标准对照器 `loop/work/fd_reference_poisson1d.py`：
对一个 1D 变系数 Poisson 问题的标量泛函 L(p(θ))，用多步长中心差分 + 平台检测，
输出带不确定度的 dL/dθ。它是 simtalks adjoint 主线 L0 的**双盲金标准**——
用于独立验证另一份（你不可查看的）adjoint 实现是否正确。

## 上下文
本仓库在做 DEM/CFD 求解器的 autodiff 标定（NVIDIA Warp）。L0 要验证
"adjoint-at-convergence"（穿过迭代线性求解器的收敛点伴随）原理。你这一侧用
**最可靠的直接法 + 有限差分**给出金标准梯度，与 adjoint 侧双盲比对。fp64 全程，
不涉及 fp32 噪声问题，所以 FD 应能干净收敛。

## Problem Contract（必须严格按此实现，与 adjoint 侧共享）
- 域 [0,1]，N=64 个 cell-centred 控制体，h=1/N，节点 x_i=(i+0.5)*h，i=0..N-1。
- 变系数 c(x;θ)=θ0+θ1*x，参数向量 θ=[θ0,θ1]，评估点 **θ=[1.0, 0.5]**。
- 方程 -d/dx( c(x;θ) dp/dx ) = b(x)，b(x)=sin(2*pi*x)。
- 边界：Dirichlet p=0 于两端（在 x=0 和 x=1 处，即 ghost/镜像实现零值）。
- **面系数 = 相邻 cell 的 c 的调和平均**：c_face(i+1/2)=2*c_i*c_{i+1}/(c_i+c_{i+1})，
  边界面用边界处 c 值（半格距）。
- 离散：cell i 的方程 (1/h)[ c_{i+1/2}(p_{i+1}-p_i)/h - c_{i-1/2}(p_i-p_{i-1})/h ] = -b_i，
  即标准 cell-centred 变系数 5-点（1D 为 3-点）有限体积；Dirichlet 端用 p_{-1}=-p_0、
  p_{N}=-p_{N-1} 的镜像，使壁面 p=0（或等价地直接把端面 c_face 取边界 c、邻值取 0）。
- 目标泛函 L(p)=Σ_i p_i² * h。

## 交付物
唯一文件 `loop/work/fd_reference_poisson1d.py`（纯 numpy + 标准库），含：
1. `solve_poisson(theta) -> p`：按 Contract 装配三对角系统并用直接法
   （numpy.linalg.solve 或 Thomas）解，返回长度 N 的 p。
2. `objective(theta) -> float`：f(θ)=L(solve_poisson(θ))。
3. `fd_report(f, theta, k, h_rels=(1e-1,3e-2,1e-2,3e-3,1e-3), tol=0.05) -> dict`：
   对第 k 个分量做中心差分扫描（h=h_rel*|theta[k]|，theta[k]=0 时用 h_rel），
   返回键："scan"(每个 h 的 fd 列表)、"value"(相邻最一致一对的均值)、
   "uncertainty"(半差)、"consistent"(相邻最小相对离差<tol)、"n_evals"。
4. `gradient(theta) -> dict`：对 θ0、θ1 各调 fd_report，返回
   {"dL_dtheta0":{...}, "dL_dtheta1":{...}}（每项是 fd_report 的 dict）。
5. 模块自检门禁：`python loop/work/fd_reference_poisson1d.py` 直接运行：
   - **gate-analytic**：取常系数 c=1（θ=[1,0]）时，问题退化为 -p''=sin(2πx)、p(0)=p(1)=0，
     解析解 p(x)=sin(2πx)/(2π)²；要求数值 p 与解析解的最大相对误差 < 2e-3（验证求解器对）。
   - **gate-grad**：打印 θ=[1.0,0.5] 处 dL/dθ0、dL/dθ1 的 value/uncertainty/consistent，
     要求两个分量都 consistent==True。
   - 全过 exit 0 且每个 gate 打印 PASS+数值；任一失败 exit 1。

## 红线
- **只允许创建** `loop/work/fd_reference_poisson1d.py` 这一个文件，不得碰仓库任何其他文件；
- **绝对不要查看、打开、import `loop/work/adjoint_poisson1d.py`**（双盲要求，看了金标准就失效）；
- 只用 numpy + Python 标准库；禁止 import warp / simtalks / scipy；
- 全程确定性，禁止随机数；不执行任何 git 命令；
- 每个 gate 必须打印数值，禁止静默跳过。

## 验收标准
- `python loop/work/fd_reference_poisson1d.py` 退出码 0，两个 gate 均打印 PASS；
- `from fd_reference_poisson1d import gradient` 可用，gradient([1.0,0.5]) 返回上述结构，
  两分量 consistent==True。

## 完成动作
在文件末尾追加注释行：`# codex_L0 done`，并在 stdout 末尾打印一行
`CODEX_L0_DONE dL/dtheta0=<value> dL/dtheta1=<value>`（供 orchestrator 抓取）。
