# experiments/diff — 可微流(E 流)隔离区

E 流(autodiff 标定)的 PoC 代码。**不依赖、不修改 simtalks 核心**;在 tag
`diff-base-20260610` 冻结点上工作。结论沉淀到 `docs/diff_feasibility.md`。

| 文件 | 内容 |
|---|---|
| `poc1_two_ball_kn.py` | PoC-1:两球正碰 d(loss)/d(kn),三 case 门禁——A 事件连续(tape=FD=解析);B 纯 LSD(锯齿病理量化:tape=逐段斜率,符号与物理包络相反);C 阻尼平滑斜坡(梯度恢复正确) |
| `debug_sign.py` | tape 机制最小用例组(线性/链式/跨线程反对称/分支),独立于 PoC 的伴随正确性证据 |
| `poc2_repose_mur.py` | PoC-2:锥体弛豫休止角 μ_r 标定环,四门禁——machinery(管线端到端);A(窗口 tape vs FD,符号 3/3);B(**Newton 6 次仿真收敛,误差 0.0003**,bisection 9 次/0.0054);C(tBPTT 窗口偏差曲线 0.02→0.50→−249 + soft clamp q=8 恢复梯度至 0.92×FD) |
| `poc3_drag_closure.py` | PoC-3:CFD-DEM 曳力闭合反解(镜像 C 的 `coupling/particle_fluid.py`+`porous_drag.py`),四门禁——machinery(SN 沉降前向 vs C 的 T0-13 二分 rel 1.1e-6 + G-4 零点态 Jacobian 探针);A(**tape vs FD 全步长自洽,rel 1.8e-5/3.3e-5**——光滑参数对照 PoC-2 接触梯度);B(SN 系数 Newton 反解误差 6.8e-8);C(**Ergun (150,1.75) 两参数 Gauss-Newton 一步收敛**,一次 backward/工况 = 全 Jacobian 行) |
| `fd_check.py` | 中心差分对照器(codex_E01):多步长扫描+平台检测+不确定度;粗糙地形上正确报不自洽 |
| `results/` | 各 PoC 的 results.json(小文件,入 git) |

运行(任意装有 warp/numpy 的 Python;无需 GPU):

```powershell
.\.venv\Scripts\python.exe experiments\diff\poc1_two_ball_kn.py
.\.venv\Scripts\python.exe experiments\diff\fd_check.py
.\.venv\Scripts\python.exe experiments\diff\poc2_repose_mur.py --gate all   # ~40 min CPU
.\.venv\Scripts\python.exe experiments\diff\poc3_drag_closure.py --gate all # 单球/单床, 快
```
