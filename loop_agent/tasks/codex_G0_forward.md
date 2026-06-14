# Codex 简报 — G0 双盲前向金标准（fluidbed excess Δp）

## 角色
你是双盲金标准。**不要**读 `simtalks/calibration.py` 或 `loop_agent/work/forward_observable.py`
（A 正在独立写它们）。你独立驱动 `TwoPhaseFluid3D`，算稳态超额压降，产出金标准 JSON。
A 的声明式 schema 前向必须和你的金标准一致——这检验 A 的"原始量 → 几何/孔隙度推导"无误。

## 物理配置（Case 4b 冻结床，frozen bed vp=0）
原始量：
- `RHO_F=1000.0`, `MU_F=1.0e-3`, `G=9.81`
- `R=5.0e-4`（颗粒半径）, `SPC=2.1`（间距因子）
- `ROW=8`, `N=4`（网格 cells/轴）, `LAYERS=4`
派生量：
- `A = SPC*R`、`L = ROW*A/0.95`、`H = L/N`、`D = 2.0*R`
- `EPS_BED = 1.0 - (4.0/3.0*pi*R**3)/A**3`、`H_BED = LAYERS*A`
- 孔隙度场 eps（N,N,N）：`eps[:, j, :] = EPS_BED` 当 `(j+0.5)*H < H_BED`，否则 `1.0`

## 构建与求解（每个 u_s 一次）
```python
import warp as wp, numpy as np
from simtalks.fluid.two_phase import TwoPhaseFluid3D
f = TwoPhaseFluid3D(N, L, RHO_F, MU_F, D, u_superficial=u_s, g=G, device="cpu")
f.set_porosity(eps)
f.params = wp.array([150.0, 1.75, 0.15, 0.687, 2.65, 0.44, MU_F, RHO_F], dtype=float)
f.run_to_steady(steady_tol=1e-9, max_steps=12000, check_every=50)
prof = f.p.numpy().mean(axis=(0, 2))     # y 方向压力剖面
p_face = 1.5*prof[0] - 0.5*prof[1]       # 入口面外插
excess = float(p_face - RHO_F*G*L)       # 超额压降（扣静水）
```

## 工况
`u_s ∈ {0.015, 0.025, 0.035}`，params 固定 (150, 1.75)。

## 产出
写 `loop_agent/gate/golden_G0_forward.json`：
```json
{"params": [150.0, 1.75],
 "u_s": [0.015, 0.025, 0.035],
 "excess": [<v0>, <v1>, <v2>],
 "config": {"N":4,"ROW":8,"LAYERS":4,"R":5e-4,"SPC":2.1,
            "RHO_F":1000.0,"MU_F":1e-3,"G":9.81}}
```
自己跑通脚本（cwd=`C:/_Projects/SimTalks/main`，用其 .venv 的 python），确认 JSON 落地、
excess 三个值有限且随 u_s 单调增。脚本可留在 `loop_agent/work/codex_forward_golden.py`。
完成后回报三个 excess 值。
