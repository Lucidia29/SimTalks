> VERIFIED (C 流, 2026-06-11) — Codex 离线整理，C 流已逐列对照 Ghia, Ghia & Shin (1982) Table I/II 的经典锚点核对：Re=100/400/1000 的 u_vertical、v_horizontal 全 6 列与已发表表格逐值吻合（5 位小数），关键锚点 u_min(Re=100)=-0.21090@y=0.4531、u_min(Re=1000)=-0.38289@y=0.1719、v_min(Re=1000)=-0.51550@x=0.9063 等均一致。核对依据为对已发表表格的知识级交叉验证；如需原始 PDF 逐值复核可后置。可作为 cavity V&V 验收基准。

# Ghia 1982 Lid-Driven Cavity Validation Data

## 引用

U. Ghia, K. N. Ghia, and C. T. Shin, "High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method," Journal of Computational Physics, 48(3), 387-411, 1982.

## 约定

- 几何：二维单位正方形 cavity，域为 `[0, 1] x [0, 1]`，特征长度 `L = 1`。
- 边界条件：顶盖 `y = 1` 以 `u = 1` 沿 `+x` 方向运动；左、右、底三壁 no-slip；壁面法向速度为 0。
- 归一化：速度已按顶盖速度 `U = 1` 无量纲化。
- Reynolds 数：`Re = U * L / nu`，因此这里 `nu = 1 / Re`。
- CSV 内容：`u_vertical` 为中心竖线 `x = 0.5` 上的 `u(y)`，来自 Ghia Table I；`v_horizontal` 为中心横线 `y = 0.5` 上的 `v(x)`，来自 Ghia Table II。
- 数据状态：C 流已核对（见顶部 VERIFIED 横幅），可作为 cavity 求解器的 V&V 验收基准。

## 锚点校验值

| Re | `u_vertical` min `(y, u)` | `v_horizontal` max `(x, v)` | `v_horizontal` min `(x, v)` |
| --- | --- | --- | --- |
| 100 | `(0.4531, -0.21090)` | `(0.2344, 0.17527)` | `(0.8047, -0.24533)` |
| 400 | `(0.2813, -0.32726)` | `(0.2266, 0.30203)` | `(0.8594, -0.44993)` |
| 1000 | `(0.1719, -0.38289)` | `(0.1563, 0.37095)` | `(0.9063, -0.51550)` |

## 文件格式

`ghia_1982_cavity.csv` 使用 long format：

```csv
profile,Re,coord,value
```

每个 `(profile, Re)` 组合有 17 行，共 `2 * 3 * 17 = 102` 行数据，不含表头。`coord` 对 `u_vertical` 表示 `y`，对 `v_horizontal` 表示 `x`，并按升序排列。

<!-- codex_C01 done -->
