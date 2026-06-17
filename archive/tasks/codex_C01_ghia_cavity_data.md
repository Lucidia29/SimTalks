# 任务编号: codex_C01_ghia_cavity_data

## 目标
整理 Ghia, Ghia & Shin (1982) 顶盖驱动方腔（lid-driven cavity）基准数据为一个机器可读 CSV，供 C 流 CFD 求解器的 V&V 测试对照。**全文件标 APPROX，待 C 流人工 verify。**

## 上下文
C 流（多物理场，CFD-DEM）正在实现单相不可压 Navier-Stokes 求解器（笛卡尔 MAC 交错网格 + 分步投影 + 几何多重网格）。第一个 must-be-green V&V 是顶盖驱动方腔：单位正方形 [0,1]²，顶盖（y=1）以 u=1 向 +x 运动，其余三壁无滑移，稳态后比对中心线速度剖面与 Ghia 1982 的经典 tabulated 数据。

经典来源：U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method", Journal of Computational Physics 48 (1982) 387-411。其中：
- Table I：通过几何中心的**竖直线 x=0.5** 上的 **u 速度**，在 17 个 y 位置，列了多个 Re。
- Table II：通过几何中心的**水平线 y=0.5** 上的 **v 速度**，在 17 个 x 位置，同样多个 Re。

本任务**只取 Re = 100, 400, 1000** 三个值（本 sprint 的目标）。

## 交付物
1. `docs/validation_data/ghia_1982_cavity.csv`，long 格式，表头精确为：
   ```
   profile,Re,coord,value
   ```
   - `profile` ∈ {`u_vertical`, `v_horizontal`}
     - `u_vertical`：竖直中心线 x=0.5 上的 u；`coord` = y ∈ [0,1]
     - `v_horizontal`：水平中心线 y=0.5 上的 v；`coord` = x ∈ [0,1]
   - `Re` ∈ {100, 400, 1000}
   - `coord`：Ghia 论文里给的那 17 个非均匀节点坐标（两个 profile 各自的 17 点；u 用 Table I 的 y 列，v 用 Table II 的 x 列）
   - `value`：对应的速度分量（无量纲，已按 lid 速度 U=1 归一）
   - 每个 (profile, Re) 组合 17 行 → 共 2 × 3 × 17 = 102 数据行（+1 表头）
2. `docs/validation_data/ghia_1982_cavity.md`：一页说明，含
   - 完整文献引用；
   - 几何/边界条件/归一化约定（lid 在哪面墙、U=1、Re 定义 = U·L/ν，L=1）；
   - **锚点校验值**（便于 C 流快速核对）：每个 Re 的 u_vertical 最小值及其 y 位置、v_horizontal 的最大/最小值及其 x 位置（这些是文献里最常被引用的判别值）；
   - 顶部第一行写 `> APPROX — 数值来自 Codex 离线知识中的 Ghia 1982 表，C 流需人工 verify 后方可作为验收基准。`

## 红线
- **禁止编造**：数值只能来自你对已发表的 Ghia 1982 论文表格的知识。**任一数字不确定就留空该 cell 并在该行 value 写 `UNSURE`**，绝不猜测填数。诚实报"记不准"远好于编造（参考 codex_002 的正确做法）。
- 沙箱**无网络**，不要尝试联网取数。
- 只准创建/修改上述两个文件；**不得触碰** simtalks/、tests/、scripts/、其他 docs/ 文件。
- 全文件 APPROX 基调，C 流保留推翻权。

## 验收标准（C 流会机械检查）
- `python -c "import csv; rows=list(csv.DictReader(open('docs/validation_data/ghia_1982_cavity.csv'))); assert rows[0].keys()>={'profile','Re','coord','value'}; print(len(rows))"` 输出 102；
- 每个 (profile,Re) 恰 17 行；coord 单调递增且落在 [0,1]；
- u_vertical 在 y=0 处 ≈ 0、y=1 处 ≈ 1（顶盖）；v_horizontal 在 x=0 和 x=1 处 ≈ 0；
- 边界值若用 0/1 锚定要与 17 点约定一致（Ghia 表通常含端点 0 和 1）。

## 完成动作
两个文件写完后，在 .md 文件末尾追加一行：`<!-- codex_C01 done -->`
