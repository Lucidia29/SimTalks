# 任务编号: codex_004_energy_tool

## 目标
实现能量曲线诊断工具 `scripts/plot_energy.py`：跑一个给定场景，记录系统能量随
时间演化，输出 CSV + matplotlib 图，供研发查看守恒性/耗散行为。

## 上下文
仓库 `C:\_Projects\Mac\demcore`（包 demcore，venv 在 `.venv`）。
求解器类 `demcore.sim.DemSim` 已提供 `energy()` 方法，返回 dict：
`{"ke":..., "pe_contact":..., "pe_gravity":..., "total":...}`（单位 J，float64）。
构造与推进示例见 `scripts/bench_packed.py` 与 `tests/test_t0_energy.py`。

## 交付物
`scripts/plot_energy.py`，命令行可运行，包含：
1. 一个可复现的默认场景：N≈2000 球在重力下沉降到盒底（参数参照 bench_packed.py 风格，
   但规模小到 CPU 数十秒内可跑完）。允许 `--device cuda` 切换。
2. 每隔固定步数采样 `sim.energy()`，记录 (time, ke, pe_contact, pe_gravity, total)。
3. 输出：
   - `docs/report_d3/energy_curve.csv`（表头清晰，pandas 可读）
   - `docs/report_d3/energy_curve.png`：双子图——左：各能量分量随时间；
     右：总机械能相对初值的漂移 (E(t)-E0)/|E0|。中文标签（matplotlib 用
     Microsoft YaHei 字体回退，参照 scripts/report_d1.py 的 rcParams 设置）。
4. 物理自检并打印：沉降稳定后动能应趋近 0、重力势能下降、接触势能上升；
   打印最终 KE/初始重力势能 之比作为"是否静止"指标。

## 红线
- 不修改 `demcore/` 包内文件，只新增 `scripts/plot_energy.py`。
- 不引用 `C:\_Projects\Mac\solver`。
- 不编造数值；图与 CSV 必须来自实际运行。

## 验收标准
`.venv\Scripts\python -m scripts.plot_energy` 成功运行（从仓库根，用 -m 形式以便
`import demcore` 生效），生成上述 CSV 与 PNG，且打印的最终动能比初始重力势能小至少 2 个数量级。

## 完成动作
`scripts/plot_energy.py` 模块 docstring 末尾加 `codex_004 done`。
