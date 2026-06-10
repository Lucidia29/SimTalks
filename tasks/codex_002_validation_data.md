# 任务编号: codex_002_validation_data

## 目标
为 V&V 算例准备公开文献的定量对标数据包，交付到 `C:\_Projects\Mac\demcore\docs\validation_data\`。

## 上下文
新 DEM 内核（`C:\_Projects\Mac\demcore`）的 T0-4 斜碰撞、T1-1 休止角、T1-2 料斗流率、
T1-5 颗粒柱坍塌四个算例需要机器可读的文献基准值。V&V 总清单见
`C:\_Projects\Mac\demcore\docs\vv_benchmark_cases.md`（含完整文献列表）。

## 交付物
目录 `docs/validation_data/` 下：

1. `kharaz_2001_oblique.csv` — Kharaz, Gorham & Salman (2001, Powder Technology 120)
   铝氧化球斜碰撞实验的特征数据：入射角 vs 反弹角/切向恢复系数的代表性数据点
   （按文献图表整理，标注是否为近似读图值），列：incidence_angle_deg, rebound_angle_deg,
   tangential_restitution, source_figure。
2. `beverloo_constants.md` — Beverloo 关联式 W = C·ρ_b·√g·(D−kd)^2.5 的参数说明：
   C 与 k 的文献取值范围（含 Nedderman 1992 教材值）、适用条件（D/d 范围、堵塞判据）。
3. `lube_2004_column_collapse.md` — Lube et al. (2004) 轴对称颗粒柱坍塌的 runout 标度律：
   分段公式、系数与指数及其适用 aspect-ratio 区间。
4. `zhou_2002_repose.md` — Zhou et al. (2002) 玻璃珠休止角实验关联式：公式、参数定义、
   适用范围（粒径、容器尺寸效应）。
5. `README.md` — 每个文件的来源全引文 + 数据可信级别标注
   （直接表格值 / 公式重算值 / 读图近似值）。

## 红线
- 只使用公开文献内容；每个数值必须可溯源到具体文献的具体图表/公式编号。
- 不确定的数值标注 `APPROX`，禁止编造精确值。
- 如某文献的具体数据无法可靠回忆/获取，在 README 中明确写"需人工核对原文"，
  不要填充猜测值。

## 验收标准
- 五个文件齐全；CSV 可被 pandas 解析；每个数值有来源标注。

## 完成动作
`README.md` 末尾追加：`<!-- codex_002 done -->`
