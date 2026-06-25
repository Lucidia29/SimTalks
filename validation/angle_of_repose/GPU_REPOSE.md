# 百万级三阶段堆积角 — 三码对标(SimTalks ↔ Rocky ↔ EDEM)

在 CUDA 台式机上跑**完整三阶段**(沉降 → 提筒 0.75 m/s × 0.4 s → 终态沉降),三码对标
**SimTalks / Rocky / EDEM**,比 **休止角**(正确性)+ **p-steps/s**(效率)。这是 GPU_SETTLE
(约定鲁棒、μ_r=0、只验法向接触)之上的**全过程 + 滚阻敏感**版,目标:把 simtalks-particle
的准确性与效率一次性体现到位。

## 0. 先决:滚阻必须同家族(否则角度不可比)

休止角**对滚阻约定敏感**(不像床高/φ 是约定鲁棒的)。三码必须选**同一家族**:

| | SimTalks | Rocky | EDEM |
|---|---|---|---|
| **本对标用**(默认家族) | `--rolling rocky_a`(别名 `standard`) | "Type A: Constant Moment" | "Standard Rolling Friction" |

这三者**逐字同式**:`M = μ_r·R·F_n·ω̂`,力臂=颗粒半径 R,ω=颗粒**自身绝对**角速度。
> 不要用 SimTalks `cdt`(Ai et al.,相对滚动+约化力臂 r/2)——它谁都不匹配,μ_r=0.3 时低 ~19°。
> 弹簧型变体若要比:Rocky/EDEM **Type C** ≈ SimTalks `epsd`。详见 [SPEC.md](SPEC.md) §2。

## μ_r 取值:建议两点跑

μ_r 是**标定量,数值不跨码移植**。建议两点,讲一个完整的准确性故事:

1. **μ_r = 0.01**(参照案例值):滚阻近乎可忽略 → 角度由摩擦主导、**convention-robust**。
   三码应**很容易一致** → 准确性的安全底。
2. **μ_r = 0.3**:角度由滚阻主导 → **压力测试滚阻模型一致性**。三家同选 Standard/Type A,
   对齐后应同量级(dev 验证:SimTalks rocky_a 35.05° vs Rocky Type A 37.53°)。

## 规模(`--radius` 调,三码用同一个 packing)

| r | ~N | 路径 |
|---|---:|---|
| 6 mm | ~3.9k | dev(笔记本 CPU,验流水线) |
| 1.5 mm | ~400k | 稳妥大规模 |
| 1 mm | ~1.1M | full(SPEC 全规模) |

---

## 路径 A — 中等规模(≤~100k):**全自动脚本**(SimTalks + Rocky)

适配器无头驱动 Rocky 可用(导入未超限)。一条命令把 Rocky 也跑了 + 出对比表。
先把 `--radius` 调到 N≲100k(如 r=2.2 mm ≈ 90k)。

```
# 生成共享打包
python validation/angle_of_repose/rocky/gen_packing.py --radius 0.0022 \
  --out validation/angle_of_repose/results/mid/packing.csv

# SimTalks 三阶段堆积(GPU)
python validation/angle_of_repose/run_simtalks.py --radius 0.0022 --device cuda \
  --mu-r 0.3 --rolling rocky_a \
  --packing validation/angle_of_repose/results/mid/packing.csv \
  --out     validation/angle_of_repose/results/mid/simtalks

# 框架经适配器驱动 Rocky 三阶段 + 跨码对比(角度 + 吞吐)
python validation/angle_of_repose/run_repose_compare.py --radius 0.0022 --device gpu \
  --mu-r 0.3 \
  --packing      validation/angle_of_repose/results/mid/packing.csv \
  --simtalks-dir validation/angle_of_repose/results/mid/simtalks \
  --rocky-dir    validation/angle_of_repose/results/mid/rocky
```

这一步验证 **rocky_a 在真实规模上对齐 Rocky**(自动化、可复跑)。换 `--mu-r 0.01` 再跑一遍。

---

## 路径 B — full ~1M:SimTalks 脚本 + Rocky GUI + EDEM 团队 → harness 汇总

**⚠️ Rocky 无头 `AddCustomInput` 对大导入会截断(本机实测 1.1M → ~14万)。** 所以 1M 的 Rocky
**必须用 GUI 导入**(GUI 能导全量,已验)。EDEM 由你团队按 SPEC 跑。

**1. SimTalks(脚本,GPU)**
```
python validation/angle_of_repose/rocky/gen_packing.py --radius 0.001 \
  --out validation/angle_of_repose/results/full/packing.csv
python validation/angle_of_repose/run_simtalks.py --radius 0.001 --device cuda \
  --mu-r 0.3 --rolling rocky_a \
  --packing validation/angle_of_repose/results/full/packing.csv \
  --out     validation/angle_of_repose/results/full/simtalks
```

**2. Rocky(GUI)** — 导入 `results/full/packing.csv`(AddCustomInput),设:
材料(SPEC §2)、Hertzian Spring Dashpot 法向、Mindlin-Deresiewicz 切向、**Rolling = Type A: Constant Moment**、
μ_r=0.3(PP & PW)、提筒运动(+Z 0.75 m/s,0.3→0.7 s)、GPU。Simulate。
导出末态颗粒 → `results/full/rocky/particles_final.npz`(key `xyz`,米)+ `meta.json`
(`{code:"rocky", n_particles, n_steps, dt, sim_time, wall_clock_s, device, precision, particle_radius}`)。
> 导出 one-liner:`study.GetParticles().GetCellCenterAsArray(times[-1])` → np.savez。参考 `rocky/export_rocky.py`。

**3. EDEM(你团队)** — 交付:[SPEC.md](SPEC.md) + `results/full/packing.csv` + `geometry/*.stl`。
关键:**Standard Rolling Friction model**、μ_r=0.3、同材料、同提筒过程。导出 →
`results/full/edem/particles_final.npz` + `meta.json`(同字段,`code:"edem"`)。

**4. 汇总对比(同一度量,三码)**
```
python validation/angle_of_repose/harness.py \
  --results validation/angle_of_repose/results/full \
  --codes simtalks rocky edem --ref-angle <实验角,可选>
```
`harness.py` 对三家末态颗粒用**同一个** `measure.repose_angle` → 休止角 + 跨码差 + 效率表
(+ 有实验角则比实验)。

## 看什么

- **正确性**:三码休止角应**同量级**(对齐 Standard/Type A 后,残差是积分/接触细节,非约定)。
  μ_r=0.01 那点应更紧(摩擦主导)。
- **效率(重点,GPU 主场)**:p-steps/s。SimTalks(Warp,GPU 千线程)对 Rocky-GPU 的比值——
  这才是该拿出去的数(笔记本 Warp-CPU 单线程不算)。沉降已验 ~1.47×(Rocky 快),堆积应同量级。

## 坑 / 备注

- **⚠️ 绝不要用 Excel 打开 packing.csv**:>104.8 万行(2²⁰)会被 Excel **静默截断**——打开会弹"此数据集对 Excel 网格而言太大",**一旦保存,磁盘文件就被截到 ~1,048,575 行**,后续任何代码导入的都是残缺颗粒(实测 ZWDEM 曾导入 1,048,574 而非 1,110,499,整轮作废)。要数行用 PowerShell:`[Linq.Enumerable]::Count([System.IO.File]::ReadLines("...\packing.csv")) - 1`;要看内容用文本编辑器/`head`。`gen_packing.py` 是确定性的(seed=0),误删了就**重生成**即与原文件逐字节相同。
- **Rocky 无头导入截断**:1M 用 GUI(见上)。≤~100k 适配器可全自动(路径 A)。
- **dt 对齐**:Rocky/SimTalks 同 dt(脚本默认取 SimTalks meta 的值)。SimTalks 自动算稳定 dt。
- **μ_r 必须三码一致**(`run_repose_compare --mu-r` 要等于 SimTalks 那次的 `--mu-r`)。
- **显存**:不够就从 1 mm 退 1.5 mm(~400k)。
- **结果数据** `results/**` 走 `.gitignore`,不入库;三方结果/打包 CSV/PNG/EDEM 数据**不进 SimTalks git**。
