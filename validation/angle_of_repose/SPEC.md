# 验证案例 01 — 提筒法堆积角(Angle of Repose, lift-cylinder)

**目的**:SimTalks DEM 工业级验证第一刀。四方对标 **SimTalks / EDEM / Rocky / 中望 ZWDEM**,
比 correctness(休止角 vs 实验/互比)与 efficiency(particle-steps/s、wall-clock)。

> 本 SPEC 是**代码无关的单一真相(one spec, three+ implementations)**。四家照此实现,
> 用**同一几何**与**同一度量协议**,才比的是代码不是设置。

## 1. 几何(**四家共用同一 STL**,网格完全一致)
- `geometry/geometry_cylinder.stl`(100 面,50 段开口管)+ `geometry/geometry_plate.stl`(2 面)。
- **底板** BasePlate:0.8 m × 0.8 m 方板,位于 Z=0,法向 +Z。
- **圆筒** Cylinder:内半径 R=0.1 m(管壁 ±0.0998),高 H=0.4 m,轴沿 Z,底坐在板上(Z=0→0.4)。开口管(无顶无底)。
- **坐标系**:Z 朝上,重力 (0,0,−9.81) m/s²。
- 四家**导入同一 STL**(避免参数化重建引入不同网格;SimTalks 经 `io.meshio.load_stl` 已验证可载),保证三角形数/顶点一致 → 壁接触几何可比。

## 2. 材料与接触(物理量,各家映射到自家模型)
| 量 | 颗粒 | 壁 |
|---|---|---|
| 密度 kg/m³ | 2678 | 7800 |
| 杨氏模量 E (Pa) | 5.98e7 | 1.82e11 |
| 泊松比 ν | 0.3 | 0.3 |

| 交互 | 恢复系数 e | 静摩擦 μ | 滚阻 μ_r |
|---|---|---|---|
| 颗粒–颗粒 (PP) | 0.10 | 0.545 | 0.01 |
| 颗粒–壁 (PW) | 0.20 | 0.50 | 0.01 |

- **法向**:阻尼 Hertz(Hertz + Tsuji/EDEM 标准阻尼,e→β)。
- **切向**:Hertz-Mindlin(Rocky 用线性弹簧+Coulomb;差异仅切向弹簧形式,对休止角影响小,记录在案)。
- **滚阻**:type_1 / EDEM standard = **常定向力矩 CDT**(SimTalks `rolling_model="cdt"`)。

**SimTalks 映射**:`model="hertz"`,per-material E/ν,`materials`+`pair_overrides` 给 PP/PW 不同 e/μ,
`rolling_model="cdt"`,μ_r=0.01。β 由 e 经 Tsuji 式(= auto/10 已验证与 EDEM 一致)。

## 3. 颗粒
- 球,**单分散 d=2 mm(r=1 mm)**。
- **初始堆积 = 注入式全过程复现**(非从打包态起步):注入→沉降→提筒。

## 4. 过程与时间
1. **注入+沉降**:从圆筒顶部注入颗粒,自由沉降至基本静止(填满圆筒)。
2. **提筒**:圆筒沿 +Z 以 **0.75 m/s** 上升,持续 **0.4 s**(升 0.3 m,清出筒底),随后停。
3. **终态沉降**:提筒后再算到颗粒静止,得堆体。
- 参考(Rocky):打包态起,dt=4e-6 固定,提筒 0–0.4 s,总 0.5 s。**SimTalks 含注入段故总时长更长**(注入+沉降 t_fill + 提筒 0.4 + 终沉 t_set)。

## 5. 度量协议(程序化,四家统一)
对**终态颗粒位置**(x,y,z):
1. 径向坐标 r=√(x²+y²)(以堆体质心 xy 为轴)。
2. 分径向 bin(默认 bin 宽 = 2·d),每 bin 取自由面高度 = 该 bin 颗粒 z 的 95 百分位。
3. 在**侧翼线性段**(去掉平顶 r<r_top 与外铺趾部 z 接近 0)对 h(r) 线性拟合。
4. **休止角 θ = atan(|dh/dr|)**(度);报 R²。
- 实现见 `measure.py`,对任意来源的颗粒 xyz 都用同一函数。

## 6. 统一结果格式(各家导出,harness 吃)
- `particles_final.npz`(或 csv):终态 `x,y,z`(m),可下采样到 ≤50万点。
- `meta.json`:`{code, n_particles, n_steps, dt, sim_time, wall_clock_s, device, precision, hardware}`。
- harness(`harness.py`)读各家这两样 → 出休止角 + 效率对比表 + 剖面图。

## 7. 运行规模
- **dev(本笔记本 CPU)**:放大 r(~4–5 mm)→ ~5k–10k 颗粒,验证流水线 + dev 级角度。
- **full(GPU)**:r=1 mm → ~1.3M 颗粒。EDEM/Rocky 在公司 GPU 机;中望可云 GPU;SimTalks 任一。

## 8. 来源与 clean-room
- canonical 参数提取自 Rui 既有 Rocky 无头脚本(`_ZwDEM/.../angle_of_repose`);**几何 STL 从该参照案例复制进 `geometry/`,四家共用同一文件**(STL = 案例输入/共享几何,非求解器 IP、非结果数据,可进仓)。
- **三方(EDEM/Rocky/中望)结果数据、330MB 打包 CSV、结果 PNG 不进 SimTalks git。**
