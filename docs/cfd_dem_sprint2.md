# CFD-DEM 流（C）Sprint-2 收口纪要

> 窗口期 2026-06-11 ~ 06-22；C 流三个 must-be-green 硬核 **06-11 全部交付**（提前 11 天）。
> 本文件为对外/跨流的一页收口；技术细节散落在各 commit、provenance #24-28、progress/SESSION_C_status.md。

## 交付概览

阶段一（接触热传导）+ 阶段二（CFD-DEM 最小核）整条 V&V 阶梯打通，全部走 **FieldPlugin 标准接口**、
**coupling/ 一等公民子包**、**Warp 同源 CPU/GPU kernel**、**E 流可微守则（G-1/G-3/G-4/G-6）合规**。

| 模块 | 文件 | V&V | 判据 | commit | prov |
|------|------|-----|------|--------|------|
| 接触热传导 | `fields_thermal.py` | T0-11 双球 / T0-12 链稳态 + 绝热能量审计 | <1% / <2% | 457108f | #24 |
| GMG 压力泊松核 | `fluid/poisson_gmg.py` | MMS 制造解(纯 Neumann) | 9 V-cycle h-无关残差~1e-11，RMS 误差比 4.00=二阶 | ec386bf | #25 |
| MAC 投影 NS 求解器 | `fluid/mac2d.py` | lid-driven cavity vs Ghia 1982 Re=100 | 中心线内点 <1.2%U，极值锚点值+位置 ~1-3% | e8ed0b3 | #26 |
| 单向曳力耦合 | `coupling/particle_fluid.py` | T0-13 单球沉降终端速度 | Stokes <0.5%(Re_t≈0.1) / SN <1%(Re_t≈4.6) | a37539d | #27 |
| 准1D 多孔床 | `coupling/porous_drag.py` | T0-14 固定床压降 vs Ergun | SC晶格床 <0.5% / Wen-Yu支 <0.5% | ff7ef27 | #28 |

## Sprint-2 硬核记分

| C 流 must-be-green | 状态 | 路线说明 |
|--------------------|------|---------|
| ① 单相方腔 FVM+投影+GMG vs Ghia | ✅ | Rui 验收 milestone#1；系统偏差为方腔角点奇异性致码间散布（Ghia 129² 非精确真值），正确判据=自收敛 |
| ② 单球沉降终端速度（单向曳力） | ✅ | T0-13；SN 终端速度对独立二分法解力平衡 |
| ③ 固定床压降 vs Ergun | ✅ | T0-14；按 Rui 拍板走准 1D 先验，过了再升 3D |

## 关键设计决策（影响下游）

1. **投影算子 = 纯 Neumann cell-centred 拉氏**：MAC 散度/梯度对使方腔投影退化为 GMG 核求解的同一算子，
   无需独立压力算子；`dp/dn=0` 由 no-penetration 自动满足。GMG 奇异零空间显式处理（每层 RHS 零均值 +
   最粗平滑代奇异直解 + 解去均值定规范）——方腔 GMG 头号陷阱已闭。
2. **coupling/ 交换场即 3D 升级的接口**：rung#3 的孔隙率 ε + 动量汇 S 正是将来 MAC 两相耦合消费的场；
   准 1D → 3D 只换 P2G（cell 体积分割）+ 把 S 作为 MAC 曳力源项（Patankar 半隐式），闭合/反力路径不变。
3. **可微叶子已就位（PoC-3 前置）**：两个 coupling kernel 的闭合系数全在 `wp.array` 参数块（G-2），
   速度进 length/pow 全程 SPEED_FLOOR 保护（G-4）——E 流曳力闭合反解可直接挂梯度。

## 已知范围限制（非 bug，文档化）

- 方腔/GMG 当前 **2D**；3D MAC 是下一 sprint。
- 曳力耦合 v1 **单向 + 均匀定常流**；无 added-mass/Basset/升力；两向 MAC hookup 是 rung#4。
- 准 1D 床 **PCM 质心法**（颗粒整体积落入质心所在 slab）；slab 厚需 ≥ 颗粒直径；3D cell 体积分割是升级项。
- Gidaspow ε=0.8 **硬分支**（E 注记：需要时换 Lu & Gidaspow 2003 平滑缝合）。

## 下一 sprint 候选（等 Rui/A 定优先级）

1. **3D 升级**：3D P2G + MAC 3D + 床两相瞬态 → 流化床 Umf（窗口后项，地基可现打）。
2. **配合 E 流 PoC-3**：曳力闭合反解穿透验证（标定叶子已就位）。

<!-- C-stream sprint-2 closure, 2026-06-11 -->
