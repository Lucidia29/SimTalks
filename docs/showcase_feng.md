# demcore Showcase 规划 — 给 Y. T. Feng（冯云田）教授

状态：2026-06-12 草案（A 流规划，Rui 过目后派给 F/各流执行）。
**前置**：MVP 多物理闭环合并完成（D 双向 MBD + B hertz_md/energy + C 流化床双向 + E 可微 PoC）。

---

## 0. 受众与策略

冯云田教授：computational granular mechanics / DEM / 组合 FDEM（与 D.R.J. Owen）/
近年 ML & data-driven granular modelling。**他是内行**——案例必须：

1. **物理 V&V 硬**（对标解析/文献，不是花哨动画——他一眼看穿）；
2. **正对他的研究方向**：FDEM 颗粒-结构耦合（案例 3）+ ML/可微 DEM（案例 4，**最对口**）；
3. **展示别人没有的护城河**，而非"我们也能跑 DEM"。

### 三护城河 × 四案例映射
| 护城河 | 案例 1 螺旋 | 案例 2 流化床 | 案例 3 terramech | 案例 4 可微 |
|---|---|---|---|---|
| **可微**（autodiff） | — | ●（曳力系数 4b 已反解） | — | ●**旗舰：4a 接触标定 + 4b 穿两相求解器反解** |
| **多场耦合**（coupling 一等公民） | — | ●CFD-DEM | ●MBD-DEM | ●**4b = 可微 × CFD-DEM 交点** |
| **CPU/GPU 同源 + 位级确定** | ●规模 | ○ | ○ | ○ |

贯穿全部的三句话（对学者）：① 位级确定（双跑 bitwise 一致，atomic-free，EDEM 做不到）；
② 端到端可微（求解器本身可微，非外挂 ML）；③ agent-native（一份 JSON Scene 描述全部）。

---

## 案例 1 — 30 万颗粒螺旋输送：规模 + 确定性

**定位**：CPU/GPU 同源 kernel 的工程规模展示；硬卖点是**位级可复现**（非"快"）。

**场景**：
- 300k 颗粒，STL 螺旋几何（assets/meshes/，旋转 mesh 驱动），多分散 PSD（lognormal，真实级配）
- 4090D，已实测 303M pps / dt=4e-6 / 稳态输送率 1.82 kg/s

**对标锚**：① 稳态输送率 vs 转速曲线（工程可对标，单调 + 饱和）；② **同 case 双跑 bitwise 一致**（确定性硬证）。

**预期输出**：颗粒沿螺旋上升的稳态流（颜色=速度）+ 输送率-转速曲线 + "双跑逐 bit 相同" 截图。

**派单**：F 流主导（已有 303M pps 基础）。增量：加 lognormal PSD + 转速扫掠 + 确定性双跑断言。**工作量小**。

---

## 案例 2 — 流化床双向耦合：CFD-DEM 多场护城河

**定位**：CFD-DEM 双向耦合，物理"试金石"。对冯教授看 Δp-u_s 曲线 + Umf 转变。

**场景**：
- C 的 T0-17 放大到 GPU 规模（2048 → 数万球，3D 床）
- 入口表观速度 u_s 缓 ramp，跨越 Umf；εmf 床用 pack 生成

**对标锚**（已有硬数字，放大复现）：① 固定床段 Δp vs Ergun 解析；② **Umf 拐点**（Δp 从线性转平台）；
③ 流化段 Δp 平台 = 床浮重/面积（C 已证 0.8% 闭合）；④ sub-Umf 对照静止。

**预期输出**：**完整 Δp-u_s 曲线**（固定床线性 → Umf 拐点 → 流化平台，叠 Ergun 解析线）+
sub/super-Umf 两态可视化（床抬升 + 颗粒循环，颜色=速度）。最"看得见"的案例。

**派单**：C 流主导（放大 + 跑全曲线）+ F 流 V&V 对标。**工作量中**。

---

## 案例 3 — MBD+DEM 车辆-沙地（terramechanics）：耦合护城河，对口 FDEM

**定位**：多体动力学 ↔ DEM 双向力回馈（D 的 M0.3）。正对冯教授 FDEM/颗粒-结构耦合方向。

**场景（关键：从单轮起步，不要一上来整车）**：
- **第一步：单 grouser wheel**（带齿圆柱 mesh，绑定 MBD body，revolute joint + angle driver 驱动旋转）
  压入 DEM 沙床（packed bed），自由度=前进 + 沉陷
- 颗粒-轮接触反力经 **M0.3 上行力回馈** → 轮 MBD body → 牵引前进 + 沉陷平衡
- **第二步（验证后扩展）**：双轮小车（车体 body + 2 轮 revolute + 双向）

**对标锚**：terramechanics 经典（Bekker / Wong）——① 牵引力 vs 滑转率曲线；② 沉陷 vs 载荷；
③ 驱动力矩平衡（D 的 M0.3 上行回馈即提供轮受的颗粒反力矩）。

**预期输出**：grouser wheel 转动推沙前进、沙体沉陷 + 前方堆积（颜色=接触力/速度）+
牵引力-滑转率曲线。第二步：小车在沙地爬坡/前进。

**派单**：D 流（MBD 轮/车体 + 双向接线）+ F 流（沙床生成 + terramechanics 对标）。
**工作量中-大**（新组装 + 调驱动/沉陷 + 对标）。技术上 M0.3 全支持（T0-M6 验证单 body-mesh 双向）。
**风险中**：先单轮跑通对标，再扩车——避免一步到位调不出来。

---

## 案例 4 — 可微标定：皇冠，正中冯教授 ML/data-driven 方向

**定位**：端到端可微 DEM——**求解器本身可微**（autodiff 反解参数），非外挂 ML 拟合。
EDEM/商业 DEM 绝对做不到。**对冯教授最有说服力**（他近年做 ML/data-driven granular）。

**场景（建议两个子 demo）**：
- **4a 接触参数标定**：给"实测"休止角目标（如 30°），autodiff 梯度反解滑动/滚动摩擦 μ/μ_r。
  **E 实测（case4a 已完成）**：autodiff 5 / 单参数 bisection 5（**持平，诚实不夸大**）/ 网格 16。
  真护城河是**敏感性谱**（∂α/∂μ_r≈4×∂α/∂μ_s，一次 backward 免费，bisection 给不出）+ 多参数
  O(K) 反向。真实数字见 docs/showcase/case4a_calibration.md（E 交付，待 cherry-pick 入 main）。
- **4b 曳力闭合反解（已完成 ★旗舰中的旗舰）**：从流化床**稳态压降**，autodiff **穿过迭代 GMG 流体
  求解器**（adjoint-at-convergence——稳态不动点伴随，在收敛态线性化、不展开迭代）反解 Gidaspow
  Ergun 闭合系数。**这比 4a 更硬**：4a 是接触链可微，4b 是**梯度穿过隐式流体解**——EDEM/Abaqus
  的求解器不可微，绝对做不到。**实测（A+Codex 双模型对抗 loop 交付，全程双盲）**：
  - 梯度 vs Codex 独立有限差分金标准**双盲对账 rel ~1e-6**（dL/dp0、dp1，CPU）
  - 列缩放 Gauss-Newton **一步**从错初值 (120,2.2) 反解出 Gidaspow (150,1.75)，**abs_err ~1e-6**
  - 能力 scale：n=4（304 维）→ **n=16（17152 维）**，BiCGStab matrix-free 解不动点伴随线性系统
  - **GPU(RTX 4090) vs CPU parity rel ~1e-6**（梯度链首次在 GPU 跑通 + 位级量化）
  - **技术诚实**：n=16 当前混合架构（GPU 跑 step、BiCGStab/装配在 CPU + D2H）GPU 暂无速度优势，
    纯 GPU BiCGStab + 树形归约消 float-atomic 漂移是 follow-up——不夸大。
  实现路线 docs/...（loop/LEDGER.md L2 段：L2a 单步混合伴随 → L2b 稳态不动点伴随 → L2c GPU parity）。

**对标锚**：① 步数 autodiff 5 / 单参数 bisection 5 持平 / 网格 16（**诚实不夸大**）；② **敏感性谱**
∂α/∂μ_r≈4×∂α/∂μ_s（一次 backward 免费——bisection 给不出的真护城河，数据驱动可辨识性真痛点）；
③ 多参数 O(K) 反向（PoC-3 实证）；④ 反解 μ_r 精确命中。**技术诚实**：接触梯度是可微边界难端
（耗散窗+软化+FD 抽查、绝对休止角依赖观测量定义），对学者是可信度资产；光滑端（曳力 4b）梯度才 pristine。

**预期输出**：**收敛曲线对比图**（autodiff N 步 vs bisection/试错 M 步，M≫N）+ 参数敏感性谱 +
"给目标行为→自动反解微观参数"的端到端 demo（这是方法论新范式，学者最买账）。

**派单**：E 流（PoC-2/3 成果包装成清晰 demo）+ F 流（demo 集成 + 对比图）。**工作量小-中**（PoC 已绿）。

---

## 执行排序与分工

| 优先 | 案例 | 工作量 | 主导 | 配合 | 风险 | 依赖 |
|---|---|---|---|---|---|---|
| **1** | 案例 4 可微标定 | 小-中 | E | F | 低 | E PoC 已绿 |
| **2** | 案例 2 流化床 | 中 | C | F | 低 | C T0-17 已绿（合并后）|
| **3** | 案例 1 螺旋 | 小 | F | — | 低 | 已有 |
| **4** | 案例 3 terramech | 中-大 | D | F | 中 | D M0.3 已合（单轮起步）|

**判断**：案例 4 + 2 先做（投入小、护城河最独特、对冯教授说服力最高）；案例 1 几乎现成；
案例 3 冲击力最大但工作量大，单轮 grouser 起步、对标 Bekker 后再扩车。四个一起覆盖
三护城河 × 工程可信度（解析对标）× 学术新意（可微）。

**每个案例交付物统一**：① 可跑脚本（scripts/showcase/）② 一页 V&V 对标说明（数字 + 锚）
③ 关键画面/曲线（PNG）④ 一句话"这体现什么护城河"。供 Rui 汇编成给冯教授的 deck。

---

## 任务分配（可带话派单包）

**关键判断：不必等 MVP 全合。** 依赖已在 main 的案例可并行启动——
- **现在可启动**：案例 1（F，螺旋现成）、案例 3（D MBD M0.3 已合 main）、案例 4a（E PoC-2 已绿）
- **等 C 流化床合并**：案例 2、案例 4b（+ 等 C 落 E-INFO-1/2 闭合 params 一致）

### 派单 1 — 螺旋输送（F 主导，现在可启动）
```
showcase 案例 1（给冯云田教授）：300k 螺旋输送。基于你已有案例（303M pps）增强：
① 加 lognormal PSD（真实物料级配）② 输送率-转速扫掠（3-4 点，单调+饱和曲线）
③ 确定性双跑断言（同 case bitwise 一致——EDEM atomic 做不到）。
交付：scripts/showcase/case1_screw.py + 画面（颗粒沿螺旋上升，颜色=速度）+
输送率-转速曲线 PNG + 双跑一致截图 + 一页说明（体现：规模 + CPU/GPU 同源 + 位级确定）。
模型 Opus。无前置，现在可做。
```

### 派单 2 — 流化床双向（C 主导 + F，等 C 流化床合并）
```
showcase 案例 2：流化床双向耦合。T0-17 放大到 GPU 规模（数万球，3D 床）+ 跑完整 Δp-u_s 曲线
（固定床线性段 → Umf 拐点 → 流化平台）。对标：固定床 Δp vs Ergun 解析、Umf 拐点、
流化平台=床浮重/面积、sub-Umf 对照静止。交付：scripts/showcase/case2_fluidbed.py +
Δp-u_s 曲线（叠 Ergun 线）+ sub/super-Umf 两态可视化（床抬升+颗粒循环，颜色=速度）+
一页说明（体现：CFD-DEM 双向护城河）。模型 C Fable 5（放大+曲线）+ F 对标。
前置：C 流化床合并完成（当前卡 GPU gate 设备自适应修复）。
```

### 派单 3 — terramechanics 单轮（D 主导 + F，现在可启动）
```
showcase 案例 3：MBD+DEM 车辆-沙地。**从单轮起步**：grouser wheel（带齿圆柱 mesh，绑定
MBD body，revolute joint + angle driver 驱动旋转）压入 DEM 沙床（packed bed），自由度=
前进+沉陷，颗粒接触反力经 M0.3 上行回馈轮体 → 牵引+沉陷平衡。对标：Bekker/Wong
terramechanics（牵引力-滑转率曲线、沉陷-载荷）。红线：单轮跑通对标再扩双轮车；M0.3 双向
接线（你的 ParticleMbdCoupling）+ 设备自适应测试（吸取 C 流化床那条 GPU 设备教训）。
交付：scripts/showcase/case3_wheel.py + 轮转推沙画面（颜色=接触力）+ 牵引力-滑转率曲线 +
一页说明（体现：MBD-DEM 双向，对口 FDEM）。模型 D Fable 5。F 配合沙床生成 + 对标。
前置：D MBD M0.3 已合 main（现在可开始组装单轮）。
```

### 派单 4 — 可微标定（E 主导 + F，4a 现在 / 4b 等 C）
```
showcase 案例 4：可微标定（皇冠，对口冯教授 ML/data-driven 方向）。
4a（现在可做，PoC-2 已绿）：给目标休止角（如 30°），autodiff 梯度反解滑动/滚动摩擦 μ/μ_r。
4b（等 C 落 E-INFO-1/2 闭合 params 一致后）：给目标终端速度/压降曲线，autodiff 反解
SN/Ergun 闭合系数（"可微×多物理"护城河交点）。对标：① autodiff 梯度下降 vs 传统
步数 autodiff 5/bisection 5 持平/网格 16（诚实不夸大）② 敏感性谱 ∂α/∂μ_r≈4×∂α/∂μ_s（一次 backward 免费，真护城河）③ 多参数 O(K) 反向 ④ 反解精确命中。接触梯度边界诚实（耗散窗+软化+FD）。
交付：scripts/showcase/case4_calibrate.py + 收敛曲线对比图（autodiff N 步 vs bisection M 步）+
参数敏感性谱 + 端到端"给目标→反解参数"demo + 一页说明（体现：端到端可微护城河，EDEM 做不到）。
模型 E Opus（PoC 包装）+ F 集成。前置：4a 无；4b 等 C INFO-1/2。
```

### 前置依赖矩阵
| 案例 | 主导 | 前置 | 可启动时机 |
|---|---|---|---|
| 1 螺旋 | F | 无 | **现在** |
| 3 terramech 单轮 | D | D M0.3（已合）| **现在** |
| 4a 接触标定 | E | PoC-2（已绿）| **现在** |
| 2 流化床 | C | C 流化床合并 | 等 GPU gate 绿 |
| 4b 曳力反解 | E | C 合并 + INFO-1/2 | 等 C |

---

## 备注
- 案例 2/4b 在 C 流化床合并完成后启动；案例 1/3/4a 现在即可并行（不被 C 阻塞）。
- 案例数据/几何不进 git（CLAUDE 约定）；大规模跑用云 GPU（遵守 GPU 仲裁 + cloud_run 教训）。
- 位级确定性可作为**每个案例的统一附加断言**（双跑 bitwise），低成本强卖点。
