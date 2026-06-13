# D2 预研备忘 — DEM→FEM 一致节点载荷的可微性裁定

> A 综合 4 份溯源分析（A/B/C/D，ultracode Workflow `wf_044105d3`）+ 对抗审一遍（§7）。
> 所有 file:line 已核对当前代码树。标注「A 提案，待 E 反馈」为需 E 在 harness 中确认/实现的项。
> **先读 §7 的对抗裁定**——它确认中心主张成立，并修正了 §1 表对 θ=E 的过保守标注。

## 1. 不连续点 taxonomy（θ → 接触力 → 一致节点载荷 → FEM 平衡 → deflection）

对 D2 目标（**sustained contact 下的 steady deflection**）而言，链路远比 impact/transient 良性：
活动集冻结、每颗粒固定在某面、vn≈vt≈0、stick/slip 已定。真正的非光滑点按严重度：

| # | 非光滑点 | 位置 | 性质 | 对 D2(steady) 严重度 |
|---|---|---|---|---|
| 1 | **closest-FACE 切换**（`q.face` 在网格 edge/vertex 跳变 → barycentric 把载荷派给另外 3 个 FEM 节点） | `sim.py:537-539`；`particle_fem.py:117-125` | d(节点载荷)/d(位置) 跳变（载荷去向离散切换） | **MED**（仅 θ=位置；**θ=E 见 §7：恒 0**） |
| 2 | **friction stick↔slip**（Coulomb 锥投影） | `sim.py:308-313`；MD 锥 `:285-288` | C0 kink；stick 内 dF/dμ=0，slip 内 dF/dμ=fn·dir | **MED**（θ=μ）；**θ=E 见 §7：恒 0** |
| 3 | **活动集 membership**（颗粒进/出接触） | pair `sim.py:482`；wall `:519`；mesh `:541`（`dm<ri`） | 整数事件，δ=0 处力从 0 跳起 | **LOW**（冻结集后伴随永不见；仅 grazing δ≈0 残留） |
| 4 | **MD 立方根 stick-fraction** | `sim.py:275`（floor `MD_TH3_FLOOR=1e-6`） | gross sliding 伴随→∞，被 floor 限到 ~3.3e3 | **LOW**（仅 MD 模式；LINEAR/Hertz 无） |
| 5 | `fn_pos=max(fn,0)` 钳位 + Hertz `sqrt(δ)` δ→0 刚度爆 | `sim.py:214`、`:205` | max kink / 单边 ∞ 刚度 | **LOW/inert**（sustained vn≈0、δ 远离 0） |
| 6 | barycentric clamp-renormalize（`max(w,0); w/=s`） | `particle_fem.py:80-85` | C0 kink，仅 cp 略出面 | **LOW/inert**（cp 由 `mesh_eval_position` 保证在面内） |
| 7 | 观测量 `observable_maxu`（argmax 切换） | `fem_diff.py:252-255` | piecewise-linear | 用 `observable_probe`（`:248-250`，线性）规避 |

**关键判断**：D2 的 steady + 冻结集配方下，对安全 θ（E/kn/ν）的实际威胁几乎为零；#1/#2 只在 θ 直接移动
几何（位置/μ）时一阶触发。最危险工程项 = **#1 closest-face 切换**，对「冻结集但不冻结 face 索引」隐形。
（⚠️ §7 修正：对 **θ=E + detached f_ext**，#1/#2 贡献**恒为 0**，非二阶。）

## 2. given-contact-set 有效性裁定

**总导数分解**：`dL/dθ_true = dL/dθ_frozen + Σ_{切换边界接触}(节点载荷跳变)·(接触穿越边界速率)`。
冻结集伴随**只算第一项**（`CONTRACT.md` S2：x* 冻结活动集、对给定接触求导、丢 ∂set/∂θ）。

**精确条件**：frozen-set = true ⟺ x* 处 ∂A/∂θ=0，即每接触在其模式内部：(a) 无接触在 δ=0
（`sim.py:541`），(b) 无切向弹簧在锥边 |T|=μ·fn_pos（`:308-313`），(c) 无法向反力 fn=0 截断（`:214`）。

**逐 θ 裁定**：
- **θ=E：一向架构（F1 rigid+static mesh）下 frozen-set dL/dE 恒精确，与 marginality 无关。** 支撑 S2 的硬结论。
  活动集 A 由 `δ=ri−dm`（`sim.py:537-541`，刚性网格最近点距离）决定，**不依赖 FEM E**；mesh 不回写
  （`particle_fem.py:9-14` + static guard `:256-259`）⇒ ∂A/∂E=0 exactly。
- **θ=kn：内部精确，仅接触压锥边时漏项。** δ 几何与 kn 无关 ⇒ 开/闭切换不随 kn 移；但 `f_cap=μ·fn_pos∝kn`
  ⇒ stick↔slip 切换随 kn 移。法向主导 deflection 漏项小；切向敏感观测量以锥边接触为主误差源。
- **θ=μ / 位置 / 半径：本质 set-changing。** 出 D2/D3 范围，需显式 ∂set/∂θ。

**失效模式**：
- **A（canonical miss）**：接触 δ≈0，θ 让其开/闭 → 整份 barycentric 载荷有限跳变；FD golden 跨 δ=0 会 O(1) 不符。
- **B（two-way 破坏 E-精确性）**：F2/F3 下 FEM 变形回写网格 + BVH refit（`particle_fem.py:398-411`），
  `dm=dm(x*(E))` ⇒ ∂A/∂E≠0。**E-精确性专属 one-way 刚性网格。**
- **量级**：非 marginal 下 E 漏项恒 0、kn 内部漏项为 0 ⇒ D2 误差由 **fp64 solver 地板（rel~1e-3）主导**，
  given-contact-set 假设**不增加误差**。

## 3. 推荐 D2 路线（A 提案，待 E 反馈）

| 优先级 | θ | 观测量 | 安全性 | 备注 |
|---|---|---|---|---|
| **首发** | **E（杨氏模量）** | `observable_probe`（线性 deflection） | **最安全 + 最高价值**（材料标定即 demo 目标） | frozen-set 恒精确；Lamé `fem_diff.py:41-42` C∞ |
| 次级 | **kn**（仅 MODEL_LINEAR） | probe | 内部精确 | DEM 刚度轴交叉校验；`fn=kn·δ` `sim.py:202`。Hertz 下勿暴露 kn（刚度轴=e_star/E） |
| 次级(D3) | ν | probe | 中（1/(1−2ν) 奇点） | bound ν≪0.5；信息量低于 E |
| 自检轴 | F（外载） | probe（FEM-only） | 仅 infinitesimal/frozen 安全 | L∝F 线性 → 廉价自检 |
| **避免** | μ / 位置 / 半径 | — | set-changing | 出 D2/D3，需显式 ∂set/∂θ |

**冻结配方（A 提案，linchpin）**：真正 settled 的 x* 处，冻结并物化为常量稀疏映射 `v2n + barycentric weights`：
1. 活动接触集 A（排除 δ < 数·fp32-ulp 的 grazing 接触）；
2. **`q.face` 面索引 + barycentric 权重**（#1 漏项关键——仅冻结集不够，determinism 保险）；
3. **stick/slip 状态**（仅 θ=μ/位置时必需；θ=E 不必，见 §7）；
4. F1 载荷在 x* 一次性算出，作常量 `scene['f_ext']` 喂 fp64 `DiffFemForward`；**不 tape 穿 `_fem_stage_force`/`_barycentric`**。

⚠️ 仓库**尚无** face-freeze 实现（`adjoint_steady.py` 是无 mesh-face 的光滑流体类比）。E 须从零建——真工程风险，非数学风险。

## 4. E-playbook 迁移 + fp32 精度计划

**迁移裁定**：接触-diff playbook 的硬机器（window E-14 / soft-clamp q=8 / MD_TH3_FLOOR #29）**全在冻结侧**
（`contact_response` `sim.py:166-300` 算被冻结的反力，d/dθ=0），**不在 D2 梯度路径**。只迁移光滑端脚手架：
case4b/PoC-3 不动点伴随 + (E,ν) params-leaf + fp64 + tape 卫生。barycentric 一致节点载荷冻结集下 diff-trivial
⇒ **mesh-vs-particle 非新问题**。

**fp32 不绑定 D2 伴随**：`DiffFemForward` 是 fp64 + (E,ν) params-leaf（`fem_diff.py:18-21,36-43,198`）；生产
`FemSolid` 把 lam/mu 烘焙为 Python float、**对材料不可 autodiff**（`fem_explicit.py:470,580`）。fp32 `FemSolid`
仅**前向**生成冻结反力（一次 host readback `mw_force`/`mw_point` @ x*）。

| 项 | A 提案值 | 依据 |
|---|---|---|
| 验收 tol | **rel < 1e-3**（fp64 路径上是 solver-tolerance/conditioning 地板，非 fp32 舍入；**前提：接缝绑 fp64，见 §5/§7**） | case4b `adjoint_steady.py:259` 匹配 golden ~1e-3 |
| FD 步长 | 中心 FD on E，h_rel ∈ {1e-2,1e-3,1e-4} 报 1e-3 收敛，相邻 rtol<1e-2 gate | 复用 `fd_reference_fem.py`，换 scene 加冻结 f_ext |
| 点积自检 | `⟨Jᵀv,w⟩=⟨v,Jw⟩` K 对称 ⇒ fp64 ~1e-10（FD 无关；**仅验 K 对称，不验 θ 路径，见 §7**） | `CONTRACT.md` |
| 禁项 | **绝不 FD 穿 fp32 显式求解器测梯度/谱**（A 实测 ρ 0.86~1.9 乱跳，已弃） | `CONTRACT.md` 精度铁律 S2 |

## 5. 开放风险 + E 的 D2 harness 该建什么

**开放风险（按优先级）**：
1. **求解器接缝（最高优先核实）**：D2 `run_to_rest`/`step` 绑 fp64 `DiffFemForward` 还是 fp32 `FemSolid`？
   代码意图 fp64（`fem_diff` docstring），但 `FemCoupler.update` 布线到 `self.fem.step`（`particle_fem.py:397`）。
   **接缝 = 「fp32-前向造载荷」与「fp64-前向被微分」之间的桥。E 必须先确认**；若只暴露 fp32，材料梯度结构上不可得。
2. 两次最近点查询一致性：`sim.py:537`（ri@pi）vs `particle_fem.py:115`（max_dist@cp）—— on-surface 应同 `q.face`，
   但**仓库无断言**；冻结时 face 不符会静默错路载荷、腐蚀（本应精确的）dL/dE（见 §7 caveat 5）。
3. 接触模型：**先跑 MODEL_LINEAR**（`fn=kn·δ` `sim.py:202`）隔离锥 kink；Hertz/MD 后续。
4. run_to_rest 收敛不够紧 → δ≈0 接触 chatter；须在真 settled x* 采冻结集（|cn·vn|≪kn·δ）。
5. G-line PARAM_TARGETS 仅 E/ν（则 E-精确成立）还是含 DEM kn（可移 stick/slip）——待 S3 scope（当前仅 gidaspow_*）。

**E 的 D2 harness（A 提案）应建**：
1. **冻结模块**：settled x* 提取 A + `q.face` + barycentric 权重 + (θ=μ/位置时)stick/slip，物化常量 `f_ext`（从零建）。
2. **可行性诊断（E-14 扩展）**：每接触查 `|δ|<δ_tol`、`|fn|<fn_tol`、`||T|−μ·fn|<tol`；命中则降置信/smoothed gate。报 min|δ| + cone margin 约束 FD 步长。
3. **架构断言**：`bidirectional==False`（守 E-精确）；θ 仅 FEM params-leaf + f_ext detached 常量（使穿 contact_response 求导结构上不可能）；两次 mesh 查询 face 一致。
4. **双场景验证**：先 non-marginal 验 frozen 伴随 vs FD 达地板（隔离 fp 误差）；再 marginal 演示漏项失效、文档化边界。
5. **冒烟**：`DiffFemForward` + 冻结 f_ext，L2b 式 CG 不动点伴随求 dL/dE vs 中心 FD h_rel=1e-3，期望 rel≪1e-3。

## 6. D2 验收门提案（A 提案，待 E/Codex 反馈）

| 门 | 判据 |
|---|---|
| **D2-G1 自洽** | 点积自检 `⟨Jᵀv,w⟩=⟨v,Jw⟩` rel < 1e-10（fp64 线弹性 K 对称，FD 无关；**仅验 K 对称**） |
| **D2-G2 金标准** | adjoint dL/dE vs Codex 中心 FD（冻结 DEM 载荷）**rel < 1e-3**，h_rel ∈{1e-2,1e-3,1e-4} 相邻 rtol<1e-2 |
| **D2-G3 次级轴** | dL/dkn（LINEAR）vs FD rel<1e-3；dL/dF（FEM-only）vs FD rel<1e-3 |
| **D2-G4 冻结正确性** | x* 所有 active 接触满足三 interior 条件（min\|δ\|、cone margin、fn>0 超 tol）；FD 步长 < min\|δ\| 切换尺度；**两次 mesh 查询 face 一致断言通过（freeze-time 正确性，非文档摆设——见 §7 caveat 5）** |
| **D2-G5 边界文档** | marginal 场景**显示** frozen 漏项失效（FD vs adjoint O(1) 不符），证 G4 必要；docstring 声明三重冻结为 documented modeling choice |
| **D2-G6 路径纯净（真正守中心主张的门）** | 断言 `bidirectional==False`、θ=FEM params-leaf only、f_ext=detached const、伴随跑 **fp64 `DiffFemForward`**（非 fp32 `FemSolid`）；禁 FD 穿 fp32 |

---
**一句话裁定**：D2 走 **θ=E + `observable_probe` + 一向 F1 刚性网格 + fp64 `DiffFemForward` + f_ext detached 常量**，
frozen-set dL/dE 数学上**恒精确**（∂A/∂E=∂f_ext/∂E=0），唯一实际误差源是 fp64 solver 地板（rel~1e-3）。
最大工程风险：**从零实现 face-freeze（determinism 用）** 和 **确认求解器接缝绑 fp64**——非数学风险。

## 7. 对抗审裁定（A verify pass，2026-06-13）

**中心主张 holds = TRUE。** 审者尽力反驳未能击破，逐条对码核实：
- **E-exactness 验为精确（非近似）**：F1 一向下绑定 mesh 不动、BVH 不 refit（`particle_fem.py:9-14`,
  bind guard `:256-259`, update guard `:377-381`, `owned_meshes=()`）；活动集门 `dm<ri`（`sim.py:541`）纯几何、
  不依赖 FEM E；staged `mw_force=-spatial_bottom(ft)`（`sim.py:577`）由 DEM 材料 `es_t/kn_t` 算、非 FEM E。
  ⇒ 喂 `DiffFemForward` 的常量 f_ext 真 E-无关 ⇒ **∂A/∂E=0 且 ∂f_ext/∂E=0 精确成立**。
- **fp32 接缝确认真实且 load-bearing**（memo 最佳捕获）：`DiffFemForward` fp64 + params-leaf（`fem_diff.py:181-198,217`）；
  `FemSolid` fp32 且烘焙 `float(self.lam/self.mu)`（`fem_explicit.py:470,580`）**对材料根本不可 autodiff**（非仅 fp32 噪声）。

**关键修正（审者指 memo 过保守）**：对 **θ=E + detached f_ext**，#1 closest-face 切换 与 #2 stick/slip 对 dL/dE
贡献 **恒为 0**（不是 §1 表的 MED/LOW-二阶）——f_ext detached + θ 只进 FEM params leaf ⇒ 接触/barycentric/face 路径
结构上 d/dθ=0，任何阶都不漏。triple-freeze 对 θ=E 的**正确性非必需**，只是 determinism/robustness 保险；它对
position/radius/μ（AVOID 轴）才必需。

**5 条精炼 caveat（非反驳）**：
1. θ=E 的 triple-freeze 非正确性必需（仅 determinism）；face-switch/stick-slip 对 dL/dE **恒 0**。§1 表标注偏保守。
2. **D2-G1 点积自检只验 FEM 算子 K 的对称性，不验 θ-梯度路径/冻结**——不能查出错的/未 detach 的 f_ext、fp32 接缝、face 不符。
   **别让 G1 通过替代 G4/G5/G6**；真正守中心主张的是 **G6**。
3. 「rel<1e-3 是 conditioning 地板非 fp32 舍入」**仅当伴随+前向都跑 fp64 `DiffFemForward`**。若接缝路由到 fp32 `FemSolid`，
   1e-3 变 fp32 地板**且材料梯度结构上不可得**。**报 1e-3 前先解接缝。**
4. E-精确性**以 PARAM_TARGETS 仅 FEM 材料为条件**（当前 `calibration.py:31-34` 确无 kn）。若 S3 后注册 DEM `contact_stiffness`，
   dL/dkn **会移 stick/slip 集**（`f_cap=μ·fn_pos∝kn`）——kn 仅对法向主导 deflection 内部精确，锥边接触漏；harness 须先查 cone margin（G4）；Hertz 勿暴露 kn。
5. 仓库无断言保证 `sim.py:537` 与 `particle_fem.py:115` 返回同 `q.face`（不同 ri/max_dist、不同 pi/cp）。θ=E 下虽 moot，
   但 harness 的 face 一致断言（G4）**是 freeze-time 正确性要求,非文档摆设**——冻结时 face 不符会静默错路常量载荷、腐蚀本应精确的 dL/dE。
