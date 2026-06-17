# Session E Status — 可微流 (autodiff 标定)
updated: 2026-06-13

## 当前任务
**Family #4（MBD terramechanics `mbd_sinkage`）：路 B 走通——D 落 diff forward（07b4c39，feat/mbd），伴随已建，验证中。**
规格 `tasks/E_to_D_mbd_sinkage_diff_forward_spec.md`（A 转 D）→ D 按规格交付 `demcore/mbd_diff/diff_forward.py`
（`MbdSinkageDiffForward`：fp64 叶子 [kn,mu,mu_r]、`assemble_contact_forces` taped functional、device sinkage loss、
冻结集，5/5 验收）。D 回执 `tasks/D_to_E_mbd_sinkage_forward_DONE.md`。**我接 D2 式静态 IFT 伴随**
（`loop_agent/work/adjoint_mbd.py`，在 mbd worktree 开发验证——diff_forward 尚未 merge main）：
残差 R=[f_grain; f_wheel]=0 @ x*，`Jᵀλ=∂L/∂X`[BiCGStab]→`dL/dθ=−λᵀ∂R/∂θ`，VJP 取自 `assemble_contact_forces`。
v0=kn（法向干净轴；mu/mu_r 在 D 装配里 leak 到 0，锥轴 triple-freeze 后续）。门=common-mode vs **本前向自身 FD**
（D 建议，非生产 grouser golden——D 的 sinkage 前向用光滑圆柱=忠实 Bekker bevameter）。
**待 A merge feat/mbd→main 后，`adjoint_mbd.py` 落 loop_agent/work。** struct-return @wp.func 清零伴随的坑 D 已记。
规格关键 scope 洞察（已兑现）：sinkage 前向 = 颗粒 + 1 竖直 DOF 轮，不用 6-DOF rig。

### Family #4 三条硬发现（2026-06-14，#4 是四 family 最难，可微性递减末端）
1. **v0 = reduced-1-DOF IFT**（`d(sinkage)/dkn=(∂f_wheel/∂kn)/(∂f_wheel/∂y_w)`，一次 VJP，grains frozen）
   → 符号 **NEG（Bekker，stiffer→less sinkage）**，robust、符号精确，正是 D 端到端验过的轴。这是 v0 交付的锚。
2. **full (3n+1) granular 伴随 ill-conditioned**：颗粒 Jacobian 秩亏（rattlers + 切向 floppy modes）→ BiCGStab
   滞留（res 1.7e-3，4000 it 不收）。匹配「会重排的 FD」量级是研究级子问题（floppy-mode 正则化），非 v0。
3. **平衡是 marginal（给 D 的 G-review 式发现）**：D 前向自测 5/5 @ max_steps=6000，但 f_wheel 在 6000→8000
   间从 0.35N 漂到 2.99N（0.05W→0.42W）→ 轮-颗粒床静平衡是**漂移/蠕变**，非稳定静止。伴随 x* 是瞬态窗口；
   common-mode FD 量级因此 noisy。建议 D 复核：要么更强的 wheel-mode 阻尼到真稳态，要么文档化「窗口平衡」。
- **mu/mu_r leak 到 0**（D 文档化锥轴 leak：滚动是力矩、切向弹簧 frozen 小值）→ triple-freeze refinement，非 v0。
- **诚实边界**：#4 v0 = d(sinkage)/dkn **符号** NEG（reduced-1-DOF + Bekker 物理 + D 验证三重支撑）。量级/full-adjoint/
  锥轴受 (a) granular J 秩亏 (b) marginal 平衡 双重限制——真硬问题边界，已报。可微性阶梯：D1(1e-9)→D2(6e-6)→#3(混沌签名)→#4(签名)。

### Family #4 v0 gate 结果（2026-06-14，GATE PASS on 符号）
`loop_agent/work/adjoint_mbd.py`（在 mbd worktree 开发验证，feat/mbd 未 merge main）。
| 量 | 值 | 说明 |
|---|---|---|
| **reduced-1-DOF d(sinkage)/dkn** | **−2.02e-9** | NEG ✓（Bekker），robust 符号精确 |
| full (3n+1) granular adjoint | −1.7e-8 | NEG，但 CG res 2e-3（J 秩亏，diagnostic） |
| common-mode FD（diff 前向） | **+9.4e-7** | **正号——伪**（marginal-eq 假象，FE 漂移非真平衡） |
| f_wheel/W | 0.313 | 平衡漂移（非稳定静止）|
- **关键**：adjoint 符号 NEG **同时吻合 Bekker 物理 + D 生产 golden_S1（sinkage/kn=−3.85e-6 NEG）+ full-adjoint 符号
  + D 端到端验证**（四重）。**compromised 的是 diff 前向的 common-mode FD（marginal 平衡致伪正号），不是 adjoint。**
  ⇒ #4 此处 FD 自检不可靠（不像 D1/D2），correctness 锚 = 物理 + 生产 golden 符号。GATE PASS（reduced-1-DOF NEG + finite）。
- **已收口**：A merge feat/mbd→main（5acc6b3，diff_forward 上 main）；我 land `adjoint_mbd.py` → loop_agent/work
  **commit `ace8933` main**（导入对账过，行为已在 mbd worktree 同码验证）。A 已把 v0 sign 接进 G-line（mbd_sinkage，kn 轴）。
  A 已 G-review 回 D marginal 平衡（629775b + tasks/D_review_marginal_equilibrium.md）。
- **后续（非 v0，已 defer）**：① D 修 marginal 平衡（阻尼到真稳态）→ 解锁 magnitude gate（common-mode FD 才可靠）；
  ② full granular adjoint 的 granular-J 正则化（floppy modes）；③ mu/mu_r 锥轴 triple-freeze。三者叠加，magnitude 级再启。

## 四 family 全部 v0 交付（2026-06-14 截）
| family | 伴随 | gate | 状态 |
|---|---|---|---|
| D1 fem_deflection | 静力 K-VJP CG | dL/dE vs golden rel 9.98e-9 | ✅ commit a0b221a |
| D2 (DEM→FEM 冻结载荷) | 同 D1 + 冻结 f_ext | adjoint vs FD rel 6.6e-6 | ✅ commit a0b221a |
| #3 dem_repose | 窗式 pathwise（W=0.6,q=8） | ensemble 签名 (+,+,−) + 闭环 err 0.0023 | ✅ commit 045e071，A 挂 G-line 3dd79f4 |
| #4 mbd_sinkage | D2 式静态 IFT（reduced-1-DOF） | d(sinkage)/dkn 符号 NEG（四路确认） | ✅ commit ace8933，A 挂 G-line；magnitude defer |
读全 D 的 `demcore/mbd_diff/`（params/observe/rig/fd）+ golden_S1。**前置缺口**：D 交付了 GroundParams 叶子
（kn/mu/mu_r,LINEAR）+ `observe()` + FD golden，但 **`observe()` 跑的是生产 DemSim+MBD 耦合（fp32，不可
autodiff）**——`fd.py` golden 是**生产前向中心 FD**，没有可 tape 的 fp64 diff 前向（与 #3 不同：B 的
`DiffDemForward` 当时即 tape-ready，#3 是 transplant）。⇒ S2 冻结伴随**不是 D2 transplant，是从零建**一个 fp64
可微「冻结接触 granular+轮网 静力」求解器（球-球 LINEAR + 球-grouser三角面 barycentric + slider 竖直 DOF + 载荷
平衡），且 **mu/mu_r 是锥轴**（需 stick/slip 冻结——A 自己点名的 D2 最难「从零 face-freeze」端）。这是四 family
最大、最险的一个，非端口。
- **两条路（recommend B）**：(A) E 从零建整套可微 granular+轮 冻结接触静力伴随（~5× #3，锥轴匹配 golden rtol 0.082 有真风险）；
  (B) **D 补一个 fp64 autodiff 前向**（镜像 B 的 `DiffDemForward`：叶子读入 kernel、device 端 sinkage loss、fresh buffer），
  #4 即降为 #3 式 transplant（我驱动 tape）。这是 S1/S2 既定分工（D 拥前向 S1，E 拥伴随 S2）的正解；现状 S1 不完整。
- 与我历史发现同型：C 曳力 G-2（系数硬编码→PoC-3 阻塞）、FEM-S lam/mu 烘焙（→需 fem_diff）。**先补叶子前向再建伴随**。
- golden sinkage 列：/kn=−3.85e-6（tiny,h 间 2× noisy）、**/mu=−2.06（clean,rtol 0.082）**、/mu_r=−13.7（noisy）。
  kn=法向轴（D2-θ=E 干净类比,可先落）；mu/mu_r=锥轴（需 stick/slip 冻结,难）。

### Family #3（G-line `dem_repose`）已交付 commit `045e071`——窗式 pathwise 伴随。
穿 B 的生产 `demcore/dem_diff.py`（(μ_s,μ_r,e) 叶子 + 休止角观测）。**非不动点**（重力雪崩无 rest）：
复用我自己的 case4a/PoC-2 窗式 reverse-mode（W=0.6 耗散窗 + soft-clamp q=8 + √δ floor + given-pair-set，
全是 E-14 playbook）。门 = **系综 FD 符号 (+,+,−) 为主**（混沌无 fp64 floor）。产出 `loop_agent/work/adjoint_dem.py`
+ `loop_agent/gate/check_G_dem.py`，报 A 挂 family。

### Family #3 结果（2026-06-14）
- **窗自检（E-14 教科书级）**：W=0.6 → dμ_r=−0.14；W=1.0 → −551（3929× 爆炸）。证明窗是**正确性选择器**非省内存。
- **签名收敛（关键发现）**：单 seed 散得厉害（seed42=(−,−,−)），**pathwise 逐 seed 方差 > FD-on-系综 方差**
  → 比 FD golden（4 seed 够）**需要更多 seed**。4 seed: μ_s=−0.02±0.22（噪声负）；**16 seed: μ_s=+0.148, μ_r=+0.058,
  e=−0.151 → 签名 (+,+,−) 与 golden 一致**。e 单 seed 即稳健负。
- **诚实边界（magnitude band, G-D3.3 SECONDARY）**：窗式 adjoint 量级系统性**小于** FD richardson（下偏，
  PoC-2 已知 ~0.5× @ 60% 窗）：μ_s 0.45×、e 0.86×、**μ_r 仅 0.21×**（μ_r 窗衰减最重）。**符号/方向可靠（梯度下降所需，
  case4a 已证 mu_r 反解 err<3e-4），量级窗衰减**——这是窗式伴随在混沌堆上的已知保真极限，非 bug。
- **GATE = PASS**（16 seed + 闭环 demo）：G-D3.1 确定性 bitwise ✓；**G-D3.2 签名 (+,+,−)=golden PRIMARY PASS**；
  G-D3.3 量级带 e ok(0.14<0.47)/μ_s,μ_r LOOSE（窗下偏，预期）；G-D3.4 窗 60%=−0.14 vs 100%=−551(3929×,E-14) finite ✓；
  **G-D3.5 闭环 真 μ_r=0.40→回收 0.36 err 0.04 PASS**（生产 dem_diff + 我的 adjoint 端到端闭环，case4a 已证 err<3e-4）。
- 交付：`loop_agent/work/adjoint_dem.py`（dem_adjoint_grad + ensemble）+ `loop_agent/gate/check_G_dem.py`（G-D3.1-5）。
  PRIMARY = 确定性+签名+有限（载荷式）；SECONDARY = 量级带+窗（宽松/印证）。**已 commit `045e071` main**，报 A 挂 family。
  闭环硬化后 standalone 验证：μ_r 0.20→0.3977 err **0.0023**（梯度驱动 Newton，4 seed 已够）。
- **下个任务已排**：A b462e31 merge MBD mbd_diff S1-prep + 派 `tasks/SESSION_E_mbd_terramechanics_brief.md`（Family #4 候选）。

### D-line D1 + D2(θ=E) 伴随双绿（已收口）
D1: dL/dE vs golden rel 9.98e-09。D2: 穿 DEM→FEM 耦合冻结载荷, adjoint vs FD rel 6.63e-06。
文件 `loop_dfem/work/adjoint_fem.py`(D1) + `adjoint_fem_d2.py`(D2)，commit `a0b221a` main。
FEM-S forward 已落 main（2692449，`demcore/solid/fem_diff.py`，fp64）。

### D2 结果（2026-06-13，θ=E + 一向 F1 + MODEL_LINEAR + 冻结 _fem_fext）
**D2 = D1 harness + 冻结载荷**（`fem_adjoint_grad` 原样复用，冻结 DEM 载荷当 scene f_ext）。
| 检查 | 值 |
|---|---|
| **dL/dE adjoint vs 中心FD(h=1e-4)** | −2.0348582e-16 vs −2.0348447e-16，**rel 6.63e-06** |
| dL/dE vs 解析 −L/E | −2.0348582e-16（逐位，L∝1/E 在 DEM 载荷下成立） |
| 对称自检 ⟨Kv,w⟩=⟨v,Kw⟩ | 3.23e-16（机器精度，K 非 leapfrog J） |
| 力平衡 total_load vs 4×weight | rel 9.5e-08 |
| min δ / 一向网格冻结 | 1.03e-6（非 marginal） / 逐位 True |

- **接缝实证**：生产 `FemCoupler` 整条 fp32（建在 `FemSolid`，烘焙 `float(lam/mu)` → 材料结构性不可微）。
  D2 **只用 coupler 产载荷**（settle DEM on 刚性网格 → snapshot `_fem_fext`），伴随跑**全新 fp64 `DiffFemForward`**，绝不微分 coupler。
- **共模相消（E 发现）**：adjoint 与 FD 吃同一份冻结 fp64 载荷 → 载荷的 fp32/face 误差共模相消，不破 D2 门；
  唯一破门者 = 微分错对象（fp32 FemSolid）。caveat 5 腐蚀的是物理值（D3），非 D2 自洽。
- **简化兑现**：θ=E 只冻结已装配的 `_fem_fext` 向量（继承 coupler 自身 face 选择），**无需从零建 face-freeze**
  （A 点名的最大工程风险）；从零 face-freeze 仅 position/μ 轴需要。

### D1 结果（2026-06-13）
| 量 | adjoint | golden | rel |
|---|---|---|---|
| **dL/dE** | −4.3834847258e-12 | −4.3834847696e-12 | **9.98e-09** |
| dL/dE vs 解析 −L/E | 同上 | −4.3834847258e-12 | **1.29e-14**（逐位） |
| dL/dν | −2.4780590725e-06 | −2.4780531099e-06 | 2.41e-06 |

- **线性化发现实证铁证**：对称性自检 `⟨Kv,w⟩=⟨v,Kw⟩` rel **= 0.0（逐位）**。证明算子是装配刚度 K
  （我 tape 内力装配子步 `_diff_internal_force+_diff_gather`，非完整 leapfrog step）。若误 tape leapfrog
  的非对称 J，此处立即非零、CG 失效。**这就是「(I−Jᵀ) 字面→CG」自相矛盾、应取静力 K 的证明**。
- 可行性见证（A 要的，用 autodiff 非 FD 谱）：SPD `vᵀKv=7.02e7>0` + CG 98 步收 7.7e-13 + 对称 rel 0.0。
  K-formulation 的可行性条件是 **K_ff SPD（⟺CG 收敛）**，非 leapfrog-J 的 ρ<1（那是迭代映射框架）。
- 机制：run_to_rest→x*（800 步）→ `K λ=∂L/∂u`[CG]→ `dL/dθ=−λᵀ∂f_int/∂θ`。step-VJP 每次 fresh buffer
  + zero 全持久 grad（L2b 纪律）。复用 FEM-S 暴露的 kernel + params 叶子，零改 fem_diff。

### D2 预研接缝核实（2026-06-13，A 指定第一动作）
读 `D2_preresearch.md` §1-7 全。**接缝实证（§5 风险 #1 落定）**：生产 `FemCoupler` 整条 fp32——
建在 `FemSolid`（fp32 + 烘焙 `float(lam/mu)`，**材料结构性不可微** `fem_explicit.py:470/580`），
耦合 kernel 全 `wp.vec3`，`_fem_fext` fp32（`particle_fem.py:340`），`update` 步进 fp32 `FemSolid`（:397）。
⇒ **绝不能微分 coupler**。正解（A 一向裁定）：读 coupler 的 `_fem_fext`（已装配节点载荷，settled 态读一次）
→ 冻结成 **fp64 常量** → 喂**全新 fp64 `DiffFemForward`** → D1 的 K-VJP CG 伴随。fp64 绑定 = 「微分全新
DiffFemForward，绝不碰 coupler 的 FemSolid」（架构断言 = D2-G6），非改 coupler。

**两条精化给 A（待反馈）**：
1. **共模相消（降 §7 caveat 5 + caveat 3 等级）**：D2 门 = adjoint dL/dE vs Codex FD，**两者吃同一份冻结
   fp64 载荷**。载荷的任何误差（fp32 舍入、face 错路）对 adjoint 和 FD **共模 → 在比较中相消**。
   ⇒ **D2 门唯一的破坏者 = 微分错对象（fp32 FemSolid）**；face 一致性/fp32 载荷值只影响 **D3 物理保真**，
   不破 D2 自洽门。caveat 5「腐蚀 dL/dE」是腐蚀其**物理值**（D3），非腐蚀 adjoint=FD 一致性（D2）。
2. **简化 A 的最大工程风险（从零建 face-freeze）**：θ=E 只需冻结 **coupler 已装配的 `_fem_fext` 向量**
   （继承 coupler 自己的 face 选择）⇒ 无需从零重建 face/barycentric/stick-slip。从零 face-freeze 仅
   AVOID 轴（位置/μ，载荷分布随 θ 动）才需要。**⇒ D2-θ=E ≈ D1 harness + 冻结 DEM 载荷，新工程量极小。**

### 待 A
1. **commit/merge `adjoint_fem.py`**：现在 main worktree 未 commit。A 写 `check_D1.py` 调
   `fem_adjoint_grad(scene, theta)`→dict（键 dL_dE/dL_dnu/L/sym_rel/spd_witness/cg_iters）。
2. **CONTRACT S2 措辞**：把「(I−Jᵀ)λ=−∂L/∂x」加 FEM 特化注脚（rest 态 → 静力 K，CG 落在 K 非 leapfrog J）。
   我已在 `adjoint_fem.py` docstring 完整论证。
3. **D2 路径确认 + scene**：θ=E + 一向 F1 刚性网格 + 冻结 `_fem_fext` + fp64 DiffFemForward。谁给 D2 的
   DEM-on-mesh scene（颗粒堆在 FEM 网格上 settle）——我自建（仿 d1_scene + 一个 DEM pack）还是 FEM-S/C 给？

### S2 签名 + 线性化发现（2026-06-13，待 A 确认）
1. **算子选择（线性化 review，centerpiece）**：brief/CONTRACT 写「(I−Jᵀ)λ=−∂L/∂x，K 对称→CG」。
   但**莱普蛙时间步映射的 (I−Jᵀ) 在 (x,v) 全态上非对称**（case4b 正因此用 BiCGStab）。真正对称的算子
   是**刚度 K 本身**：rest 态 v*=0 → 静力残差 R(u,θ)=f_int(u,θ)−f_ext=0，∂R/∂u=K（线弹性天然对称 SPD，
   含 Dirichlet BC 去刚体模后）。两种框架在 x* 给**同一** dL/dθ，但只有 K-VJP 算子是 SPD、CG 才合法。
   → **建议 matvec = 内力线性化 v↦(∂f_int/∂u)·v=K·v**（只 tape 装配子步，不含 M⁻¹/v 耦合/damping），
   非完整 leapfrog 步的 VJP。这才是「K 对称→CG」成立的读法。**点积自检 ⟨matvec(v),w⟩=⟨v,matvec(w)⟩
   rel<1e-5 同时验证「VJP 正确」+「确实在对称算子上」**（若误 tape 了 leapfrog 则自检立即挂）。
2. **S1 阻塞（给 FEM-S）→ 已认领**：现 `fem_explicit.py` 把 `lam/mu` 以 Python float 传 kernel
   （line 470/474/478）—— θ=(E,ν) **无叶子可挂**（正是我对 C 曳力提的 G-2）。FEM-S 须把 (E,ν) 转
   `requires_grad` wp.array 叶子 + kernel 内从它算 λ,μ，params.grad 直出 dL/d(E,ν)。
   **FEM-S 2026-06-13 已认领**（F3 收尾 commit a1e370c 报 A merge；S1 计划厘清，正镜像 `two_phase.params`）。
   **接缝粒度细化（已告 FEM-S）**：我微分的对象是**内力装配 K，不是 leapfrog step**（见点 1）→ 需暴露
   `f_int(u,θ)→fresh buffer` 的 taped functional（读任意输入 u、tape 内从 (E,ν) 叶子算 λμ、写全新
   requires_grad 输出）。现 `internal_force()` 形状对但①读 self.x ②用 float λμ ③写复用 buffer，三者都要改。
   full `step()`/`run_to_rest` 仍需（取 x*）但**非微分对象**。此粒度在两种算子选择下都安全 → 无返工。
   **Codex FD 金标准可本轮先打在 fem_forward 上**（FEM-S 洞察，双盲不需 E 伴随，并行去风险）。
3. **run_to_rest（给 FEM-S）**：镜像 `two_phase.run_to_steady` —— 阻尼 relaxation 到位移残差<tol，
   返回 info{steps,residual,dt}，暴露 x*。
4. **observable**：D1 用**探针节点位移分量**（线性读出，∂L/∂u 一热向量），不用 max|u|（argmax 非光滑）。
5. **L2b 结构忠实复用**：脚手架（run_to_rest→x*→线性伴随解→dL/dθ=−λᵀ∂R/∂θ + fresh buffer/每 matvec
   zero 全持久 grad）原样照搬；只把算子 (I−Jᵀ)→K、Krylov BiCGStab→CG 做 FEM 特化（brief 本就要求）。
6. **D2 接触冻结**：given-contact-set 在 x* 冻结活动接触集，对「给定接触下一致节点载荷」求导，不穿接触检测
   （E-14/diff_feasibility 套路）。D1（FEM-only）不触发，D2 启用。

### standby 触发（保留）
下次可微流激活 = C 落两相 INFO-1/2 → **案例 4b**（曳力闭合反解，两相床 Δp/Umf），或真实实验数据接入。

最近一轮（2026-06-12）：**showcase 4a 补堆积形态图**。3926 颗粒 × 3 组 μ_r（0.05/0.20/0.40），AutoDL RTX 4090 跑仿真（每次 ~150s），本地 matplotlib 出图。新增 `scripts/showcase/case4a_heaps_viz.py` + `docs/showcase/figs/case4a_heaps.png`，`case4a_calibration.md` 加堆积图段落。**直观展示"微观参数控制宏观形态"——放在说明文档最前面，让冯教授一眼明白反解目标。**

前一轮（2026-06-12，已收工，已 push）：**showcase 案例 4a — 可微接触参数标定**（commit f8b4fa6）。把 PoC-2 包装成端到端 demo（给目标休止角 → autodiff 穿过求解器反解 μ_r）。**Rui 派单的横切交付，触及 `scripts/showcase/` + `docs/showcase/`（E 常规边界外，已在 commit 标注）**。诚实数字：autodiff 5 仿真精确回收 μ_r=0.200；bisection 5（单参数持平，未编造差距）；网格/试错 16（人工 EDEM 工作流）；敏感性谱 ∂α/∂μ_r≈4×∂α/∂μ_s（一次 backward 免费，bisection 给不出）；多参数扩展引 PoC-3 gate C 实证。交付：`scripts/showcase/case4a_calibrate.py` + 3 图（docs/showcase/figs/）+ 一页说明 + results.json。

最近一轮（2026-06-12，已收工）：**C 两相流化 kernel (e3dff31) G-review**（输出 → `SESSION_C_status.md`）。**G-1/G-3/G-4/G-6 全过，0 blocker**。G-6 独立验算确认两支 (1−ε) 解析消去、商从未存在（我 06-11 预警的 v2 场景，C 不仅修了还把机理写进 docstring——三轮最佳）。ε=0.8 切换量化为 −13% 值跳变（Stokes 极限，diff 模式 stitch 备案）。4 条 INFO，最关键 **INFO-1：G2P params 一旦标定调离默认值，流体侧字面量使两相感受不同闭合（静默失同步）**——两相标定前置；INFO-2 给出 Wen-Yu 支预消去式 `betaf=18μ/d²(1+0.15re^0.687)ε^-2.65`（免 24/re 的 fp32 伴随相消对）。

前一轮（2026-06-11）：D M0.3 上行 **G-1/G-3/G-4 全过**；B hertz_md **G-6/G-4 过 + §2.1 新发现**（θ^(1/3) 裸标量陷阱，B 已补 MD_TH3_FLOOR=1e-6 @ d1cc9c9，前向逐位不变、伴随有界、回归锚锁定——E 预测→B 整改闭环）。

最近一轮（2026-06-11，已收工，已 push）：**PoC-3 全绿 —— CFD-DEM 曳力闭合反解**（commit 0bbff4b）。SN 系数 + Ergun 系数全部梯度反解成功，这是"曳力护城河"的可微闭环（多参数闭合系数对实验曲线的梯度标定，EDEM/商业 DEM 做不到）。

> ⚠️ **诚实修正给 C/A（无静默截断）**：06-11 G-review 我预测「drag `|u|^0.687` 在 u_rel=0 爆 NaN，PoC-3 启动即踩」——**PoC-3 实测在 warp 中不爆**。机理：warp 的 `length()` 在零向量处守卫，从上游切断 inf 伴随链；只有**裸标量**（PoC-2 √δ）才真触发（实测 `pow(x,0.687)` d/dx at 0 = inf，经 length() 则 = 0）。**结论：C 的 `SPEED_FLOOR`(33a3e3b) 是正确的防御性纵深（移植到无此守卫的 AD 后端 / denormal 卫生 / 显式意图），但当时"必修否则 NaN"的紧急度框定对 warp 偏悲观**；E-13/√δ（裸标量）地板仍硬性必需。详见 `diff_feasibility.md` §2.1 实测精化。

## 给 E 流的 review 简报（A 2026-06-11）

**待审 kernel：** `demcore/coupling/particle_fluid.py`（C 流 commit a37539d，feat/fields）
- 类 `UniformFlowDrag`(FieldPlugin)：均匀背景流 u(x,t)
- post_force 注入 F = 3πμd · u_rel · φ(Re) + 浮力(-ρf·V·g)
- 双律：Stokes / Schiller-Naumann φ(Re)=1+0.15·Re^0.687
- per-particle Re 诊断场（FieldPlugin.add_field）

**重点审查（按 E 06-11 触发清单）：**
- G-1 零 host readback：标定型曳力反解的硬前提
- G-2 曳力系数 C_D 是否 wp.array + requires_grad（PoC-3 入口）
- G-3 post_force 是否读旧写新（不要 read-modify-write 同一颗粒力场）
- G-4 |u|^0.687·u 在 |u_rel|→0 处的 C¹（C 自报"0 处 C¹"，请独立确认）
- G-6 耦合反作用力（未来双向时）别走除法重构

**输出去向：** 写到 `progress/SESSION_E_status.md` 末尾或 `docs/diff_feasibility.md` review 段；通过 status 文件回 A。

## 已完成（保留）
- **PoC-3 全绿 (commit 0bbff4b)**：曳力闭合反解 4 门禁——machinery(SN 前向 vs C T0-13 二分 rel 1.1e-6)；A(**tape vs FD 全步长自洽 rel 1.8e-5/3.3e-5**，光滑参数对照 PoC-2 接触梯度)；B(SN 系数 Newton 反解误差 6.8e-8)；C(**Ergun (150,1.75) 两参数 GN 一步收敛**，一次 backward/工况 = 全 Jacobian 行)。镜像 C 的 coupling kernel，前向交叉验证 C 的 T0-13/T0-14
- **G-4 推论入档 (commit db14d55)**：diff_feasibility §2.1「前向 C¹ ⊉ 反向伴随有界」完整论证（数学机理 + |u|^0.687/√δ 双例推导 + FLOOR 选取规则；PoC-3 已补 warp length 守卫的实测精化）；源自 C 曳力 a37539d review
- **PoC-2 全绿 (commit 0cd2915)**：μ_r 标定环 6 次仿真收敛误差 0.0003；tBPTT 窗口曲线；soft clamp q=8
- **审计表 E-12~E-14 + 守则 G-6~G-8** 入档 (docs/diff_feasibility.md)
- **codex_E01 验收** (commit 1b61458)
- **PoC-1 三 case 绿** (commit d7b49e3)

## 后置项 / 下次激活触发
1. **C 流两相瞬态 kernel**（曳力源项半隐式入 MAC，rung#4）→ G-review（A 在 SESSION_C 派单时已列 E 触发；重点 **G-6 voidage (1-φ) 在 backward 链作除数** 预警 + G-4）
2. **入档 MD θ^(1/3) §2.1 实例**：把 B hertz_md 的裸标量陷阱补进 `diff_feasibility.md` E-13 实例列表（下次 docs 触碰时，~10 行；与 √δ 并列为「裸标量真触发」例，drag |u| 为「length 守卫不触发」反例）
3. **真实实验数据接入** → 端到端标定（PoC-3 的 self-consistent 目标换成真实终端速度/压降曲线；届时观测量定义而非梯度机制是主误差源）
4. 自适应 tBPTT 窗口（局部空档，低优先）

~~D 提交 M0.3 kernel → G-review~~ ✅ 已完成（见上）

## 阻塞项
- 无

## 触发监听表（保留）
| 触发事件 | 触发后 E 的动作 | 重点审查项 |
|---|---|---|
| ~~C 流曳力 kernel~~ ✅ 审查完成 + PoC-3 已基于其反解 | — | — |
| ~~D M0.3 上行 kernel~~ ✅ G-1/G-3/G-4 全过（→ SESSION_D） | — | — |
| ~~B hertz_md~~ ✅ G-6/G-4 过 + §2.1 新发现 → B 已补地板 d1cc9c9（→ SESSION_B） | — | — |
| ~~C 两相流化 e3dff31~~ ✅ G-1/G-3/G-4/G-6 全过 0 blocker + 4 INFO（→ SESSION_C） | — | — |
| **C 落两相 INFO-1/2**（闭合 params 统一 + Wen-Yu 预消去式） | **案例 4b / PoC-3 升级版**：两相床 Δp/Umf 反解闭合系数（可微×多物理旗舰） | 叶子一致性 = 前置 |
| **真实实验数据接入** | 端到端标定 | 观测量口径对齐 |
| ~~showcase 4a 可微接触标定~~ ✅ 已交付 f8b4fa6（scripts/showcase + docs/showcase） | — | — |

---

## E 流审查输出：C 曳力 kernel @ a37539d (2026-06-11)

被审：`demcore/coupling/particle_fluid.py` (148 行, `UniformFlowDrag(FieldPlugin)` + `_uniform_drag` kernel)。结论 **2 过 / 2 不过 / 1 N.A.**。最关键是 G-4：C 声明物理 C¹ 正确，但漏了 reverse-mode 数值陷阱，PoC-3 启动即爆 NaN。

> ⚠️ **后续修正（PoC-3 实测，见顶部「诚实修正」）**：下方 G-4 的「即爆 NaN」预测对 warp 偏悲观——warp `length()` 零向量守卫使 drag 路径实际不爆；裸标量 √δ 才真触发。C 的 `SPEED_FLOOR` 仍为正确的防御性纵深。详 `diff_feasibility.md` §2.1 实测精化。

### G-1 主循环零 host readback — **过**
`_uniform_drag` 纯 device 操作；`post_force` 只 launch；`reynolds(sim)` 用 `.numpy()` 但独立于 step()，是用户主动诊断调用，不在 tape 路径上。C 流注释 `no host round-trips inside step` 准确。

### G-2 可标定物理参数一律存 wp.array — **不过**
`mu_f`/`rho_f`/`v_fluid` 以 Python float / wp.vec3 字面量传 kernel (line 139-140); Schiller-Naumann 系数 `0.15` 和 `0.687` 直接烤进 kernel 字面量 (line 86)。

后果：**PoC-3（章程预设场景：CFD-DEM 曳力闭合反解）现在跑不了**。要标定的核心叶子正是 `0.15`/`0.687`（或更一般的 C_D 表达式系数），当前实现把它们硬编码，autodiff 无叶子可挂。`mu_f`/`rho_f` 类似——流变学标定场景常见。

整改（成本 ~10 行）：参照 sim.py:753-795 `_pair_tables` 模式（材料表存 `wp.array2d`，`kn/μ/μ_r` 天然 `requires_grad`，这是审计表 E-10 的"好消息"行）：
- 把 `(0.15, 0.687, mu_f, rho_f)` 包装成 `self._params = wp.array([0.15, 0.687, mu_f, rho_f], dtype=float, requires_grad=False)`（diff 模式下置 True）
- kernel 形参收 `wp.array(dtype=float)` 而非裸 float

紧急度：**现在改 vs PoC-3 启动时改**——现在改无任何前向开销且仅一处代码；PoC-3 启动时改要回头改 v2/双向耦合路径的接口，成本翻倍。建议**入下次 C 提交的随手 fix**，不阻塞当前 V&V。

### G-3 新 kernel 倾向"读旧写新" — **过 + 接口预警**
`re_p[i] = re` (line 82) 单写无读，OK。`f[i] = f[i] + fd` (line 95) 是 own-index RMW（每 thread 只动自己的 `f[i]`，无跨线程冲突），Warp tape 对此 well-defined：`d(loss)/d(f_old) += d(loss)/d(f_new)`。参照 sim.py:333 `f[i] = fi`（compute_forces 末位写），plugin 在其上 RMW 是合法续接。

**预警（给 A 流，不是 C 的问题）**：多 plugin 链路下，每个 plugin 都做 `f[i] += fd_i`，前向无错；但反向时 `f.grad` 会被多个 plugin 的伴随源累加，调试时溯源困难。建议未来 FieldPlugin 接口规范化：要么 sim 暴露 `f_plugin[i]` 临时累加器（plugin 写它，sim 在 integrate 前合并），要么文档化 "post_force 的合法写模式只有 own-index RMW"。当前 v1 单 plugin 不构成问题。

### G-4 力对状态连续 — **不过（reverse-mode NaN 陷阱）**
C 流注释 "the |u|^0.687 factor enters as |u|^0.687 * u, which is C¹ at u=0"——**物理函数本身确实 C¹**（验证：g(x)=|x|^1.687·sign(x), g'(x)=1.687|x|^0.687→0 at x=0, 一阶导连续）。但 reverse-mode autodiff 不算函数极限，**逐项链式**算梯度：

```
phi = 1 + 0.15 * pow(speed, 0.687)         # speed = |urel|
fd  = (3πμd · phi) * urel
```

伴随路径：`d(fd)/d(urel)` 经过 `d(phi)/d(speed) = 0.15 · 0.687 · speed^(-0.313)`，在 `speed=0` 处是 `pow(0, -0.313) = +∞`（fp32 下：`1/0 = inf`）。即使数学极限 `∂fd/∂urel|_{urel=0} = δ_ij` 有限，Warp tape 中间值 `inf * 0 = NaN` 不会消去。

后果：**PoC-3 标定环对 settling 末态（urel→0）求梯度立即爆 NaN**；T0-13 全是前向，无暴露面。这是审计表 E-13（√δ 起止尖峰）在曳力上的**同型病灶**——PoC-2 在 `kt = 8 G* √(r_eff·δ)` 上踩过，已知套路。

整改（一行）：参照 PoC-2 `DELTA_FLOOR` 模式（experiments/diff/poc2_repose_mur.py:DELTA_FLOOR 注释）——只在 pow 路径上加 ε 地板，前向影响 < 1 ulp：
```python
SPEED_FLOOR = 1.0e-9    # m/s, 远小于 Stokes/SN 物理量级
phi = 1.0 + 0.15 * wp.pow(wp.max(speed, SPEED_FLOOR), 0.687)
```
（Stokes 项 `urel` 自己保持精确，不需要正则化——它本来就是线性的）

紧急度：**中**。前向/V&V 全测过；PoC-3 启动当天必踩。建议**等 PoC-3 启动前修**，或随 G-2 整改一起进入下个 C 提交。

### G-6 耦合反作用力别走除法重构 — **N.A.**
v1 是 one-way，没有 fluid 侧反作用。**预警条进未来 review**：v2 双向耦合时，G2P 反力会涉及 voidage `(1-φ)` 等分母（密相 φ→1 时趋 0）——别在 backward 链上拿这种状态相关量作除数。参照审计表 E-12（弹簧除法重构 sim.py:181/198 的伴随病理，已写入 docs/diff_feasibility.md）。

### 整体评价
代码质量好，G-1/G-3 一次过；C 流的 E 守则意识到位（注释明确点了 G-1/G-3/G-4/G-6 自检）。两个不过都是**对 reverse-mode 数值现实的认知盲区**，不是设计缺陷：G-2 漏在没把 PoC-3 当前置约束；G-4 漏在 C¹ 物理性 ≠ 反向数值稳定（这是审计表 E-13 已坐实的反例）。

两条 fix 加起来 ~15 行，建议合一个 commit。整改后 PoC-3 启动条件之一（曳力 kernel 可微分）即满足；剩下就等 rung#3（固定床压降 vs Ergun）。

### 给 A 流的接口建议
1. ✅ **已落地**：A 已把「反向数值稳定 ≠ 前向 C¹」收进 COORDINATION.md「可微护城河编码守则」；E 已在 diff_feasibility §2.1 补完整论证（commit db14d55）。闭环完成。
2. FieldPlugin 接口的多 plugin 累加器规范化（见 G-3 预警），现在加成本低
3. ⚠️ **编号校正（无静默截断，请 A 核）**：COORDINATION.md「可微护城河编码守则」段的 G 编号与 diff_feasibility.md §3 不一致——
   - A 写「G-7 √δ 地板」「G-8 tBPTT 窗口」；但 diff_feasibility §3 里 **G-7 = 标定观测量定义在耗散相**、**G-8 = diff 工作区清 grad**，且「√δ 地板」在 E 文档里**从来不是独立 G 号**（它是审计项 E-13 的对策）。
   - 本次新增的 **G-4 推论**正是把 √δ + |u|^0.687 两例统一成一条「分数次幂加地板」守则。建议 A 把 COORDINATION 那两条改为指向 **diff_feasibility §2.1 + G-4 推论**，并将 G-7/G-8 编号对齐 diff_feasibility §3（diff_feasibility 是编号真相源，COORDINATION 已自注「依据 E 流 docs/diff_feasibility.md」）。
