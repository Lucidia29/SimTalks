# simtalks — Platform State (2026-06-14)

> 内部战略快照（planning discussion 用，非 Feng-facing）。Frame: **agent-native multi-physics CAE framework，particles 只是 peer 之一**。诚实分级，无 inflation。引用以 `file:line` / `provenance #NN` / test 为准。

---

## 1. 一句话定位

simtalks 是一个 **agent-native 多物理 CAE 框架**：DEM / CFD / FEM / MBD / thermal 五域，其中 4 个为各自独立的求解器（own `__init__` + `step(dt)`，互不 import DEM core `sim.py`），由一个耦合层做跨域力交换，并暴露一个**域无关的可微逆问题面**（4 family）给 agent。  
**关键诚实切分**：`particles = one domain among peers` 在 **求解器层** 与 **逆问题层** 已为真；在 **编排/Scene 入口层** 仍是 **DEM-centric**（`schema.py` 顶层 `Scene` 只有 `particles`，`run_scene → DemSim`）。Moats 真实且 code-backed，但目前活在「域专属 solver+adjoint 竖井 + 耦合层 + 逆问题 dispatcher」里，**尚未**在统一的域无关 orchestrator 之下。

---

## 2. 物理域盘点表

| 域 | 求解器 | 独立性（own step / 不 import sim.py） | 成熟度 / V&V | peer-ready? |
|---|---|---|---|---|
| **DEM 接触核** | `DemSim` (`sim.py:1146,1787`) | N/A（**是平台主求解器**，被其他域挂载） | **Production**。3 法向-切向模型 LINEAR/HERTZ/HERTZ_MD (`sim.py:613-623`)；prov #2/#3/#29；Kharaz oblique RMS 0.017 (`test_t0_4_md.py`) | 参考域本身。残留：hertz_md 在 2-4° 入射 +0.08 e_t 高估（lumped single-θ，已 documented） |
| **DEM 扩展**（bonds/BPM, EPSD, clumps, liquid bridge, PSD） | DEM 内部物理（**非独立域**） | DEM-internal | **Production**。prov #4/#13/#15/#16/#19/#30；`test_bonds*`/`test_clumps*`/`test_liquid_bridge*`/`test_psd*`/`test_energy_audit`（8 解析锚点） | 不是 peer 域——是 DEM 物理 enrichment |
| **CFD 两相 3D** `TwoPhaseFluid3D` | `fluid/two_phase.py:460,575` | **YES**（只 import `PoissonGMGVar3D`，无 sim.py） | **Strong V&V**。Anderson-Jackson Model A；prov #31；T0-15 quasi-1D <1e-10、压力 <2%、Umf vs bisection <2%（`test_fluid_twophase_bed.py`） | **求解器层 YES，无 Scene 入口**。最强非 DEM 域 |
| **CFD Poisson GMG** `PoissonGMGVar3D/2D` | `fluid/poisson_gmg.py` | 子求解器（CFD 基础设施） | **Strong V&V / moat exemplar**。prov #25；MMS 2nd-order（ratio 4.00）、h-independent 9-11 V-cycle、19:1 变系数仍 h-indep、**GPU bitwise determinism**（`test_fluid_poisson*`, `test_fluid_gpu_determinism`） | 基础设施，非独立域。确定性 + MMS 严格性是 moat 范例 |
| **CFD 单相 MAC cavity** `MACSolver2D/3D` | `fluid/mac2d.py:162`, `mac3d.py:259` | **YES**（只 import poisson） | **Mature classic**。prov #26；2D vs Ghia Re=100 <1.2%U、3D z-invariant <1e-9（`test_fluid_cavity*`） | **peer solver 但 standalone-only**（无耦合消费方；生产 CFD-DEM 走 two_phase） |
| **FEM 显式动力学** `FemSolid` | `solid/fem_explicit.py:296,464`（header「不依赖 DemSim」） | **YES** | **Early but clean**。Tet4 线弹性 + lumped mass + central-diff；prov #33-36；F0 patch test fp64~1e-15、wave-speed 2.07%、energy drift <1e-3（`test_fem_explicit.py`）；merged main 06-13 (36ddcd5) | **求解器层 YES，无 Scene 入口**。最新域；v1 限制：linear-elastic / Tet4 / explicit-only |
| **MBD 多体** `MbdSystem` | `mbd/system.py:52,290`（header 禁 import sim.py） | **YES** | **Solid 运动学 V&V**。maximal coord + Lagrange + Baumgarte + Schur；prov #20-23；8 系统测试（解析锚点：AGM 椭圆周期、crank-slider、double-pendulum RK4） | **peer solver，实践中 DEM-coupled**（case3）。无 Scene 入口；可微仅 v0 sign 级 |
| **Thermal 接触传导** `ThermalField` | `fields_thermal.py:137`（`FieldPlugin`，`step()` 体内全程 `self.sim`） | **NO**（DEM-hook：每粒子 T DOF，无独立 field 离散） | **Validated solver**。prov #24；`test_t0_thermal.py`（8 测试） | **NOT a peer**（DEM-bound）。要成 peer 须有独立于粒子的 field 离散 |

**诚实 peer-readiness 排序**：CFD ≈ FEM > MBD（peer solver，DEM-coupled 用）>> Thermal（仅 DEM hook）。

---

## 3. 可微标定覆盖矩阵（MCP 4 family）

一个 family-agnostic 的 `CalibrationSpec`，由 3 个 MCP 工具消费（`get_calibration_schema` / `compute_gradient` / `run_calibration`，`mcp_server.py:150-190`），按 family 经 `compute_jacobian` (`calibration.py:583-606`) 分派到 4 个不同 adjoint backend。**全部是精确 adjoint，梯度路径无 finite-difference**。这是 multi-physics frame 最强的 code 证据，但**验证强度不均，勿把「4 family wired」读成「4 family 同等可信」**。

| # | family / 域 | observable | adjoint 机制 | 验证强度（诚实分级） | defer |
|---|---|---|---|---|---|
| ① | **fluidbed_excess_dp** — 两相 CFD-DEM (case4b) | steady inlet excess Δp [Pa] | steady fixed-point，BiCGStab 解 `(I-Jᵀ)λ=-dL/dx`（`loop/work/adjoint_steady.py`） | **GRADE ① 最强**。双盲 vs Codex FD：dL/dp0 rel 2.36e-7、dp1 rel 4.48e-6（`loop/LEDGER.md:42`）；G1/G2 GN 一步反演 (120,2.2)→(150,1.75) abs_err ~1e-6；L2c GPU/CPU n=4 bitwise | **几何 LOCKED**。`_require_validated_geometry` (`calibration.py:316-331`) 越界 raise NotImplementedError；只参数/工况/target 可变 |
| ② | **fem_deflection** — 准静态 Tet4 弹性 (D1) | probe-node 挠度 [m] | **对称-K IFT**（非 leapfrog-J）：解 `K·λ=dL/du` by CG，只 tape assembly（`loop_dfem/work/adjoint_fem.py`） | **GRADE ② 次强，几何 GENERAL**。双盲 FD rel<1e-3 + 两个自检：算子对称性 `<Kv,w>=<v,Kw>` + 闭式恒等 `dL/dE=-L/E`（`adjoint_fem.py:183`）。caveat: fp32 下 FD 失效，1e-3 是 FD/relaxation floor 非 fp 极限 | — |
| ③ | **dem_repose** — 颗粒静堆休止角 | ensemble-mean 休止角 [rad] | **windowed pathwise** 反向 tape（仅尾部 60%，`adjoint_dem.py:53`），非 fixed-point；4 seed ensemble-mean（混沌在均值中抵消） | **GRADE ③ 较弱**。PRIMARY = sign 与 Codex ensemble-FD 一致 (+,+,-)；magnitude 仅 LOOSE（落在 golden 自身 spread 内）。**无 tight rel**（混沌可观测无 fp64-rest floor）；magnitude 衰减 ~0.2-0.9x FD；需 16 seed 稳 sign（`check_G_dem.py:43-44`） | 这是 sign-anchored 可微，**非 metrology-grade** |
| ④ | **mbd_sinkage** — 轮-颗粒静沉陷 (v0) | static wheel sinkage [m] | given-contact-set 静态 IFT；PRIMARY 是 reduced-1-DOF（grains frozen）`d(sinkage)/dθ`，full (3n+1) 颗粒 adjoint 因 rattler/floppy mode ill-cond 仅作诊断（`adjoint_mbd.py:114-157`） | **GRADE ④ 最弱，sign-only v0**。**非 FD 双盲**：d(sinkage)/d(kn)<0 四向确认（reduced IFT / full sign / Bekker / 生产 golden）但 D 的 forward 平衡 marginal（f_wheel 漂移），common-mode FD 被污染（`adjoint_mbd.py:184-189`） | 只 **kn 轴** wired；magnitude + μ/μ_r cone 轴 deferred（`calibration.py:43-47`）。**勿引为定量验证梯度** |

诚实总评：①② tight 双盲（rel 1e-6~1e-8）；③ sign 双盲 + 闭环（混沌，magnitude 衰减）；④ sign-only，靠物理 + 生产 golden sign。

---

## 4. 三护城河现状

### Moat 1 — 可微性（最深、最诚实-mapped）
- **STRONG 区**：steady 多参数标定 + 自由 sensitivity 谱。4 family 各有 fixed-point/IFT adjoint，`calibration.py:35-58` 注册、`:581-606` 域无关分派。case4b GN 一步反演（`loop/LEDGER` L2b）。这是真正的全球稀有点：**determinism + differentiability + agent-native 三合一**，商用 CAE（Fluent/SU2 adjoint 仅 CFD、手推）不提供。
- **WEAK/BROKEN 边界（这张诚实地图本身就是 IP，且 fail-loud）**：P=1 无优势、长混沌 transient E-14、非光滑接触需 window+clamp、fp32（`VISION_agent_native_multiphysics.md:44`）。code-enforced：几何越界 raise（`calibration.py:316-331`）；fp32 ceiling（`loop_dfem/LEDGER.md` D0.5）。**steady adjoint 故意绕开两个 killer**：不展开轨迹（内存 O(one step)，避 42GB checkpoint）、平衡态无混沌。
- **最弱环 = mbd_sinkage**（见 §3 ④）。**勿当 equal-tier**。

### Moat 2 — 多物理耦合（6 个一等公民算子，深度不均）
- `coupling/` 专属 package + 自有 ABC（`coupling/__init__.py:1-32`）。6 模块覆盖 3 对 peer 域：fluid↔particle、particle↔FEM(可变形)、particle↔MBD(刚体)。

| 算子 | 方向 / 成熟度 | prov | V&V |
|---|---|---|---|
| `fluid_dem` (FluidDEMCoupling) | **唯一成熟双向**（atomic-free CIC P2G/G2P，subcycled，bit-reproducible，closure 守恒） | #32 | T0-17 P2G lattice-exact + bitwise twin；case2 2048-sphere Dp-u_s 复现 Ergun/Umf/plateau 0.1% closure |
| `particle_fem` (FemCoupler F1/F2) | 双向（owned-mesh writeback） | #37/#38 | 力守恒 exact、barycentric vs numpy 3.6e-8、git diff sim.py 零。**v1 限**：per-vertex 面速度反馈 ~0（backlog） |
| `particle_mbd` (ParticleMbdCoupling) | 双向（pose→mesh skin / wrench→f_ext，atomic-free，bitwise） | #20-23 | case3 wheel：traction-slip、z∝W^0.62（Bekker band）、bitwise twin |
| `porous_drag` (PorousDrag1D) | quasi-1D 双向（首条完整双向数据通路） | #28 | T0-14 Ergun/Wen-Yu 压降 <0.5% |
| `particle_fluid` (UniformFlowDrag) | **v1 一向**（prescribed flow→粒子，流体不响应） | #27 | T0-13 Stokes <0.5%、SN <1% |

- **Thermal = peer 域但耦合孤岛**：仅 particle-particle 传导（`fields_thermal.py:46-50`），不耦合 fluid（无共轭传热）/FEM（无热-力）。VISION §5「thermal inventory」open。
- 诚实：「first-class cross-domain channel」架构上准确；「mature bidirectional multiphysics」**仅对 CFD-DEM 成立**。

### Moat 3 — same-source + bitwise determinism
- **REAL + TESTED，最强在 fluid 路径**。`test_fluid_gpu_determinism.py` 4 gate（GPU-GPU bit-identical + 同 cycle count、CPU-GPU rel<1e-12、two-phase 端到端 bitwise + parity）。**本 host 实测 2 passed / 2 skipped**（2 skip = CUDA-parity，真 RTX 4090 报 4/4，`VISION §0` / `loop/LEDGER` L2c）。
- 机制 = prov #25 atomic-free 定序树形归约（redk→redj→redi 替 `wp.atomic_add`，消 fp64 last-bit 漂移导致的 n=16 迭代数变化）。**该 pattern 是 platform-wide 设计**（`fluid_dem.py` P2G、`particle_fem.py` node reduce、thermal 每粒子）。
- 诚实：「same-source determinism 是设计内不变量，在 fluid 路径已证 bitwise；**全域 GPU-parity 测试矩阵尚未完成**」。perf caveat：n=16 GPU 13.4s > CPU 10.9s（undersaturated + per-matvec D2H）；**determinism ≠ speed**。

---

## 5. Showcase / V&V / 测试状态

- **总套件**：`pytest --collect-only -q` → **406 tests collected**（clean，无 collection error；本次实测确认）。2 runtime-skip = `test_fluid_gpu_determinism.py:64,100 @skipif(not _CUDA)`。代表性 19-test 切片（calibration+t0+fem_diff+dem_diff+mbd_diff）全绿。上次基线 399 passed → 已涨到 406 collected。全套单跑 ~17min，未阻塞。

| Showcase | 状态 | 锚点 / test |
|---|---|---|
| **case1** settle/repose | **仅 V&V 脚本，非打包 showcase** | `scripts/t1_repose.py`（15-35° band，Zhou 2002，定量相关性 deferred）、`t1_collapse`、`t1_beverloo`；`test_t1_packing.py`（RCP 0.62-0.66） |
| **case2** fluidbed (CFD-DEM 双向) | **Validated + gated** | `docs/showcase/case2_fluidbed.md`；`test_showcase_case2.py`（7 测试：Ergun/Umf、no-leak、bitwise）。caveat：varcoeff GMG GPU 端到端 bit-determinism 是 follow-up |
| **case3** grouser-wheel (MBD-DEM) | **Validated — 最强耦合 demo** | `docs/showcase_case3_wheel.md`；`test_showcase_wheel.py`（3 测试）。DP/W −0.071→+0.206 单调、z∝W^0.62、load closure 99.1-100.2%、**零 sim.py 改动** |
| **case4a** 接触标定 (autodiff) | **DEMO — 诚实标注无单参数 win** | autodiff 5 步 vs bisection 5（持平）。真 moat = 自由 sensitivity 谱 ∂α/∂μ_r≈4×∂α/∂μ_s + O(K) 多参数缩放 |
| **case4b** CFD-DEM drag 反演 | **Validated — 最强可微 claim，双盲** | `loop/LEDGER.md` L2a/b/c；steady fixed-point adjoint 穿迭代 GMG；ρ(J)=0.984<1。双盲抓到 2 个真 bug（phi overwrite、drag in-place） |

- **Gate 阶梯（governance，方法论本身是资产）**：`loop/LEDGER.md`(L0-L2c)、`loop_agent/STATE.md`(G0-G3 全绿)、`loop_dfem/LEDGER.md`(D0-D3)、`loop_fem/LEDGER.md`(F0-F3 Rui-accepted)。方法 = A(Opus 4.8) vs Codex(gpt-5.5) 两模型两方法双盲，gate 自动 reconcile。

---

## 6. 遗留债 Backlog（出处 + 严重度）

| 严重度 | 债 | 出处 |
|---|---|---|
| **High（战略）** | **(d) MultiPhysicsEngine 重定位未起**：顶层编排 + Scene/MCP 入口仍 DEM-centric（`run_scene→build→DemSim`，`mcp_server.py:59-77`；`runner.py:204` 总 instantiate DemSim；FieldPlugin/Coupler 全挂 DEM step）。求解器已独立，**只欠编排层**。VISION §3 估 ~1.5-2 天，计划 wrap DemSim 为域、不拆。风险：回归 393→399→406 绿 | `VISION:30,33-37`；`schema.py:420-433`（Scene 仅 DEM 字段）|
| **High（productionization）** | **(g) adjoint backend 在 scratch `loop*/work/`，运行时 sys.path 注入进 shipped simtalks**：4 family 梯度后端均不在包内（`calibration.py:334-342,394-400,463-466,531-534`）。安装/迁移即断。已认列为 cleanup（`loop_agent/STATE.md:38`） | `calibration.py` 上述行 |
| **Med** | **(a) mbd_sinkage magnitude + μ/μ_r cone 轴 deferred**：已知 blocker（granular-J ill-cond + D 平衡 marginal：f_wheel 0.35N@6000→2.99N@8000，即 0.05W→0.42W，common-mode FD 给 spurious sign）。v0 kn sign 四向锚定**不是错**，但要么加 wheel-mode damping 到真 rest，要么记为 window-equilibrium 留 magnitude 到 S2 | `tasks/D_review_marginal_equilibrium.md`；`adjoint_mbd.py:188-189,224-225` |
| **Med** | **(b) pure-GPU case4b adjoint 仅部分解锁**：确定性树形归约 GMG residual **已落地**（`poisson_gmg.py`，8b3d204，n=4 GPU==CPU bitwise）；剩 BiCGStab 仍混合 CPU/GPU、per-matvec D2H，**无纯 GPU 路径、n=16 无加速** | `loop/LEDGER.md:50` |
| **Med** | **(f) 几何受限 adjoint**：fluidbed adjoint hard-gate 到一个验证床（`calibration.py:310-331`），越界 **fail-loud** raise。forward 可观测是几何泛化的，**adjoint 不是**。对比 fem_deflection 几何泛化（`calibration.py:137`） | `calibration.py:310-331` |
| **Med** | **(h) core sim.py diff-mode 前向改写未做**：DemSim 本身非 diff-safe（E-12：`−ft/kt` 除法在分离接触瞬间 adjoint 爆炸，实测梯度 −80 vs 真值 +0.96，须改乘法；E-1/2 in-place RMW→double-buffer；E-4 grid/BVH per-step rebuild→diff window 冻结）。dem_repose 走 scratch pathwise 正因此 | `BACKLOG.md:88-94` |
| **Low** | **(e) FEM 薄（deliberate，gated on customer）**：仅 Tet4 线弹性显式。塑性/大变形/corotational/shells/Tet10/rigid-floor 接触全 backlog。fem_deflection family 相应限 (E,ν) | `loop_fem/STATE.md:120`、`spec/F3.md:28` |
| **Low** | **(i) 前向 v1 物理模型限制**：PBC v1 不触发跨周期面接触（需 ghost）；capillary v1 无成桥/破桥滞后；slot-overflow 单边降级（已计数+warn，对称降级 TODO）。均 **loud-fail/telemetry** 而非静默 | `provenance_register.md:57-58,43`；`BACKLOG.md:36-45` |
| **RESOLVED** | **(c) provenance #31/#32 reservation + main#30 vs feat/fields#30 撞号**：feat/fields 与 feat/solid 06-13 merge main 后**已解决**（`provenance_register.md:82-85`）。残留：provenance 仍是手工 merge-gate 审计表，无自动检查 `# provenance #NN` 注释是否仍 resolve | `provenance_register.md:82-85` |

---

## 7. 与 VISION（重定位）的接口：当前态如何支撑 MultiPhysicsEngine 重构

**核心判断**：moats 域无关，**暴露它们为 peer 的 plumbing 半成品——逆问题侧已成，前向编排侧待建**。

**已落地的域无关地基（重构可直接复用）**
1. **求解器独立**：`two_phase` / `FemSolid` / `MbdSystem` 各有自己的 `step()` / `run_to_steady` / `run_to_rest`，互不 import sim.py（file header + Grep 已验）。**这正是 4 个 adjoint backend 能 standalone 驱动它们的原因**——证明各域可被「域无关 engine」独立 step。
2. **逆问题面已域无关**：`calibration.py` 是 4-family registry（`PARAM_REGISTRY` / `OBSERVABLE_TYPES` / `FAMILY_SCENE`，`:35-62`）+ `FAMILY_SCENE` dispatch，已是「particles 为 peer 之一」的活样板（DEM 是 4 域之一，非中心）。
3. **耦合层已是独立 package + ABC**（`coupling/__init__.py`），跨域力通道是一等公民。

**欠的编排层（重构主体工作）**
1. **顶层 Scene schema DEM-only**：`schema.py:420-433` 的 `Scene` 字段全是 DEM（materials/domain/mesh_boundaries/clump_templates/particles/bonds/liquid_bridge/solver/output），**无 FEM/CFD/MBD/thermal 的 Scene 级入口**——这些只能经 Python API 或 calibration backend 触达。
2. **MCP/runner 入口 DEM-rooted**：`run_scene→runner.build()→DemSim`（`mcp_server.py:58`、`runner.py:204`）；FieldPlugin/Coupler 全挂 DEM step（`sim.py:1309/1336`、各 coupling 模块 subclass）。
3. **未建**：`PhysicsDomain` interface + `MultiPhysicsEngine`（VISION §3，~1.5-2 天）。计划 **DemSim 从「平台入口」降级为「粒子域求解器」、wrap 而非拆**，把 FieldPlugin/Coupler 从「挂 DEM step」改为「engine 调度的域间算子」。

**重构 readiness 一句话**：solver 层 + inverse 层是 done 的「域无关下半身」；只需补一个 **域无关 Scene schema + 一个调度各域 `step` 并在域间跑耦合算子的 engine**，把现已独立的求解器从「DEM 的插件」提为「engine 的 peer 域」。主风险是回归 406 绿——故 wrap-not-refactor。

**两条结构诚实 caveat**（影响「moat 多 productized」判断）：(1) 4 个 adjoint backend 在 scratch `loop*/work/` 经 sys.path 注入（见 §6(g)）；(2) `loop_dfem/STATE.md` stale（说 D1 未起）而 LEDGER/VISION 确认 D3 双域已落地（3a07592 / mbd_sinkage 4a29775）——文档与代码会 drift。
