# Loop LEDGER — 里程碑 / 验收 / 升级记录

## L0 — adjoint-at-convergence 原理验证　🟢 gate 绿，待 Rui 验收
- **日期**：2026-06-13
- **结论**：在 1D 变系数 Poisson 上，收敛点伴随（不展开迭代）与双盲 FD 金标准一致。
- **双盲对账**（θ=[1.0,0.5]）：
  - dL/dθ0：A(adjoint)=−3.7496724e-4　vs　Codex(FD)=−3.7497012e-4　rel=7.66e-6
  - dL/dθ1：A(adjoint)=−1.2912392e-4　vs　Codex(FD)=−1.2912401e-4　rel=6.84e-7
  - 判据 rel<1e-4 且 FD consistent=True → **两分量 PASS**
- **协作实证**：A(Opus 4.8) 写迭代 CG+收敛点伴随；Codex(gpt-5.5 xhigh) 双盲独立写直接法+多步长 FD 金标准；gate 自动对账。两个模型、两种方法殊途同归到 ~1e-5。
- **产出**：work/adjoint_poisson1d.py · work/fd_reference_poisson1d.py · gate/check_L0.py（可重复，`python loop/gate/check_L0.py` exit 0）
- **物理 sanity**：dL/dθ 两分量均为负——增大扩散系数 c 把源摊得更平、‖p‖ 减小、L=Σp² 减小，符号正确。
- **Rui 验收**：✅ 2026-06-13 通过

## L1 — 收敛点伴随穿过真实 simtalks 变系数 GMG　🟢 gate 绿，待 Rui 验收
- **日期**：2026-06-13
- **结论**：收敛点伴随穿过**真实** PoissonGMGVar3D（Case 4b/L2 同款生产算子，top_open），与双盲 FD 金标准一致。从"原理"（L0）走到"生产算子"（L1）。
- **蓝图**：Ultracode Workflow（wf wero8geg5，9 agents）含 live spike 验证：A=Aᵀ rel 6.6e-16、adjoint vs FD rel 8.5e-8。定下手动伴随 + 隔离单 solve（n=16, c=1+θcos(πx), θ0=0.3）。
- **双盲对账**（θ=0.3）：
  - A(adjoint, 收敛点伴随复用同一 GMG)=7.9661646e-4
  - Codex(FD, 黑盒驱动同一 GMG + 多步长有限差分)=7.9661680e-4
  - **rel=4.23e-7**，判据 rel<1e-3 且 FD consistent 且 adjoint converged → **PASS**
- **双盲接缝**：Codex 侧禁用 token（adjoint/lambda/dA）检查无命中，方法双盲守住。
- **产出**：work/adjoint_gmg.py（A）· work/fd_reference_gmg.py（Codex）· gate/check_L1.py（`python loop/gate/check_L1.py` exit 0）· spec/L1.md
- **机制要点**：前向 A(θ)p=b 与伴随 Aλ=2h³p 复用同一 solve（A 对称，spike 验 6.6e-16）；dL/dθ=−λᵀ(dA/dθ)p，(dA/dθ)p 镜像 _residual_var3d 的 stencil、面系数换成 harmonic 对 θ 的导数。
- **物理 sanity**：dL/dθ=+7.97e-4，符号由双盲 FD 独立确认（非单侧自证）。
- **Rui 验收**：✅ 2026-06-13 通过

## L2 — 完整 Case 4b（流化床 Δp 反解 Gidaspow）　🔵 蓝图完成，拆 4 子阶梯
- **蓝图**：Ultracode Workflow（wf wuehrmm2o，9 agents，含 live 读码 + spike 量级估算）。
- **核心架构决定**：**稳态不动点伴随**——standalone 冻结床到不动点，只对收敛态解一个伴随线性系统，绕开穿 N 步多步存储（朴素全 checkpoint：big n=16 @120k 步≈42GB 不可行）。把 L1 的收敛点伴随推广为不动点伴随。
- **基线**：必须用 **flow 分支** two_phase.py（params 块 :540 可标定，E-INFO-1/2）；main 版硬编码常数、θ 进不了算子支链，不可用。
- **双支链**：θ→`_beta_gidaspow`→β→{drag(:612)、算子系数 c_proj(:627)}；Warp 自动 atomic-add 汇入同一 beta.grad（比 L1 手写单支更稳）。
- **子阶梯**（每个独立可验收里程碑）：
  - **L2a 🟢 gate PASS（2026-06-13）**：单步真实 TwoPhaseFluid3D.step() 混合伴随 vs Codex 双盲 FD，**dL/dp0 rel 4.09e-6**、dp1 两侧≈0。
    - 机制：wp.Tape 自动微分 step kernel 链（θ→_beta_gidaspow→β→{drag、c_proj 双支}）+ record_func 收敛点 GMG 桥（`runtime.tape=None` 暂停录制、复用同一 solve 解 Aμ=∂L/∂phi、field VJP 给 dL/dc_proj+dL/drhs）+ 跳过 off-path correct/accumulate。
    - record_func smoke test 先行（`work/smoke_record_func.py`，rel 4.7e-12 vs L1）清除头号风险。
    - **双盲抓出并修两个真 bug**：①phi 覆盖（adjoint solve 复用 poisson 内部 buffer L0['p'] 覆盖 forward phi → 符号错；修=解 mu 前 phi.copy()）；②drag in-place（us=us·inv_den，warp 丢 us_old → rhs 支 beta_x 梯度错 31%；修=非 in-place k_drag 读 us_in 写 fresh us_out）。**分支隔离 forward FD** 定位（c_proj 支精确对、rhs 支错）。
    - 产出：`work/adjoint_step.py` + `work/fd_reference_step.py`（Codex）+ `gate/check_L2a.py`（`python loop/gate/check_L2a.py` exit 0）。
    - **Rui 验收：✅ 2026-06-13（Rui "继续下一步"隐含通过）**
  - **L2b-spike 🟢 2026-06-13（门槛决策已定）**：power iteration（forward-FD JVP，velocity 子系统）测稳态映射谱半径 **ρ(J)=0.9897 < 1**（run_to_steady 200 步、res 2.85e-11）→ step 收缩、(I−Jᵀ) 良态 → **锁定不动点伴随路线，不退 checkpoint**（L2 最大开放架构风险解除）。注：ρ≈0.99 接近 1，(I−J) 条件数 ~100，CG 可解但非强收缩；不同 u_s（更近 Umf）ρ 可能更接近 1，L2b 留意 CG 迭代数/预条件。产出 `work/spike_fixedpoint.py`。
  - **L2b 🟢 gate PASS（2026-06-13，核心交付——端到端可微两相 CFD-DEM 反解）**：稳态不动点伴随 vs Codex 完整 run_to_steady FD 双盲一致：**dL/dp0 rel 2.36e-7、dp1 rel 4.48e-6**（dp0=0.0660, dp1=1.830）。
    - 机制：run_to_steady→x*（200步 res 2.85e-11）→ BiCGStab 解 (I−Jᵀ)λ=−∂L/∂x（**3 iter 收敛**，谱聚类极好）→ dL/dθ=−λᵀ∂step/∂θ。J 非对称→BiCGStab（非 CG）。step_vjp=完整 step（L2a body + correct/accumulate tail，全 fresh buffer）的 state-VJP，seed 在 output state 同时给 Jᵀv 和 θ-grad。
    - 前置：ρ(J_full)=0.984<1（完整 304 维含 p，spike 扩展确认非奇异）；点积自检 ⟨Jᵀv,w⟩=⟨v,Jw⟩ rel 1.07e-6。
    - 调试修关键 bug：**step_vjp 非确定性**（backward += 累加，仅 zero 部分数组不够，所有持久中间数组 grad 在 matvec 间漂移污染 → BiCGStab 发散）；修=每 matvec zero 全部 _ARRAYS+params+levels[0]['p'] grad。L2a 教训（phi 覆盖/drag in-place/fresh buffer）经蓝图预判一次写对。
    - 产出：`work/adjoint_steady.py` · `work/fd_reference_steady.py`（Codex）· `gate/check_L2b.py`（exit 0）· `work/spike_fixedpoint.py`（扩含 p）· `work/case4b_invert.py`（GN 反解 demo）。
    - **验收 (2) GN 反解 🟢 PASS**：从错初值 (120,2.2)，列缩放纯 Gauss-Newton **一步**收敛到 (150,1.75)，abs_err (-6.8e-6, 1.0e-8)。3 工况 u_s∈{0.015,0.025,0.035} 凑满秩；列缩放（θ/ref）解 θ0~150 vs θ1~1.75 两量级悬殊致的 JᵀJ 病态（原 LM 阻尼在小梯度 θ0 方向占比过大、收敛慢）。**Case 4b 完整闭环：流化床稳态 Δp 观测 → 不动点伴随梯度 → GN 反解 Gidaspow 系数。**
    - **Rui 验收：⬜ 待签**（gate (1) + GN (2) 均绿）
  - **L2c 🟢 GPU parity PASS（2026-06-13，nmb1 RTX 4090）**：同一不动点伴随 L2_DEVICE=cuda 跑，**GPU dL/dθ 与 CPU 逐位一致**——dL/dp0=6.5973676741e-02、dp1=1.8303947449e+00（GPU==CPU 全位，steady res 2.85e-11、BiCGStab 3 iters 也逐位同）。n=4 超预期：蓝图预判 GPU float-atomic 漂移 rel 1e-6~1e-4，实测 fp64+n=4 归约顺序稳定→零漂移。一次验证：完整可微链（不动点伴随+record_func 桥+BiCGStab）**首次在 GPU 跑通**、warp cuda tape+record_func 机制 GPU 工作、GPU/CPU 位级 parity。前置：main 自包含化（合 flow params two_phase，commit ee50ffd）。
    - **n=16 大规模 scaling 已实测（2026-06-13，nmb1 RTX 4090 + 本地 CPU）**：能力 scale state_dim 304→**17152 维**（12 层床）。CPU：dL/dp0=0.21673106、dp1=6.43588257（BiCGStab 7 iter、wall 10.9s）；GPU(cuda)：dp0=0.21673115、dp1=6.43587351（16 iter、wall 13.4s）→ **GPU/CPU parity rel dp0 4.1e-7、dp1 1.4e-6**（n=16 变系数 GMG 残差 float-atomic 致末位漂移 + BiCGStab 迭代数增；n=4 则 GPU=CPU 逐位 rel 0）。**性能诚实：n=16 GPU 无速度优势（13.4s > 10.9s，n=16 对 4090 欠饱和 + 混合架构 GPU step/CPU BiCGStab 每 matvec D2H），纯 GPU BiCGStab + 树形归约消 atomic 漂移是 follow-up。** 产出 work/{adjoint_step,adjoint_steady}.py 的 L2_SCALE=big 路径。
- **观测量**：excess Δp = p_face − ρf·g·L（case2:142-148），已实测单调于 u_s。
- **Rui 验收**：⬜（按子阶梯逐个验收）

## L2 — 完整 Case 4b（流化床 Δp 反解 Gidaspow）　⬜ 未启动
