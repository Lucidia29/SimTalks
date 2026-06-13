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

## L1 — 收敛点伴随穿过真实 demcore 变系数 GMG　🟢 gate 绿，待 Rui 验收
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
    - **Rui 验收：⬜ 待签**
  - **L2b-spike**（门槛决策，几小时）：step-Jacobian 的 matrix-free VJP 可得性 + (I−∂step/∂x)ᵀ 的 CG 是否收敛 → 锁定"不动点伴随"还是"checkpoint fallback"。**L2 最大开放架构风险**。
  - **L2b**（真 Case 4b）：稳态不动点伴随反解 Ergun 双参 (150,1.75)，Gauss-Newton，冻结床 n=4，观测=入口面 excess Δp。FD 预算：CPU 20 evals ~2-3min（可承受，不需 GPU）。
  - **L2c**（扩展）：GPU 规模化（nmb1）+ 可选耦合动 eps。
- **观测量**：excess Δp = p_face − ρf·g·L（case2:142-148），已实测单调于 u_s。
- **Rui 验收**：⬜（按子阶梯逐个验收）

## L2 — 完整 Case 4b（流化床 Δp 反解 Gidaspow）　⬜ 未启动
