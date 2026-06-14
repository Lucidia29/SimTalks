# Loop STATE（A 维护，机器+人可读）

updated: 2026-06-13 (L2b 完成 — adjoint 主线核心终点)

## 当前阶段
**L0–L2c 全绿 — adjoint 主线完成（CPU 核心 + GPU parity 逐位一致）**

从流化床稳态压降观测 → 不动点伴随梯度（穿过迭代 GMG 求解器）→ GN 反解 Gidaspow 闭合系数；GPU(RTX 4090) dL/dθ 与 CPU 逐位一致。"可微 × 多物理"护城河完整闭环 + GPU 验证。

## 进度总览
| 级 | 内容 | 状态 | 双盲对账 |
|---|---|---|---|
| L0 | 收敛点伴随原理（1D Poisson） | ✅ Rui 验收 | rel 7.7e-6 |
| L1 | 接真实 simtalks 变系数 GMG | ✅ Rui 验收 | rel 4.23e-7 |
| L2 蓝图 | run_to_steady/β链/record_func/FD预算 | ✅ | — |
| L2a | 单步真实 step() 混合伴随（双支+record_func） | ✅ Rui 验收 | dp0 rel 4.09e-6 |
| L2b-spike | 稳态映射 ρ(J_full)=0.984<1（含 p） | ✅ 路线锁定 | 不动点伴随良态 |
| **L2b** | **稳态不动点伴随反解 Gidaspow + GN 反解** | **✅ gate PASS** | **dp0 2.4e-7 / dp1 4.5e-6 · GN abs_err 1e-6** |
| L2c | GPU parity（nmb1 RTX 4090） | ✅ GPU=CPU 逐位 | rel 0（位级一致）|

## L2b 摘要（gate + GN 双绿）
- 不动点伴随：run_to_steady→x*→BiCGStab (I−Jᵀ)λ=−∂L/∂x（**3 iter**）→ dL/dθ=−λᵀ∂step/∂θ。step_vjp=完整 step（含 correct/accumulate fresh buffer）的 state-VJP，seed output state 同给 Jᵀv（CG matvec）+ θ-grad。
- 前置：ρ(J_full)=0.984<1（含 p 非奇异）；点积自检 ⟨Jᵀv,w⟩=⟨v,Jw⟩ rel 1.07e-6。
- 修关键 bug：step_vjp 非确定性（所有持久 grad 须每 matvec zero，否则漂移→BiCGStab 发散）。
- GN 反解：列缩放纯 GN 一步从 (120,2.2)→(150,1.75)，abs_err 1e-6（3 工况凑满秩）。
- 产出：work/{adjoint_steady,fd_reference_steady,case4b_invert,spike_fixedpoint}.py · gate/check_L2b.py。

## 下一步
**adjoint 主线完成（L0→L2c 全绿）。** n=16 大规模 scaling 已实测（state_dim 17152，GPU/CPU parity rel ~1e-6，GPU 无速度优势=纯 GPU BiCGStab follow-up）。case4b 已写进 showcase_feng.md + platform_report（中英文）。主线收口。
两条线：**主线 adjoint 完成** ‖ **FEM 线 F0（Rui 另一 session）**。

## Rui 待办
- **验收 L2b**（5 分钟）：`python loop/gate/check_L2b.py` → L2b GATE PASS（dp0 rel 2.4e-7, dp1 4.5e-6）；`python loop/work/case4b_invert.py` → CASE4B GN PASS（反解回 (150,1.75)）。

## 升级/阻塞
（无）
