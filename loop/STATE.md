# Loop STATE（A 维护，机器+人可读）

updated: 2026-06-13 (L2a gate PASS)

## 当前阶段
**L2a ✅ gate PASS（待 Rui 验收）→ 下一步 L2b-spike**

主线 adjoint-at-convergence → Case 4b。决定（L2 蓝图 wf wuehrmm2o）：稳态不动点伴随（避 42GB 多步存储）；flow 分支基线（params 可标定）；拆 L2a→L2b-spike→L2b→L2c。

## 进度总览
| 级 | 内容 | 状态 | 双盲对账 |
|---|---|---|---|
| L0 | 收敛点伴随原理（1D Poisson） | ✅ Rui 验收 | rel 7.7e-6 |
| L1 | 接真实 demcore 变系数 GMG | ✅ Rui 验收 | rel 4.23e-7 |
| L2 蓝图 | run_to_steady/β链/record_func/FD预算 | ✅ | — |
| **L2a** | **单步真实 step() 混合伴随（双支+record_func）** | **✅ gate PASS** | **dp0 rel 4.09e-6** |
| L2b-spike | step-Jacobian matvec 可得性（门槛） | ⬜ 下一步 | — |
| L2b | 稳态不动点伴随反解 Gidaspow | ⬜ | — |
| L2c | GPU 规模化 | ⬜ | — |

## L2a 摘要（gate PASS）
- 机制：wp.Tape 自动微分 step kernel 链（θ→β→{drag, c_proj 双支}）+ record_func 收敛点 GMG 桥（暂停录制）+ 跳过 off-path correct/accumulate。
- 调试修两 bug（双盲+分支隔离 FD 定位）：phi 覆盖（符号错）、drag in-place（rhs 支量级错 31%）。
- 产出：work/adjoint_step.py · work/fd_reference_step.py(Codex) · gate/check_L2a.py · work/smoke_record_func.py。

## 下一步（A）：L2b-spike（门槛决策，几小时）
验证稳态不动点伴随的线性解可行性：在 n=4 冻结床收敛态 x* 上，用单步 tape 做 matrix-free VJP，测 (I−∂step/∂x)ᵀλ=g 的 CG/GMRES 是否收敛。收敛→锁定不动点伴随走 L2b；不收敛→退 checkpoint fallback。**L2 最大开放架构风险，必须先 spike。** L2a 的单步混合伴随正是这个 matvec 的构件。

## Rui 待办
- **验收 L2a**（5 分钟）：`python loop/gate/check_L2a.py` → L2a GATE PASS；dp0 双盲 rel 4.09e-6（见 LEDGER）。全程 CPU，不需 GPU 到 L2c。

## 升级/阻塞
（无）
