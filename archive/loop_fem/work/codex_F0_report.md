# Codex F0 Golden Report

## 做了什么

- 新增 `scripts/fem_ref.py`：纯 NumPy fp64 Tet4 显式动力学金标准。
  - Tet4 常量 `grad_N`/体积独立求解。
  - 张量形式 Hooke 线弹性、内力装配、lumped mass。
  - central-difference/leapfrog 积分、固定节点、能量诊断。
  - `distorted_cube()` 与 `slender_bar()` 网格 fixture。
  - `wavefront_arrival()`、`axial_fundamental()`、`energy_drift()` 测量 harness。
- 新增 `tests/test_fem_explicit.py`：FemSolid API 的 patch、波速、energy/rigid、短瞬态交叉 V&V。
- 新增 `loop_fem/gate/F0_gate.py` 与 `loop_fem/gate/F0_result.md`：聚合 gate 与对账表。

## 自检数字

用当前可用解释器 `python` 跑通；简报指定的 `.venv\Scripts\python.exe` 当前不存在。

| 锚 | 实测 | 判据 | 状态 |
|---|---:|---:|---|
| patch P1 stress rel | 6.120374e-15 | <1e-12 | PASS |
| patch P2 interior rel | 2.441513e-15 | <1e-12 | PASS |
| grad sum abs | 9.037626e-16 | <1e-12 | PASS |
| wave c rel error n=80 | 5.897007e-03 | <2e-2 | PASS |
| wave convergence e120<=e40 | 4.524101e-03 <= 9.467243e-03 | true | PASS |
| energy end drift | 1.697446e-09 | <1e-2 | PASS |
| rigid force/momentum/energy/strain | <=1.0e-12 | <1e-12 class | PASS |
| FemSolid vs numpy transient | 5.666464e-04 | <1e-3 | PASS |

## 对 spec 的疑点/反馈

- `distorted_cube()`：spec 写“5-6 个 tet 且含内部节点”。若要求内部节点有闭合 patch star，实际需要把至少一个 tet 细分成 4 个子 tet；当前实现为 6-tet cube split 中插入 1 个内部节点，总计 9 tet。这是为了让 P2 内部节点自平衡有真实闭合支撑。
- FemSolid API 契约只列 `step/stable_dt/energy/node_disp`，但 patch algebra 和 energy/rigid 初值需要设置 current position 与 velocity。当前仓库里的实现提供 `set_state(x=None, v=None)`；建议把测试/调试 setter 或 prescribed velocity BC 明确进 F0/F1 验收接口。
- 当前普通 Python/PowerShell 进程对 `loop_fem/gate/F0_result.md` 写入会触发 Windows `PermissionError`，但 `apply_patch` 可以写入。gate 已改为内容变化时才写；若未来结果变更且权限仍受限，会打印 warning，但数值红绿仍按锚判断。
