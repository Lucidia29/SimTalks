# Review Packet ⑩ — Hertz 法向阻尼修正(Tsuji/EDEM 标准式)

> 分支 `auto/10-hertz-damping`(off main)。**状态:真正确性修复 + 单元 gate 绿;但(a)非螺杆输送 3× 的主因,(b)2 个旧基线测试需你判断重设。待 Rui 决定是否合 + 如何处理基线。**

## 做了什么

`simtalks/sim.py` Hertz 法向阻尼从
`fn -= beta·√(m_eff·k_hz)·vn`(割线刚度 k_hz=4/3E√(Rδ),缺前因子)
改为标准 Tsuji/EDEM 式
`fn -= 2√(5/6)·beta·√(m_eff·S_n)·vn`(法向接触刚度 S_n=2E√(Rδ))。
旧式 = 标准的 **0.447×** → 输入 e=0.3 实测弹回 **0.633**(欠阻尼 2×)。修后 e_eff=**0.397**(≈EDEM,Hertz+线性β 的固有 quirk,非精确 0.3,velocity-independent,dt 收敛)。linear 模型路径未动。

## Gate 证据

| gate | 结果 |
|---|---|
| **恢复系数单元测试**(新增 `tests/test_restitution.py`)| **6/6**:ST 实现 vs 独立 1D 标准式积分 <0.02(4 个 e 值)+ velocity-independent + 欠阻尼回归守卫 |
| **全量回归** | **451 passed, 2 failed, 2 skipped**(下方 2 个失败=预期基线漂移) |

## ⚠️ 决定性负面结果:**这不是螺杆输送 3× 的主因**

Rui GPU 重跑(auto/10)螺杆:conveyed(1157/1471/1856…)和 max|v|(~1.06)**与修复前几乎一样**。所以阻尼修复**不合输送差**。它仍是**独立的真正确性修复**(旧码根本不兑现输入恢复系数,影响所有 hertz 案例),但**与输送 3× 无关**。输送真因另查(见 [[project_edem_validation]]:已排除阻尼+基本移动 mesh 接触,缩到叶片几何/bulk/离群)。

## 2 个失败(预期基线漂移,需 Rui 判断,我未擅改)

1. `test_t0_4_normal_restitution_calibration`(注:在 `C:\_Projects\Mac\demcore\tests\` 旧 checkout 路径——pre-existing 环境串台,与本修改无关):期望 e_n=0.98,修后 0.956。**旧 buggy 欠阻尼恰好把 e 抬到 0.98 → 测试一直因 bug 而"通过"。** 修后是更正确的标准式值。建议:重设期望或放宽容差(0.01 对 Hertz quirk 过严)。
2. `tests/test_coupling_fem_bidirectional.py:181`:hertz_force 0.043 vs 期望 0.0526(rel 0.15),阻尼瞬态敏感。建议:核对测量时机后重设基线。

## 人工校验清单(给 Rui)

- [ ] 是否保留此修复(独立看是对的,但带基线 churn 且不解输送差)。
- [ ] 2 个失败测试:重设基线 / 放宽容差 / 还是别的。
- [ ] 旧路径 `C:\_Projects\Mac\demcore` 被 pytest 收集——要不要清理这个环境串台。
- [ ] 是否给材料补切向阻尼 ct(EDEM 有;当前 ct=0,次要保真项)。
