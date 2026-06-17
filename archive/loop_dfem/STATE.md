# Loop STATE — 可微 DEM-FEM 线（D-line，A 维护）

updated: 2026-06-13（立线，等三流就位）

## 当前阶段
**D1 启动准备** — 可微 FEM-only（deflection 对 E 的梯度，不动点伴随 vs Codex FD）。

## 进度
| 级 | 内容 | 状态 |
|---|---|---|
| 治理+契约 | CHARTER / CONTRACT / D1 spec | ✅ A 已铺 |
| D1 | 可微 FEM-only（dL/dE vs FD，K 对称 CG 不动点伴随） | ⬜ 等 FEM-S forward + E harness |
| D2 | 梯度穿 DEM→FEM 耦合（given-contact-set） | ⬜ |
| D3 | 反解 demo + 挂 G-line 第二 family（fem_deflection/youngs_modulus + SolidScene） | ⬜ |

## 三流就位状态
- **A**：契约 + 治理就绪;待 FEM-S forward 接口落地后写伴随接口 + G-line 接入。
- **FEM-S**：先收尾 F3 coupler（对 sim.py hook，已交）→ 转 D1：按 CONTRACT S1 暴露 fem_forward + run_to_rest + 参数叶子。
- **E**：standby → 进 D1：按 CONTRACT S2 出不动点伴随 harness（复用 L2b 结构，K 对称 CG）+ given-contact-set。
- **Codex**：D1 FD 金标准（双盲）。

## 依赖（已就绪）
- L2b 不动点伴随结构 `loop/work/adjoint_steady.py`（A 复用做 FEM 版）。
- G-line calibration schema `simtalks/calibration.py`（A 扩第二 family）。
- FEM solver `simtalks/solid/fem_explicit.py` + FemCoupler（已 merge main，autodiff-ready）。

## 下一步
FEM-S 收尾 F3 → 转 D1 forward;E 进 D1 harness;A 待两者接口后接伴随 + G-line。Rui 验收 D1。

## 升级/阻塞
（无）
