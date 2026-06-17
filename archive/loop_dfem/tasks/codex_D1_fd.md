# Codex Brief —— D1 双盲 FD 金标准（dL/dE on fem_forward）

> 你是 D-line 的双盲金标准 worker。为 D1（可微 FEM-only）写**独立有限差分金标准**：
> 中心 FD 求 fem_forward 的 dL/dE（及 dL/dν），多步长一致性检验，出 golden JSON。
> 这是 E 的不动点伴随最终要对齐的参考（adjoint vs FD rel<1e-3）。

## 先读（仅这些）
- `loop_dfem/spec/D1.md` + `loop_dfem/CONTRACT.md` S1/S4。
- `simtalks/solid/fem_diff.py` 的**公共接口**：`fem_forward(scene, theta) -> {"L", ...}` 和
  `d1_scene()`（canonical 场景）。**把 fem_forward 当黑盒调用**。

## 🚫 双盲禁用 token 清单（铁律）
- ❌ **不得读** `fem_diff.py` 的 forward/kernel **内部实现**（只用 `fem_forward`/`d1_scene` 公共 API 黑盒调）。
- ❌ **不得读/不得用任何伴随**（adjoint）代码 —— FD 必须完全独立于伴随。
- ❌ FD 自己实现（中心差分），不调用任何梯度 API。
- ✅ 可读：D1.md、CONTRACT.md、fem_diff 的**函数签名/docstring**、numpy。

## 交付：`loop_dfem/work/fd_reference_fem.py` + `golden_D1.json`
1. 用 `d1_scene()` 取 canonical 场景；基准 θ=(E,ν)=(1e7, 0.0)。
2. **中心 FD** dL/dE = (L(E+h)−L(E−h))/(2h)，多步长 h/E ∈ {1e-2, 1e-3, 1e-4}（同理 dL/dν，
   ν=0 处单侧或小扰动）。每个 h 调 `fem_forward` 两次取 L。
3. **一致性检验**：FD 随 h 收敛（相邻 h 的 dL/dE 相对差 < 1e-2，证 FD 进入收敛区，非噪声）。
4. **物理 sanity**：dL/dE < 0（E↑→deflection↓）。
5. 出 `golden_D1.json`：{scene 摘要, theta, L, dLdE(各 h + 收敛值), dLdnu, 一致性指标}。
6. `python loop_dfem/work/fd_reference_fem.py` 自检：打印 FD 表 + 一致性 PASS/FAIL，写 JSON。

## 注记（给你定心，非要求你验）
线弹性下 L∝1/E ⇒ dL/dE 应≈ −L/E（FEM-S 自检 FD 命中到 1e-6）；你的多步长 FD 收敛值应与此一致，
但**你独立算，不要假设**——这正是双盲交叉的意义。

## 边界
- 只动 `loop_dfem/work/fd_reference_fem.py`、`loop_dfem/work/golden_D1.json`。
- 不碰 `simtalks/`、不碰伴随。完成写要点到 `loop_dfem/work/codex_D1_report.md`。
