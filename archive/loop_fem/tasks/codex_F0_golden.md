# Codex Brief — F0 双盲金标准（numpy fp64 参考 + 测量 harness + 网格 + gate）

> 你是 FEM 线的 **Implementer / 双盲金标准** worker（gpt-5.5 @ xhigh）。
> worktree `C:\_Projects\SimTalks\fem`，分支 `feat/solid`。
> 严格执行本简报。**验收命令自己跑，迭代到绿。**

## 任务目标
为显式动力学 FEM 求解器 F0 提供**独立的 fp64 金标准**：一套**纯 numpy**（禁 warp）
重新实现的 Tet4 线弹性显式求解器 + 解析锚的测量 harness + 网格生成器 + gate 脚本 +
pytest V&V。你的参考与 FEM-S 的 Warp 核心**互不相看**（双盲），最后由 gate 三角对账。

## 先读（仅这些 + 教科书公式）
- `loop_fem/spec/F0.md` —— 完整契约（数学、API、验收判据、容差）。**以它为准。**
- `scripts/mbd_ref.py` —— 同仓「解析参考」的风格范例（docstring/结构/provenance 注释）。
- 公开教科书公式：Hughes *FEM* 1987（Tet4/lumped mass/central diff）、Belytschko
  *Nonlinear FE*、Cook *Concepts and Applications of FEA*、Zienkiewicz & Taylor。

## 🚫 双盲禁用 token 清单（铁律）
- ❌ **不得读** `simtalks/solid/fem_explicit.py`（FEM-S 的 Warp 实现，可能尚未存在）。
- ❌ 参考实现**禁用 `warp` / `import warp` / `wp.`** —— 强制纯 numpy fp64，杜绝同源 fp32 错。
- ❌ 不得照搬 FEM-S 的变量名 / 数据结构 —— 从 §F0 spec 的理论**独立推导** Tet4 B/刚度/质量。
- ✅ 可读：F0.md、scripts/mbd_ref.py、公开文献。

## 交付物

### A. `scripts/fem_ref.py` —— fp64 numpy 金标准（核心交付）
纯 numpy（fp64）独立实现，需含：
1. **Tet4 运动学**：从参考坐标解 ∇N_a（常量）+ 单元体积 V_e（独立推导，spec §2.1）。
2. **本构**：各向同性线弹性 σ=λtr(ε)I+2μ ε，μ=E/2(1+ν)、λ=Eν/((1+ν)(1−2ν))（spec §2.2）。
3. **内力**：单元节点力 f_a=V_e·σ·∇N_a；组装到全局 f_int（你自己选装配方式，numpy 端怎么方便怎么来，无需 atomic-free）。
4. **lumped mass**：m_node=Σ ρV_e/4（spec §2.3）。
5. **central difference leapfrog 积分器**（spec §2.4），含固定节点 Dirichlet。
6. **诊断**：strain_energy、kinetic_energy。
7. **网格生成器**（共享 fixture，FEM-S 的 V&V 也会用同一网格做对比）：
   - `distorted_cube(...)`：单位立方切 5–6 个**不规则** tet，含 ≥1 内部节点（patch test 用；规则网格漏错 B）。
   - `slender_bar(L, n_axial, ...)`：细长杆 Tet4 网格，沿轴 ≥40 单元层（波速锚用）。
8. **测量 harness**：
   - `wavefront_arrival(...)`：远端首达时间检测 → 实测 c=L/t_arr。
   - `axial_fundamental(...)`：FFT 端位移取基频 f₁（次级佐证）。
   - `energy_drift(...)`：多周期总能漂移。

### B. 自验金标准（关键：参考须先自洽到绿，不依赖 FemSolid）
`scripts/fem_ref.py` 跑 `__main__` 自检，**对着闭式锚迭代到绿**（不需要 FEM-S 的实现）：
- patch test P1（常应力再现）+ P2（常应力内部节点自平衡）→ **机器精度**（fp64，<1e-12）。
- 弹性杆纵波速（ν=0）实测 c vs √(E/ρ) → **<2%**，且附加密收敛趋势。
- 无阻尼自由振动能量漂移 → **<1%**。
- 刚体平动：f_int≈0、动量/能量守恒。
> 这步证明你的金标准本身正确。绿了才有资格当 FEM-S 的对账基准。

### C. `tests/test_fem_explicit.py` —— pytest V&V（对 FemSolid API）
按 spec §3 的 `FemSolid` API（`__init__(nodes, elements, E=, nu=, rho=, device=, fixed_nodes=, global_damping=)`、
`step(dt, f_ext=)`、`stable_dt()`、`kinetic_energy()`/`strain_energy()`/`node_disp(i)`）写测试，
覆盖 spec §5.1–5.4 全部判据 + 容差断言。**FemSolid 由 FEM-S 实现，可能尚未存在** ——
测试用同一网格 fixture 对比 `FemSolid`（Warp-fp32）vs `scripts/fem_ref.py`（numpy-fp64）vs 闭式锚。
- 本机 `device='cpu'`（无 CUDA）。受限环境 pytest 加 `--basetemp`。
- §5.4 交叉：短瞬态轨迹 FemSolid vs numpy 参考相对差 <1e-3。

### D. `loop_fem/gate/F0_gate.py` —— 聚合 gate
跑全部锚，打印「锚 | 实测 | 金标准 | 误差 | PASS/FAIL」对账表，结果落 `loop_fem/gate/F0_result.md`，
任一红 → `sys.exit(1)`。

## 验收命令（自己跑，迭代到绿）
```
.\.venv\Scripts\python.exe scripts/fem_ref.py            # B：金标准自检全绿
.\.venv\Scripts\python.exe -m pytest -q tests/test_fem_explicit.py --basetemp=.pytest_tmp   # C：FemSolid 落地后跑
.\.venv\Scripts\python.exe loop_fem/gate/F0_gate.py      # D：聚合对账
```
> A/B 现在就能独立迭代到绿（不依赖 FemSolid）。C/D 涉及 FemSolid 的断言，
> 在 FEM-S 实现落地前会 import 失败/skip —— 那部分等合流，**先把 A/B 做到机器精度绿**，
> C/D 的脚手架与对账逻辑写好即可。

## 边界（红线）
- 只动 `scripts/fem_ref.py`、`tests/test_fem_explicit.py`、`loop_fem/gate/F0_gate.py`、`loop_fem/gate/F0_result.md`。
- **不碰** `simtalks/solid/fem_explicit.py`（FEM-S 的）、不碰 sim.py、不碰其它 simtalks 模块。
- 完成后把要点写进 `loop_fem/work/codex_F0_report.md`（做了什么、自检数字、对 spec 的疑点/反馈）。
