# FEM 线 LEDGER（里程碑 · 验收 · 升级）

---

## F0 — 纯显式动力学 FEM 求解器  ✅ gate 绿，待 Rui 验收 + 主线 A merge

**日期** 2026-06-13 · **分支** feat/solid · **loop** FEM-S（Opus 4.8）∥ Codex（gpt-5.5 xhigh）双盲对抗

### 交付
- `demcore/solid/__init__.py` + `demcore/solid/fem_explicit.py` —— FemSolid：Tet4 线弹性
  + lumped mass + central difference，atomic-free node-centric gather 装配，重心化抗 fp32 抵消。
- `scripts/fem_ref.py` —— Codex 独立 numpy fp64 金标准（双盲，未读 FEM-S 实现）。
- `tests/test_fem_explicit.py`（4 V&V）+ `tests/test_fem_review_fixes.py`（13 回归）。
- `loop_fem/gate/F0_gate.py` + `F0_result.md` —— 聚合三腿对账 gate。

### Gate（唯一真相）—— 全绿
| 锚 | 实测 | 判据 | 源 |
|---|---|---|---|
| patch P1 应力（fp32 Warp） | 3.3e-6 | <1e-5 | FEM-S 自审 |
| patch P2 内部自平衡（fp32） | 4.2e-6 | <1e-5 | FEM-S 自审 |
| patch P1/P2/grad-sum（fp64 numpy） | ~1e-15 | <1e-12 | Codex 金标准 |
| 弹性杆纵波速 ν=0 c=√(E/ρ) | 1.5%（FEM-S）/ 0.59%（numpy n=80，收敛） | <3% | 闭式锚 |
| 轴向基频 f₁ | 0.005% | <3% | 闭式锚 |
| 能量同步漂移 | 1.5e-4（FEM-S）/ 1.7e-9（numpy） | <1e-2 | 闭式锚 |
| rigid 平动 f_int/动量/能量 | ~机器零 | <1e-12 | 闭式锚 |
| **FemSolid(fp32) vs numpy(fp64) 瞬态** | **3.29e-4** | **<1e-3** | **交叉腿** |
| pytest（fem_explicit + review_fixes） | 17 passed | — | 形式 V&V |
| 全仓收集 | 339 tests，无回归 | — | — |

### 对抗审（Codex 敌意审 FEM-S kernel）→ 5 findings 全修 + 回归固化
- **blocker** stable_dt 用 `h/c_d` 启发式高估真 CFL ~20%，safety=0.9 会炸 → 改**元素特征值真界**
  dt_crit,e=2/√(λ_max(M⁻¹K))，默认 safety 0.5。
- **major** BC 状态机：fixed/driven 共 mask 顺序敏感 → 分离 `fixed_mask`（最高优先），
  set_displacement/set_state clamp fixed，set_driven_velocity 校验索引+拒驱动 fixed。
- **major** 大刚体平移 fp32 伪应变 → 三 strain kernel 加局部 u0 扣除（Σ∇N=0 等价），
  纯刚体平移现**精确 0 应力**。
- **major** 材料参数未 fail-fast（E<0→nan） → __init__ 校验 E>0/ρ>0/-1<ν<0.5。
- **minor** 退化单元 LinAlgError → 统一 ValueError（detJ 前置检查）。
- 审过认稳：determinism 位级一致、G-3 双缓冲、负定向单元、total_energy_sync 口径。

### FEM-S 审 Codex 金标准 → clean
独立推导（∇N 走插值矩阵解逆 vs FEM-S 的 Je⁻¹；装配 np.add.at vs CSR gather；
不同 6-tet 切分），物理收敛同一套，无同源错。

### G 守则对账
G-1 全 one-shot 预算 + device launch（诊断才 readback）；G-3 读旧写新双缓冲；
G-4 σ=C:ε C² 连续无屈服面；G-6 m_inv 预存只乘。

### provenance
#33-#36（Tet4/Hooke/lumped mass/central diff，全 PUBLIC 教科书）已登记
docs/provenance_register.md，**编号暂用、待主线 A 合并统一**。

### 已知限制（documented，非 bug）
- Tet4 弯曲偏刚/locking（故 F0 动力学锚用轴向波非悬臂梁）。
- fp32 状态：极端 extent/strain 比仍有残余精度损失（重心化 + u0 扣除已消主因）。
- 仅线弹性小变形、explicit-only、单一各向同性材料（见 spec §1.2 / §10）。

### 升级 / 待办
- 待 Rui F0 验收（5 分钟：gate 绿 + 物理 sanity）。
- 待报主线 A：准备 merge feat/solid→main + provenance 编号协调。
- 下一里程碑 F1（FemCoupler 单向 DEM→FEM）待 Rui 放行。
