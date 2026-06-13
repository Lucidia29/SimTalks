# FEM 线 LEDGER（里程碑 · 验收 · 升级）

---

## F0 — 纯显式动力学 FEM 求解器  ✅ **Rui 验收通过（2026-06-13）** · commit `103cd79` · 报主线 A merge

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
- ✅ Rui F0 验收通过。报主线 A（progress/SESSION_S_status.md）。

---

## F1 — FemCoupler 单向耦合（DEM→FEM）  ✅ gate 绿 + 对抗审清，待 Rui 验收

**日期** 2026-06-13 · **分支** feat/solid · loop FEM-S ∥ Codex 双盲对抗

### 交付
- `demcore/coupling/particle_fem.py` —— `FemCoupler`（继承 Coupler）+ 2 kernel：读 sim.py
  现有 mw_force/mw_point 接触反作用 → mesh_query 定位三角 → **显式重心坐标**分到 FEM 表面节点
  → FEM f_ext → 子循环 fem.step。atomic-free（per-particle stage→per-surface-vertex 定序 reduce）。
  **owned_meshes=()，零写入 sim.py mesh**（单向）。放 coupling/（镜像 ParticleMbdCoupling，
  不改 core/couplers.py；已报 A 此偏离 spec §3 字面的理由）。
- `scripts/fem_coupling_ref.py` —— Codex 独立 numpy fp64 金标准（重心分配 + 压缩沉降）。
- `tests/test_coupling_particle_fem.py`（6 V&V）+ `tests/test_coupling_fem_review_fixes.py`（6 回归）。
- `loop_fem/gate/F1_gate.py` + F1_result.md。
- FemSolid 增量：暴露 `f_ext`/`displacement` 诊断；`stable_dt` 加阻尼稳定限。

### Gate / V&V —— 全绿
| 锚 | 实测 | 判据 |
|---|---|---|
| 力传递守恒（Σ节点力=Σ接触反作用） | 精确（重心 Σw=1） | <1e-5 |
| 重心分配 vs 独立 numpy fp64（逐节点） | **3.6e-8** | <1e-3 |
| 压缩沉降 FEM-only vs δ=FH/(EA)（locking-free ν=0） | <5% | <5% |
| 单向：DEM mesh points 跑后逐字节不变 | True | — |
| numpy 锚（重心守恒/保矩、压缩沉降） | ~1e-16 / 1.46e-6 | fp64 机器精度 |
| pytest（particle_fem + review_fixes） | 29 passed（全 FEM+coupling）| — |
| 全仓回归（F0/F1 基线） | **345 passed, 1 skipped**（17min）；含 F1 fix 后 351 收齐 | — |

### 双盲交叉腿抓到并修了一个真 bug
力守恒精确但逐节点对账 rel=0.63 → 深挖：误把 Warp `mesh_query_point_no_sign` 的 (u,v) 当
(1-u-v,u,v) 重心（Warp 约定不符，探针实证）。改为 cp+三角顶点**显式算重心**（与 numpy 同源）
→ matches_numpy 0.63→3.6e-8。**这是单看力守恒发现不了的逐节点错位，双盲价值兑现。**

### 对抗审（Codex 敌意审 FemCoupler）7 findings 全修 + 回归固化
- 变步长绕过 CFL → n_sub 每步重算 + isfinite/cap guard。
- 多 coupler 重复推 FEM → FemSolid 单 owner guard（register 响亮拒绝）。
- 退化面静默丢力 → bind 时按面积拒退化面 + kernel miss 计数（dropped_contacts 诊断）。
- 面外点非物理权重 → 重心 clamp≥0 + renorm（保守恒、消负载荷）。
- (n×n_node) staging OOM → 改 surface-compact (n×n_surf)（local 顶点索引即列）。
- late set_mesh_motion 破坏单向 → update 时校验 bound mesh 仍静止。
- v2n 单面塌缩/非单射 → bind 时单射 + 非退化校验。
- 审过认稳：determinism 位级一致、stage zero_+reduce overwrite 无 stale、单向主路径、设备护栏。

### G 守则
G-1 device-only（诊断才 readback）；G-3 stage 读旧写新；G-4 线性连续；
原子仅诊断 miss 计数（不在力路径，确定性保持）。

### provenance #37（一致节点载荷/重心分配，PUBLIC）已登记，编号待主线 A 协调。

### 已知限制（documented）
- F1 单向：FEM 变形不反馈 DEM（DEM 看原 mesh）→ F2 双向才碰 sim.py mesh。
- staging (n×n_surf) 仍随颗粒×表面节点增长；极大规模需 per-contact compact（spec §4 backlog）。
- 压缩沉降锚为 FEM-only（DEM-coupled 测试只验耦合正确性，因 fp32 下单颗粒微载荷 δ 难弛豫到位）。
- FEM 表面节点须与 DEM mesh 顶点 1:1（vertex_to_node 单射）。

### 升级 / 待办
- 待 Rui F1 验收（gate 绿 + 物理 sanity）。
- 报主线 A：feat/solid 含 F0+F1，准备 merge + provenance #33-#37 编号协调。
- F2（双向，碰 sim.py mesh 写窗口）待主线收口 + Rui 拍板。
