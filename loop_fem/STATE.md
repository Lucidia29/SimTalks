# FEM 线 STATE（Rui 远程盯这个）

> worktree `C:\_Projects\SimTalks\fem` · 分支 `feat/solid` · FEM-S = Claude Opus 4.8

## 当前阶段
**F0 — 纯显式动力学 FEM 求解器**（Tet4 + 线弹性 + lumped mass + central diff）

## 状态：🟢 Rui 放行 → F0 实现中
- ✅ 已读宪章 / 架构 / Coupler 接口 / provenance 分级
- ✅ 已核对仓库现状（`demcore/solid/` 待建；测试在 `./tests/`；本机 cpu）
- ✅ 已写 `loop_fem/spec/F0.md`（Rui 过目放行，§9 四判断确认）
- ✅ 已写 `loop_fem/tasks/codex_F0_golden.md`（双盲 brief + 禁用 token 清单）
- 🔨 Codex 后台跑金标准 ∥ FEM-S 攻 Warp kernel

## Worker 状态
- FEM-S：✅ `demcore/solid/fem_explicit.py` 实现完 + **自审全绿**（见下）
- Codex：后台跑 `scripts/fem_ref.py`（numpy fp64 金标准）+ harness + 网格 + gate

## FEM-S 自审（`loop_fem/work/fems_selfcheck.py`，独立于 Codex）✅ ALL GREEN
- patch P1 = 2.35e-6 / P2 = 2.96e-6（fp32 机器精度）
- rigid：f_int=0、能量漂移 5.7e-7、速度精确保持
- energy（同步速度）= 6.92e-4
- wave c=97.93 vs 100（2.07%，偏低=lumped mass 特征，方向正确）

## 状态：🟢 F0 gate 全绿，对抗审清，**待 commit + Rui 验收**

## 进度（全部 ✅）
1. FEM-S 核心 kernel + 自审 ALL GREEN
2. Codex 金标准（`scripts/fem_ref.py`）自检绿 + 双盲完整（未读我的实现）
3. 联合 gate 全绿：FemSolid(fp32) vs numpy(fp64) 瞬态 **3.29e-4** < 1e-3；闭式锚全过
4. pytest **17 passed**（4 V&V + 13 回归）；全仓 339 tests 收齐无回归
5. 双向对抗审：FEM-S 审 Codex 参考 clean；Codex 敌意审 FEM-S kernel → **5 findings 全修**
   - blocker：stable_dt 改元素特征值真界（原 h/c_d 启发式 safety=0.9 会炸）
   - major×3：BC 状态机分离 fixed/driven、大刚体平移 fp32 伪应变（u0 扣除）、材料 fail-fast
   - minor：退化单元统一 ValueError
   - 全部回归固化进 `tests/test_fem_review_fixes.py`
6. fp32 两道防护：重心化（远原点）+ u0 扣除（大刚体平移，纯平移现精确 0 应力）
7. 文档：LEDGER 里程碑、F0 spec §11 增补、provenance #33-#36（编号待主线 A）

## 下一步
- commit feat/solid（gate 绿）
- 报 Rui F0 验收（5 分钟：gate 绿 + 物理 sanity）
- 报主线 A：准备 merge feat/solid→main + provenance 编号协调
- F1（FemCoupler 单向 DEM→FEM）待 Rui 放行

## 待 Rui 拍板（见 spec §9）
- primary 动力学锚选「弹性杆纵波速 ν=0」而非悬臂梁（Tet4 locking 理由）
- patch test 用「常应力自平衡」代数恒等式形态
