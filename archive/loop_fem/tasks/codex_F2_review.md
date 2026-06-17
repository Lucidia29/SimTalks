# Codex Brief — F2 对抗审（敌意 review FemCoupler 双向 delta）

> F2 V&V 5 passed、gate 全 PASS、sim.py 零 diff。切换对抗审查者，默认敌意，
> 预设 `simtalks/coupling/particle_fem.py` 的**双向（F2）新增**有 bug。
> worktree `C:\_Projects\SimTalks\fem`，分支 feat/solid。

## 审查对象（聚焦 F2 delta，F1 已审过）
`simtalks/coupling/particle_fem.py` 的 **bidirectional 路径**：`_fem_to_skin` kernel、
`__init__(bidirectional=)`、bind 里 `owned_meshes=(mesh,)`/`_msh`/`_origin_vec`、
update 末尾的 `_fem_to_skin` launch + `msh.refit()`。对照 `loop_fem/spec/F2.md`、
`simtalks/coupling/particle_mbd.py`（_skin_update + refit 范例）、G 守则。

## 已知现状（不重复，找 F2 新增的隐患）
- spike + 5 V&V 绿：writeback 2.3e-9、mesh 追踪 FEM、F1/F2 差异、力守恒、单向回退、sim.py 零 diff。
- F1 共享代码（stage/reduce/barycentric/bind 校验/subcycle）已对抗审过 7 findings 全修，**不重审**。

## 敌意清单（F2 专项，逐条找反例/复现）
1. **双缓冲时序**：update 末尾 `_fem_to_skin` 读 `self.fem.x` —— fem.step 子循环后 self.fem.x
   是否确为最新位置缓冲（FemSolid swap 后）？写 mesh 用的是本步 deform 后还是上步？
2. **owned-mesh / refit 时序**：update 在 _advance_meshes 前触发；owned mesh 被 _advance_meshes
   跳过，但本步 compute_forces（update 前）用的是**上步**写回的 mesh —— 双向一步延迟对吗？
   refit 后 BVH 与 points 一致？多 mesh / mesh_advance_every>1 时 refit 节奏有无问题？
3. **_origin_vec**：fp32 origin 加回；大坐标 mesh 下 writeback 的 fp32 精度（与 FEM 重心化交互）？
4. **模式切换 / owned_meshes 实例 vs 类属性**：bidirectional=False→owned_meshes=()（F1 回退）；
   register 前 owned_meshes 是否正确（bind 设实例属性遮蔽类属性）？同一 coupler 重复 bind 切换模式？
5. **late-motion guard 与 owned mesh**：F2 下 mesh 被 own（driven），update 的 `_mesh_motion` 检查
   是否误伤（owned ≠ prescribed motion，_mesh_motion 应仍为 0）？构造反例。
6. **mesh 速度反馈缺失的后果**：v1 表面速度=0，接触阻尼/切向用 0 面速度 —— 是否在某工况下
   造成非物理能量注入/反弹（不只是精度，是否破稳定）？
7. **确定性**：_fem_to_skin + refit 多跑位级一致？refit 是否引入非确定性？

## 交付
- `loop_fem/work/codex_F2_kernel_review.md`：每条 = 严重度 + 复现/论证 + 建议修法。
  找不到 blocker 也明说审了哪些、为何认为稳。
- ⚠️ **只读审 + 写 review 文档 + 复现到 loop_fem/work/**。**不改** simtalks/。
