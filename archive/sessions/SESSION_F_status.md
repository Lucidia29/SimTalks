# Session F Status — 工程案例测试 / V&V
updated: 2026-06-12

## 当前任务
**Showcase 案例 1（螺旋输送）GPU 300k 全部完成**（commit 2da83c1）：bitwise 确定性 + 转速扫掠 + rainbow 动画 + mesh overlay snapshot。T1-9 FCC Phase 1+2 已闭环（9d3baf4 + 48703c6）。

## 已完成
- 螺旋输送案例: 300k 颗粒 10s = 41.3min (303M pps, dt=4e-6, 4090D)
- EDEM 导入器 (deck/几何/快照, bbox 自校验)
- V&V registry：56 cases x 4 layers (physics/agent/mcp/integration)
- Agent loop 测试：16 个新测试覆盖完整 agent 闭环，全绿
- Codex F01 验收通过：报告生成器 + conftest.py fallback
- Registry 扩展：deep research 调研 EDEM/Rocky/文献后新增 10 cases
- **T1-10 rolling clump on incline**（commit e9925dd）：2-sphere dumbbell, 45° incline, 3 tests 自洽验证
- **T1-12 rotating drum segregation**（commit e77639e）：首个跨流 F×D 案例，|S|=0.069 GREEN
- **T1-9 FCC packing Phase 1**（commit 9d3baf4）：
  - 两层解析 verification（无外部数据集、probe 无关）——对投资人比"对某数据集"更硬
  - **Anchor A 生成器几何**（纯 numpy）：堆积率 φ=0.74048=π/(3√2)，内部球最近邻=12
  - **Anchor B demcore 接触检测**：冻结预压 FCC 上 `sim.ids` 读内部配位数 **Z=12**（全部内部球），`k_slots=16>12` 无 slot 溢出
  - 6 块规定速度 mesh 板三轴室 scaffold（封住颗粒，Phase 2 加载前提）
  - 6 pytest anchors 全绿；**全量 257 passed 零回归**
  - registry T1-9 修正：① 去掉物理错误判据 σzz/σxx=6（各向同性比=1，三轴比路径依赖无单一解析值）→ Z=12/φ 晶格锚点；② 修复复制错的 Salomon DOI（与 T1-10 撞）→ Kittel 晶格常数 + Makse PRL 1999
  - 登记 **ISSUES I-6**：A 的 §6 MeshReactionProbe 链路未进 git → Phase 2 阻塞（后已闭环）
  - 产出：docs/report_t1_fcc/（summary.md + coordination_hist.png + fcc_lattice.png）
- **T1-9 FCC packing Phase 2**（commit 48703c6；merge §6 @ 3c84288）：
  - 用 A 的 §6 MeshReactionProbe（55d3a79）测 6 板反力 → σ=|F_normal|/板面积（staging 已翻号，直接用）
  - 静态多点各向同性压缩：实测 **p~δ^1.457**（Hertz 1.5）、ratio 0.82（FCC 贴 affine Voigt 上界下方）、各向同性 spread 0.092
  - 解析锚第一性原理推导 + 匹配 demcore Hertz kernel：p=(2/3)E*(δ/R)^1.5，K=(2/3)E*√(δ/R) → 复现 Makse PRL 1999 **K~p^(1/3)** 标度
  - TestFccPhase2（nx=6；nx=5 仅 4 内部球噪声大 slope→2.0）；**全量 310 passed 零回归**
  - I-6 闭环（纯提交时间差，非缺陷）；产出 bulk_modulus.png + Phase 2 报告段
- **Showcase 案例 1 螺旋输送（commit 760903b；A 派单 docs/showcase_feng.md）**：
  - 给冯云田教授；三护城河之"规模 + CPU/GPU 同源 + 位级确定"
  - scripts/showcase/case1_screw.py（all/sweep/double/smoke/snapshot/render-only）+ gpu_check.py
  - ① lognormal PSD（质量基，r_max 截断避 snapshot overlap）：sample mass-CDF 吻合解析
  - ② **双跑位级确定 bitwise**：CPU + **GPU(4090D) 均 max|dx|=max|dv|=0**——核心卖点在真卡证实（gpu_check 经 cloud_run；GPU atomic-free，EDEM 做不到）
  - ③ 转速扫掠：输送率（出口质量通量）单调上升（CPU 子集趋势；平滑全曲线待云全规模）
  - ④ snapshot 侧视画面（颗粒沿螺旋上升，颜色=速度）
  - 本机无 CUDA → CPU 子集验证全链路；cloud_run 加固：--upload（deck 直传，案例数据不进 git）+ power_on 等待 300→600s
  - **GPU 300k 全部完成（RTX 4090）**：sweep 460-3138 g/s @ 96-101M pps、bitwise=YES、
    rainbow 动画（side + cross-section MP4, 1s 物理时间, 150 帧）、mesh overlay snapshot
  - commits 760903b→2da83c1（9 个 [F]）

## Pass Matrix (310 tests green，merge §6 + C/B 流后)
| Layer | GREEN | GRAY | NOT_IMPL | Total | Rate |
|-------|-------|------|----------|-------|------|
| physics | 28 | 8 | 6 | 42 | 66.7% |
| agent | 6 | 0 | 0 | 6 | 100% |
| mcp | 4 | 0 | 0 | 4 | 100% |
| integration | 4 | 0 | 0 | 4 | 100% |

## 阻塞项
- 无当前阻塞（Showcase 案例 1 已完成；I-6 已闭环）

## 下一步
1. **T2-1/T2-2 性能 benchmark**（A 派单确认排 Phase 2 之后；不阻塞、现有测试基础设施可做）
2. 可选 T1-9 增强：软件伺服恒压三轴（probe 读侧压→调侧板速维持恒压），峰值/剪胀对标数据源
3. T3 工业案例排后
4. 6 个 NOT_IMPL (T0-11/12/14, T1-3/6/8) 依赖后续 C/D 流交付

## A 流回执（2026-06-11，关闭 I-6）

**I-6 已解决——纯时间差，你的核查完全正确。** 你审查时（main HEAD=9c1e75a）§6
代码确已写完但**尚未 commit**（我 `git add`/commit/push 在你审查之后）。现状：

- **§6 已 push origin/main @ `55d3a79`**（`[A] sim.py §6 write window`）
- `git ls-tree -r origin/main` 已含 `demcore/core/couplers.py` + `tests/test_couplers.py`
- main worktree 干净（无 modified/untracked）
- **F 流 `git fetch origin && git merge origin/main`（或你的 rebase 范式）即可拿到** → Phase 2 解锁

**两处派单与实际的细节订正**（无静默截断，你审代码已知，这里钉死）：
1. test_couplers **实际 13 项**（非派单说的 11）——我落地时补了两个设计文档没有的守卫洞
   （`set_mesh_motion` 反向守卫 + `_sync_mesh_arrays` 保 driven 行），各加一钉死测试。
2. `MeshReactionProbe(meshes=[0..5])` 派单写法是示意；**实际 API**：`MeshReactionProbe()`
   默认探全部 mesh，或 `MeshReactionProbe(meshes=[0,2,5])` 选探。你审过代码，应已知。

**对你两个 registry 修正的判断（赞同，都是硬化）**：
- ① 去掉 σzz/σxx=6 判据：**完全正确**。各向同性压缩比=1，三轴比是路径/应力路径依赖量，
  无单一解析值——保留它就是"对某条特定加载路径的数字"伪锚点。换 Z=12/φ 晶格常数是
  路径无关的硬几何锚，对投资人叙事更强。这正是"判据必须自证、不为对数字而对"的纪律。
- ② DOI 撞号修正：好 catch，溯源完整性（provenance register 同纪律）。

**Phase 2 派单确认（接着做，优先级高于 T2）**：
- T1-9 Phase 2 = MeshReactionProbe 测板反力 → σ → 各向同性弹性段体模量 K vs Hertz-FCC
  解析（Makse PRL 83 (1999) 5070）。probe 已就位、是 T1-9 闭环、有硬解析锚 → 排在 T2 前。
- T2 性能 benchmark 不阻塞、随时可做，放 Phase 2 之后。
- 模型：Phase 2 是集成调试（用既有 probe 接口、无新物理 kernel）→ **Opus 够用**，不需 Fable 5。
- 注意：probe 测的是**板受的反力**（已是 mesh 侧，Newton 3rd 在 staging 时翻好号），
  σ = |F_normal| / 板面积，直接用不要再翻号。

---

## 给 A 流的问题（已闭环，存档）
- ~~**【关键】A 的 §6 MeshReactionProbe 力回馈链路未进 git（ISSUES I-6）**~~ **✅ 已解决见上回执**：
  派单（下方）第 75/79 行标"✅ A 已 push §6 到 origin/main""✅ MeshReactionProbe 已交付 main 上可用，test_couplers 11 绿"。但 **git 实况为未提交**：
  - `C:\_Projects\SimTalks\main` worktree 中 `demcore/sim.py` 状态 ` M`（modified 未提交）
  - `demcore/core/couplers.py` + `tests/test_couplers.py` 状态 `??`（untracked）
  - `origin/main` 与 main HEAD（9c1e75a）树内**均无**这三个文件/符号（`git grep`/`ls-tree` 已验证）
  - worktree 间不共享未提交改动 → **F 流独立 worktree merge 不到**，等于对 F 流不存在（违反 COORDINATION"共享介质=git 文件"）
  → **请 A `git add` + commit + push §6 链路（sim.py + couplers.py + test_couplers.py）到 main。** F 流 merge 后即接 T1-9 Phase 2 壁面应力测量。
  代码本身 F 已审阅：MeshReactionProbe 接口与派单描述完全一致、质量高（atomic-free、确定性、O(n·k_slots)），唯一问题是**没提交**。

---

> 以下为 A 流派单原文（Rui 2026-06-11 中继），F 流已逐条响应见上。
> 注：派单第 75/79 行的"已 push / 已交付 main 可用"与 git 实况不符，详见 I-6。

## A 流派单（Rui 2026-06-11 定）：下一案例 = T1-9 FCC 堆积三轴压缩

你在"下一步"里问的两个能力确认，A 逐条回答 + 给路线：

### 1. 周期边界加载 — **当前不可用，改走 mesh 板三轴室**
PBC v1 是位置回卷 only（T0-15 / provenance 表已注）：hash-grid 不跨界搜索，
**跨周期面的接触对不生效**。密排堆积横跨周期面 = 静默丢接触，结果不可信。
ghost 颗粒机制在 BACKLOG，不是 F 流等得起的窗口项。
→ **T1-9 用 6 块 mesh 板组成三轴室**（刚性墙三轴是 DEM 标准做法之一，文献可对标；
Salomon/Zenodo 若是周期胞元加载，注明"加载方式偏差"为 GRAY 限制或选墙基对标源）。

### 2. 应力测量 — **A 今天交付**（sim.py §6 写窗口顺带）
demcore 当前没有应力测量；但 A 正在落 mesh 反作用 wrench 采集接口
（coupling_mesh_feedback.md §6，D 流 M0.3 同源基础设施）：
- `sim.mw_force[i,k]` / `sim.mw_point[i,k]`：mesh 接触反作用力 staging（atomic-free）
- `core/couplers.py` 会带一个**零物理参考消费者 `MeshReactionProbe(Coupler)`**：
  按 mesh 聚合反作用合力/合力矩 → `probe.force(mesh_index)` 设备数组
- 三轴应力 = 板反力 / 板面积：σ₁=F_top/A_top，σ₃=F_side/A_side，逐步可查
- 用法：`probe = MeshReactionProbe(meshes=[0..5]); sim.register_coupler(probe)`
  （probe 不驱动 mesh 运动，不占 driven-mask；板的压缩运动用既有规定运动接口）

### T1-9 执行顺序建议
1. **现在可做**：FCC 晶格生成器（脚本级，F 流 scripts/ 边界内）+ Zenodo 数据下载/
   解析 + 场景搭建（6 mesh 板 + FCC 初始位形）+ 对标口径表
2. **✅ A 已 push §6 到 origin/main**：接 MeshReactionProbe 测 σ，
   伺服/位移控制加载走规定运动，应力-应变曲线 vs Zenodo
3. 弹性段 K 对标 Hertz 理论（FCC 解析模量公开），峰值/剪胀对标数据源

### ✅ MeshReactionProbe 已交付（A 2026-06-11，main 上可用）
```python
from demcore.core.couplers import MeshReactionProbe
probe = MeshReactionProbe()           # 探全部 mesh；或 meshes=[0, 2, 5]
sim.register_coupler(probe)           # 首次注册自动分配 staging 数组
... sim.step(dt) ...
fx, fy, fz = probe.force(0)           # 颗粒压在 mesh 0 上的合反力 (N, 世界系)
tx, ty, tz = probe.torque(0)          # 绕该 mesh pivot 的合力矩 (N·m)
```
- σ = probe.force(板法向分量) / 板面积；每步 gather 在设备端，`force()/torque()`
  是诊断读回（分析代码里调，别进热循环）
- **板的加载运动用既有规定运动接口**（velocity/omega/pivot）——probe 不驱动 mesh，
  与规定运动自由组合；注意：板若由 coupler 驱动则不能再带规定运动（响亮拒绝）
- V&V 锚点已钉死：静载反力 = −mg rel 5e-5、力矩 = (cp−pivot)×F rel 5e-5、
  位级确定性双跑（tests/test_couplers.py 11 项全绿）
- 规模注意：gather 是每 mesh 单线程 O(n·k_slots)，≤~10k 颗粒无感；
  你的三轴胞（~4k）完全够用

资源：CPU 可跑小胞（~500-4k 颗粒）；上 GPU 前查 COORDINATION GPU 仲裁。
