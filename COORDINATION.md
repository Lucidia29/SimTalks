# 多流并行协调板(repo 即共享大脑)

> 体系总纲与进度见 docs/SESSIONS.md;本文件管运行机制。
> 每个 session 开工先读:SESSIONS.md → 本文件 → DECISIONS.md → ISSUES.md;收工更新状态板。

---

## 协作协议(Rui + A 流 + B/C/D/E/F 流)

### 角色分工

| 角色 | 职责 | 不做 |
|------|------|------|
| **Rui** | 物理验收(V&V 判定)、信息中继(在 session 间带话)、冲突仲裁、不可逆决策 | 不写代码、不手动合并 |
| **A 流(本 session)** | 架构设计、COORDINATION 维护、代码 review、合并把关、接口设计 | 不碰其他流的物理实现 |
| **B/C/D/E/F 流** | 各自物理域的实现+V&V,在自己分支上工作 | 不碰别人的文件、不直接合 main |

### 信息流转机制

**各 session 之间无直接通信**。共享介质 = git 仓库里的文件。

1. **每个 session 开工(必做)**:读 `COORDINATION.md` → `C:\_Projects\SimTalks\progress\SESSION_X_status.md` → `DECISIONS.md`
2. **每个 session 收工(必做)**:更新 `C:\_Projects\SimTalks\progress\SESSION_X_status.md`,格式见 `progress/README.md`
3. **完成里程碑节点时**:在 status 文件"已完成"区追加条目,附 commit hash 或关键数字
4. **需要 A 流输入时**:在自己的 status 文件写明 `blocked:` 行,Rui 带话给 A
5. **A 流回复**:直接写到文件(如更新接口文档、写 API 示例),或在 COORDINATION 留指令
6. **跨流依赖**:写到下方依赖表,A 流排优先级
7. **A 流定期巡检**:读 `progress/` 下所有 status 文件,汇总到下方流状态板,处理阻塞项

### Status 文件模板(各流必须遵守)

每个流维护 `C:\_Projects\SimTalks\progress\SESSION_X_status.md`(X = A/B/C/D/E/F),格式:

```markdown
# Session X Status
updated: YYYY-MM-DD

## 当前任务
(正在做什么,一句话)

## 已完成
- (本轮完成的事项,带 commit hash)

## 阻塞项
- blocked: (需要谁提供什么,如 "需要 A 流设计力回馈接口")
- (无阻塞则写"无")

## 下一步
(收工后下次该做什么)

## 给 A 流的问题
(需要 A 流回答的技术问题,A 流会直接在此文件下方回复或写到对应接口文件)
```

**规则:每个 session 只写自己的 status 文件(`progress/SESSION_X_status.md`),不改 COORDINATION.md**。
A 流负责读 `progress/` 下所有 status → 更新 COORDINATION 中的流状态板 + 处理阻塞/问题。

### Rui 的最小操作流程

```
切到某 session → 让它读 COORDINATION.md → 告诉它"继续" → 它工作 → 它更新状态
切回 A → 说"B/C 更新了状态" → A 自己去读文件、review、决策
```

你不需要记任何技术细节,文件系统就是共享记忆。

### 依赖与阻塞登记表

| 日期 | 请求方 | 依赖 | 描述 | 状态 |
|------|--------|------|------|------|
| 06-11 | C | A | FieldPlugin 钩子(post_force/post_integrate) | **已交付** core/plugins.py, 已提交 ad1f21c, 9/9 绿 |
| 06-11 | C | A | feat/fields rebase 到 main 授权(拿 FieldPlugin+Factory) | **已授权(A)**:Factory 已合(16da34a),现在 rebase 时机正好;API 见 core/plugins.py docstring,用例见 demcore/sim.py attach_plugin |
| 06-11 | D | A | 网格边界力回馈接口(MBD 体=动力学化网格边界) | **已设计** docs/coupling_mesh_feedback.md(3 路设计+对抗验证)。**atomic-add 否决**(破坏 T0-16 确定性+E-1/E-9 可微);改 atomic-free 反演 clump_reduce。**M0 不需此接口,D 可立即开**;sim.py 写窗口 A 在 D 到 M2/M3 时落地 |
| 06-11 | E | A | 守则 G-4(力对状态连续→pathwise 可微)升格为 B/C/D 新 kernel 强制 review 项 | **已升格(A)**:PoC-2 二次实证后,G-1/G-3/G-4/G-6 列为新 kernel 强制 review 项(见上"可微护城河编码守则") |

---

## 流边界(详细章程见 tasks/SESSION_*.md)

| 流 | 分支 | 允许写 | 禁止写 | GPU |
|----|------|--------|--------|-----|
| A 总编排/架构 | main 直接 | core/、接口层、协调文件、docs | 物理域实现 | 偶发 |
| B 颗粒功能 | feat/particle | **sim.py(默认所有者)**、generate/schema/runner、tests | fields*/fluid*/fem* | 回归 |
| C 热→CFD | feat/fields | thermal/、fluid/、coupling/particle_fluid.py、tests | sim.py(钩子窗口除外) | 中 |
| D MBD→FEM-DEM | feat/mbd | mbd/、coupling/particle_mbd.py、tests | sim.py(钩子窗口除外) | 中 |
| E 可微 | feat/diff | experiments/diff/、docs/diff_* | 一切核心(PoC 验证后再谈) | 中 |
| F 案例测试 | case/* | scripts/、edem_import、docs/report_*、ISSUES.md | demcore/ 其余(bug 登 ISSUES 不自修) | **大户** |

## 合并协议
1. main 唯一真相;合并前全量门禁绿(pytest tests -q);**一次只合一个流**;
2. 提交信息带流前缀 `[B]`/`[C]`/...;
3. sim.py 写窗口:非 B 流要动 sim.py,先在下表登记,A 流仲裁错峰;
4. E 流工作在自建 tag 冻结点上;
5. 合并由 A 流执行,Rui 或各流 session 不直接 merge 到 main。

## sim.py 写窗口登记
| 日期 | 流 | 改动范围 | 状态 |
|------|----|---------|------|
| 06-11 | A | FieldPlugin 钩子(post_force/post_integrate 注册点) | **已完成** |
| 06-11 | D | mesh 接触 kernel 内反作用 wrench 回收(力回馈接口) | **已设计,scope 改定**(docs/coupling_mesh_feedback.md §6):非 atomic;compute_forces +3 参 + mesh 分支 2 写、prune_slots +1 行清零、step 插 coupler 循环、register_coupler、设备速度表 kernel。A 在 D 到 M2 时落地 |

## 合并待办提醒(A 流)
- ✅ **B 流液桥合并完成(f1eda25,门禁 187/1)**。
- **D 流合并(feat/mbd @ a424b2d)** 合并前置:① Rui 物理验收 ✅ ② GPU 回归 **⛔ FAULT**
  ③ D 测试硬化 ✅(a424b2d) ④ 合并时不传播 037a6f5 删除 + STL 行尾 ✅(已恢复)。
  **GPU SEGFAULT** 在 particle_mbd.py:114 `wp.launch(_surface_motion_update)`,
  test_t0_m5_drum_equivalence 触发。CPU 端 gpu-test/d-mbd-premerge 211/1 全绿,云端 fault。
  详情见 progress/SESSION_D_status.md;复现分支 origin/gpu-test/d-mbd-premerge。
  **等 D 修复后 A 重测云回归 → 绿后合并。**
- ✅ **B 流团簇模板第二轮可合并**(feat/particle @ 95876c8,门禁 191/1):60dbae8 + 95876c8,
  A 已粗审 generate.py 结构(ClumpTemplate + stamp_clumps + assemble_clump_sources),
  待 D 合并完成后续合此轮(避免合并队列乱序)。
- **D 流合并时**:feat/mbd 的隔离清理提交 12cadb5 删除了 tasks/docs/scripts 中 D 流无关文件;
  这些删除**不得传播到 main**(main 是总编排,保留全量)。合并前 revert 12cadb5 或合并后
  `git checkout main -- tasks docs scripts`。(F/feat/vv 的 3454985、C/feat/fields 的 934dbd1 同理:
  各 worktree 内的 tasks/ 清理是其本地视图,勿带入 main。)

## GPU 仲裁
- 主实例 pro-7810da586e4d(4090D)。用前 `python scripts/autodl_power.py status pro-7810da586e4d`;
  被占用则 `create` 第二实例(用完 `release`);长跑一律 nohup 脱挂+日志落盘+完成即关机。

## 流状态板

> 各流 session 收工时更新自己那行。A 流 review 后可追加批注。

| 流 | 当前任务 | 阻塞项 | 分支 | 最近更新 |
|----|---------|--------|------|---------|
| A | 液桥已合(f1eda25);D GPU 回归启动→**FAULT**(particle_mbd.py:114 SEGFAULT,已转 D);E G-review 已转 C(G-2/G-4 整改建议) | 无 | main | 06-11 |
| B | **P2 团簇模板第二轮就绪**(60dbae8 + 95876c8,191/1),等 A 在 D 合并后合此轮 | 无 | feat/particle | 06-11 |
| C | rung#2 单球沉降 T0-13 五测全绿(a37539d,169/169);E G-review 给出 G-2/G-4 fix 建议(15 行,rung#3 前合);下一步 rung#3 Ergun | 无 | feat/fields | 06-11 |
| D | feat/mbd @ a424b2d 测试硬化全闭环(160/1 CPU);**GPU 回归 FAULT**(particle_mbd.py:114 wp.launch SEGFAULT)。合并 blocker | **⛔ GPU SEGFAULT 待修** | feat/mbd | 06-11 |
| E | **G-review C 曳力 kernel 已完成**(2 过/2 不过/1 N.A.,详 SESSION_C status)。等 D M0.3 触发下一轮 | 无 | feat/diff | 06-11 |
| F | V&V registry 扩到 56 cases(EDEM/Rocky/Zenodo 新增 10);报告生成器已验收(e428ede,7c66c39) | 等 Rui 案例 | feat/vv | 06-11 |

## 共享约定(全流强制)
- Clean-room:实现自公开文献;旧代码只经知识级/算法级(登记)通道(DECISIONS D0b);
- 案例数据不进 git;npz 直传实例;
- 决策默认先行(可逆)+ DECISIONS.md 留痕;不可逆 ⛔ 等 Rui;
- 性能对比四前提:同 dt/同物理/同卡型/同工况;
- 无静默截断:任何丢弃/降级/跳过必须打印或入报告(ISSUES I-3 的教训);
- **三个技术护城河**:可微(Warp autodiff)、多场耦合(coupling/ 一等公民)、CPU/GPU 同源 kernel。架构决策优先保护这三点。

## 可微护城河编码守则(新 kernel 强制 review 项,A 流 2026-06-11 升格)

> 依据:E 流 docs/diff_feasibility.md(feat/diff)。PoC-1/PoC-2 两轮实证(G-4 已二次确认:
> Hertz 力连续 ⇒ 梯度符号正确;LSD 跳变 ⇒ 符号反转)。下列为**前向几乎零成本、却决定
> diff 模式能否成立**的写法,任何流新增 force/state kernel **合并 review 必查**;违反须文档化豁免。

- **G-1 主循环零 host readback**:loss/状态更新不得在主循环内 `.numpy()` 回读(性能+可微双要求)。
- **G-3 读旧写新**:更新跨步状态的 kernel 倾向双缓冲,不原地 read-modify-write 同一数组(E-1/E-2)。
- **G-4 力对状态连续**:新力模型要么保证力对状态 C0 连续(投影式写法),要么**显式标注**为不连续
  (标定时需平滑化)。判据有实证(G-4 二次确认)。
- **G-4 推论 — 反向数值稳定 ≠ 前向 C¹**(E 流 2026-06-11 review C 曳力 kernel 时新增):
  函数物理上 C¹ 不代表 reverse-mode autodiff 数值稳定。逐项链式可能产生 `inf*0=NaN`,极限消去不会发生。
  双例:**√δ**(PoC-2 接触起止,d(√δ)/dδ=1/(2√δ)→∞ at δ=0);
  **|u|^0.687**(C 曳力 a37539d,d(|u|^0.687)/d|u|=0.687·|u|^(-0.313)→∞ at |u|=0)。
  整改 = 平滑地板(DELTA_FLOOR / SPEED_FLOOR ~ 1e-9),前向 < 1 ulp,反向不爆。
- **G-6 乘法等价、忌除法重构**:切向/滚阻等"由力反解位移"处用乘法等价形式,**不用 `−ft/kt` 除法重构**——
  分离接触瞬间伴随爆炸(E-12,实测梯度 −80 vs 真值 +0.96)。
- (diff 模式专项,建该模式时再查:G-2 可标定参数存 wp.array;G-5 dtype 参数化 fp64 选项;
  G-7 √δ 起止 1e-3·R 地板;G-8 tBPTT 窗口选梯度正确性——窗口是正确性选择器非省内存技巧。)
