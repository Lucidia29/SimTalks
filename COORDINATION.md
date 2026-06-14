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
| 06-11 | C | A | feat/fields rebase 到 main 授权(拿 FieldPlugin+Factory) | **已授权(A)**:Factory 已合(16da34a),现在 rebase 时机正好;API 见 core/plugins.py docstring,用例见 simtalks/sim.py attach_plugin |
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
| F 案例测试 | case/* | scripts/、edem_import、docs/report_*、ISSUES.md | simtalks/ 其余(bug 登 ISSUES 不自修) | **大户** |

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
| 06-11 | A | Coupler 钩点 + mesh 反作用 staging(§6 写窗口) | **✅ 已完成**(55d3a79) |
| 06-11 | D | mesh 接触 kernel 内反作用 wrench 回收(力回馈接口) | **✅ A 已落地**(55d3a79):compute_forces +3 参(couple_on/mw_force/mw_point) + mesh 分支 staging 2 写 + 槽满计数;prune_slots 活槽清零;register_coupler + driven-mask(显式,规定运动冲突响亮拒绝);core/couplers.py Coupler ABC(设备护栏入 base) + MeshReactionProbe 参考消费者(定序 gather,T0-16 合规)。静载锚点 V&V:反力=-mg rel 5e-5,力矩=(cp-piv)×F rel 5e-5,位级确定性双跑钉死。D 可开 M0.3 机械实现 |
| 06-11 | **B** | **contact_response/compute_forces 加 MODEL_HERTZ_MD=2 切向分支**(完整 Mindlin-Deresiewicz 部分滑移,Thornton-Randall 1988) | **🔨 进行中**(A 已拍板 hertz_md 枚举方案):新 MD per-slot 状态(转折点记忆)惰性分配 + checkpoint fmt5→fmt6;默认 linear/hertz 路径字节不变;乘法等价守 G-6。当前无其他流占 sim.py,B 独占此窗口。提交后 E G-review + A 独立 review + 云 GPU 回归 |

## 合并待办提醒(A 流)
- ✅ **B 流液桥合并完成(f1eda25,门禁 187/1)**。
- ✅ **D 流 MBD M0 合并完成(228f1b9,CUDA 212/1)**。CPU 211/1 + 云端 GPU gate 绿
  (吞吐 487M/291M pps on 4090D);D 修复 025f63f(强制 mbd.device==sim.device)
  + 测试硬化 a424b2d 全部合入。Recipe 全过:037a6f5 删除已恢复、provenance #20-23
  追加、STL 行尾未传播。
- ✅ **B 流团簇模板合并完成(fd2af39,门禁 229/1)** + **B 流 bond 共旋合并(4495cec,232/1)**。
  60dbae8 + 95876c8 + f647d37 + dcdaade 四笔全部合入。
- ✅ **D 流 M0.3 双向 MBD 合并(995eef3,本地 288/1 + CUDA 288/1)** — MVP 双向 MBD 闭环。
- ✅ **B 流 hertz_md + energy 合并(0fe6666,本地 310/1)** — 接触模型完备(修 T0-4)+ 能量审计完整。
  ⚠️ **云 GPU 验证 defer**:AutoDL API 连续 3 次 SSL 抖动 power-on timeout(健康失败,自动关机不烧钱);
  hertz_md 是同源 contact_response kernel(无跨设备/无原子/per-slot 读旧写新),GPU 风险低,
  **API 稳定后补跑 hertz_md GPU 确认**(post-merge confirmation,别忘)。
- **待合:C 流化床 ③a/③b(6b9c681+6775921,Umf 6.69 vs 6.44 mm/s)** — MVP 最后一块。
  等 C 移动颗粒全双向(T0-17,worktree 开发中)收口,流化床 + 双向**一起合**(A review + E G-review
  两相 kernel rung#4:G-6 voidage (1-ε) 除数预警 + G-4)。
- **永久 recipe**:各流 worktree 内 tasks/docs/scripts 清理性删除**不传播 main**
  (`git checkout main -- tasks docs scripts` 合并后兜底)。

## GPU 仲裁
- 主实例 pro-7810da586e4d(4090D)。用前 `python scripts/autodl_power.py status pro-7810da586e4d`;
  被占用则 `create` 第二实例(用完 `release`);长跑一律 nohup 脱挂+日志落盘+完成即关机。
- **cloud_run 用法(2026-06-11 教训,血泪)**:
  - **单 cloud_run,绝不并发** — 两个 cloud_run race 操作同一实例,一个的 finally `power_off`
    会关掉另一个刚 `power_on` 的 live run(实测一次卡 1h47m + race 互关)。启动前确认无其他 cloud_run。
  - **不用 `| Out-String`** — PowerShell cmdlet 缓冲全部输出到进程退出才写,运行中看不到进度、
    异常时丢日志。直接 `python -u scripts\cloud_run.py ...`(log flush 实时写文件)。
  - **`--timeout 1800`**(默认):gate hang 不烧实例,超时 abort + finally 关机。
    **`--ref <branch>`**:跑 premerge 分支不切换工作树(不干扰本地门禁)。
  - **AutoDL API 偶发抖动**(SSL EOF / RemoteDisconnected):`wait_status` 已加重试;若 API 持续不稳,
    power-on 在 300s 内拿不到 running 会自动 timeout 关机(健康失败,不烧钱)。重试或等 API 恢复。
  - **SSH 抖根因(2026-06-12 Rui 定位)**:cloud_run 自动 `power_on` 撞实例开机初始化的不稳窗口
    导致 SSL/SSH 抖。**正确做法:Rui 手动开机 + 等稳 → cloud_run `--host <host> --port <port>`
    直连(跳过 power_on/status/snapshot 全部 API,`--host` 隐含不关机由 Rui 管)**。实测 nmb1/cqa1
    直连稳定跑通(GPU 验证 8/8)。`--host` + `deploy_key.py <host> <port> root <pwd>` 授权 key 一次即可。

## 流状态板

> 各流 session 收工时更新自己那行。A 流 review 后可追加批注。

| 流 | 当前任务 | 阻塞项 | 分支 | 最近更新 |
|----|---------|--------|------|---------|
| A | ✅ **🎉 MVP 多物理闭环完整**:D M0.3 + B hertz_md/energy + **C 流化床双向(128f517,GPU 8/8)** 全合 main;case4a 入 main(63efa47);cloud_run 直连加固。下一步:showcase 大图(case2/screw/terramech 云 GPU)+ B 云 GPU 补跑 | 无 | main | 06-12 |
| B | ✅ hertz_md + energy 全合 main(0fe6666)+ **云 GPU 补验绿(nmb1 cuda 13/13,defer 已清)**。核心完成、全 GPU 验证。**待命** | 无 | feat/particle | 06-12 |
| C | ✅ **流化床双向已合 main(128f517,MVP 完整,GPU cuda 8/8)**。**进行中**:案例 2 流化床 showcase 本地层(待提交① case2_fluidbed.py)→ A 用 nmb1 跑 presentable 大图 | 无 | feat/fields | 06-12 |
| D | ✅ M0.3 双向 MBD 已合 main(995eef3,CUDA 288/1)。**进行中**:案例 3 terramech 单轮 campaign 跑数中→回填图 | 无 | feat/mbd | 06-12 |
| E | ✅ PoC-1/2/3 全绿 + **案例 4a 可微标定 showcase 入 main(63efa47,自包含,4图+文档)**。**standby**:案例 4b 等 C INFO-1/2(已落)→可启 | 无 | feat/diff | 06-12 |
| F | ✅ T1-9 + T1-10/12 + **案例 1 螺旋 showcase CPU 层(760903b)**。**进行中**:300k 大图待云 GPU / T2 benchmark | 无 | feat/vv | 06-12 |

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
- **G-4 推论 — 反向数值稳定 ≠ 前向 C¹**(E 流 2026-06-11 review,**PoC-3 实测精化**):
  函数物理上 C¹ 不代表 reverse-mode autodiff 数值稳定。逐项链式可能产生 `inf*0=NaN`,极限消去不会发生。
  **但触发与否依赖 backend 的上游守卫**(E PoC-3 实测):
  - **裸标量分数次幂必爆**:`√δ`(PoC-2,d(√δ)/dδ→∞ at δ=0)直接对标量开方,伴随爆炸——**硬性必加地板**(DELTA_FLOOR ~1e-3·R)。
  - **经 `wp.length()` 的向量模不爆**:`|u|^0.687`(C 曳力)看似同型,但 warp 的 `length()` 在零向量处有守卫,从上游切断 inf 伴随链——PoC-3 实测**不爆**。
  - 结论:C 的 `SPEED_FLOOR`(33a3e3b)是**正确的防御性纵深**(移植到无此守卫的 AD 后端 / denormal 卫生 / 显式意图),但"必修否则 NaN"对 warp 偏悲观。
  - **守则**:新 kernel 凡有分数次幂/开方,查上游是否经 `length()` 类守卫;裸标量路径必加地板,向量模路径加地板为防御性纵深。详见 diff_feasibility.md §2.1 实测精化。
- **G-6 乘法等价、忌除法重构**:切向/滚阻等"由力反解位移"处用乘法等价形式,**不用 `−ft/kt` 除法重构**——
  分离接触瞬间伴随爆炸(E-12,实测梯度 −80 vs 真值 +0.96)。
- (diff 模式专项,建该模式时再查:G-2 可标定参数存 wp.array;G-5 dtype 参数化 fp64 选项;
  G-7 标定观测量定义在耗散相;G-8 tBPTT 窗口选梯度正确性;G-9 workspace 复用必须显式清 grad。
  **√δ / |u|^0.687 等"分数次幂地板"统一在 G-4 推论下,不另设 G 号**——
  编号真相源:diff_feasibility.md §3。)

> **编号校正 06-11**(E 流提醒,无静默截断):此前 A 误将"√δ 地板""tBPTT 窗口"分别写作 G-7/G-8,
> 与 diff_feasibility.md §3 不一致。已订正:diff_feasibility.md §3 是编号真相源;
> COORDINATION 复述时如有矛盾以 diff_feasibility.md 为准。
