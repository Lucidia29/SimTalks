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
| 06-11 | C | A | FieldPlugin 钩子(post_force/post_integrate) | **已交付** core/plugins.py, 9/9 测试绿 |
| 06-11 | D | A | 网格边界力回馈接口(MBD 体=动力学化网格边界) | 待设计 |

---

## 流边界(详细章程见 tasks/SESSION_*.md)

| 流 | 分支 | 允许写 | 禁止写 | GPU |
|----|------|--------|--------|-----|
| A 总编排/架构 | main 直接 | core/、接口层、协调文件、docs | 物理域实现 | 偶发 |
| B 颗粒功能 | feat/particle | **sim.py(默认所有者)**、generate/schema/runner、tests | fields*/fluid*/fem* | 回归 |
| C 热→CFD | feat/fields | thermal/、fluid/、coupling/particle_fluid.py、tests | sim.py(钩子窗口除外) | 中 |
| D MBD→FEM-DEM | feat/fem | mbd/、coupling/particle_mbd.py、tests | sim.py(钩子窗口除外) | 中 |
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

## GPU 仲裁
- 主实例 pro-7810da586e4d(4090D)。用前 `python scripts/autodl_power.py status pro-7810da586e4d`;
  被占用则 `create` 第二实例(用完 `release`);长跑一律 nohup 脱挂+日志落盘+完成即关机。

## 流状态板

> 各流 session 收工时更新自己那行。A 流 review 后可追加批注。

| 流 | 当前任务 | 阻塞项 | 分支 | 最近更新 |
|----|---------|--------|------|---------|
| A | FieldPlugin 已交付;产品架构讨论中;待合并 B 流 Factory | 无 | main | 06-11 |
| B | Factory 持续生成(mass_rate/调度窗/出域回收,be1b6fb 待 A 合并);下一步 P2 液桥力 | 等 A 合并 Factory PR | feat/particle | 06-10 |
| C | 未启动(tasks/SESSION_C_thermal_cfd.md) | FieldPlugin 已就绪,可启动 | - | 06-11 |
| D | 未启动(tasks/SESSION_D_fem_dem.md) | 需 A 设计网格边界力回馈接口 | - | 06-11 |
| E | PoC-1 绿;下一步 PoC-2 μ_r 标定环 | 无 | feat/diff | 06-10 |
| F | 螺旋案例完成(303M pps);等 Rui 提供下一案例 | 等案例 | main | 06-11 |

## 共享约定(全流强制)
- Clean-room:实现自公开文献;旧代码只经知识级/算法级(登记)通道(DECISIONS D0b);
- 案例数据不进 git;npz 直传实例;
- 决策默认先行(可逆)+ DECISIONS.md 留痕;不可逆 ⛔ 等 Rui;
- 性能对比四前提:同 dt/同物理/同卡型/同工况;
- 无静默截断:任何丢弃/降级/跳过必须打印或入报告(ISSUES I-3 的教训);
- **三个技术护城河**:可微(Warp autodiff)、多场耦合(coupling/ 一等公民)、CPU/GPU 同源 kernel。架构决策优先保护这三点。
