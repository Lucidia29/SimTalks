# 多流并行协调板(repo 即共享大脑)

> 体系总纲与进度见 docs/SESSIONS.md;本文件管运行机制。
> 每个 session 开工先读:SESSIONS.md → 本文件 → DECISIONS.md → ISSUES.md;收工更新状态板。

## 流边界(详细章程见 tasks/SESSION_*.md)

| 流 | 分支 | 允许写 | 禁止写 | GPU |
|----|------|--------|--------|-----|
| A 总编排/架构 | main 直接 | 接口层(FieldPlugin)、协调文件、docs | - | 偶发 |
| B 颗粒功能 | feat/particle | **sim.py(默认所有者)**、generate/schema/runner、tests | fields*/fluid*/fem* | 回归 |
| C 热→CFD | feat/fields | fields*.py、fluid*.py、tests | sim.py(钩子窗口除外) | 中 |
| D FEM-DEM | feat/fem | fem*.py、tests | sim.py(钩子窗口除外) | 中 |
| E 可微 | feat/diff | experiments/diff/、docs/diff_* | 一切核心(PoC 验证后再谈) | 中 |
| F 案例测试 | case/* | scripts/、edem_import、docs/report_*、ISSUES.md | demcore/ 其余(bug 登 ISSUES 不自修) | **大户** |

## 合并协议
1. main 唯一真相;合并前全量门禁绿(pytest tests -q);**一次只合一个流**;
2. 提交信息带流前缀 `[B]`/`[C]`/...;
3. sim.py 写窗口:非 B 流要动 sim.py,先在下表登记,A 流仲裁错峰;
4. E 流工作在自建 tag 冻结点上。

## sim.py 写窗口登记
| 日期 | 流 | 改动范围 | 状态 |
|------|----|---------|------|
| (待 A 流) | A | FieldPlugin 钩子(post-force kernel 注册点) | 计划中 |

## GPU 仲裁
- 主实例 pro-7810da586e4d(4090D)。用前 `python scripts/autodl_power.py status pro-7810da586e4d`;
  被占用则 `create` 第二实例(用完 `release`);长跑一律 nohup 脱挂+日志落盘+完成即关机。

## 流状态板
| 流 | 当前任务 | 分支 | 最近更新 |
|----|---------|------|---------|
| A | 螺旋可视化补跑(云上);FieldPlugin 设计;与 Rui 谈产品架构 | main | 06-11 |
| B | P1 两硬核全绿:粒径分布(已被 A 合入 e1a6cd4)+ Factory 持续生成(mass_rate/调度窗/出域回收,be1b6fb 待 A 合并);门禁 142/142,两轮对抗 review 17 项已修;下一步 P2 液桥力 | feat/particle | 06-10 |
| C | 未启动(tasks/SESSION_C_thermal_cfd.md) | - | 06-11 |
| D | 未启动(tasks/SESSION_D_fem_dem.md) | - | 06-11 |
| E | PoC-1 绿(tape/FD/解析三方一致;LSD 事件跳变致梯度符号反的病理已量化,平滑斜坡修复已验证;天敌清单+B/C/D 守则草案见 demcore-E:docs/diff_feasibility.md);下一步 PoC-2 μ_r 标定环 | feat/diff(tag diff-base-20260610) | 06-10 |
| F | 螺旋案例完成(303M pps,41min/10s,稳态 1.82kg/s);等下一案例(tasks/SESSION_F_cases.md) | main | 06-11 |

## 共享约定(全流强制)
- Clean-room:实现自公开文献;旧代码只经知识级/算法级(登记)通道(DECISIONS D0b);
- 案例数据不进 git;npz 直传实例;
- 决策默认先行(可逆)+ DECISIONS.md 留痕;不可逆 ⛔ 等 Rui;
- 性能对比四前提:同 dt/同物理/同卡型/同工况;
- 无静默截断:任何丢弃/降级/跳过必须打印或入报告(ISSUES I-3 的教训)。
