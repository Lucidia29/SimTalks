# 多流并行协调板(repo 即共享大脑)

> 多个 Claude session 并行工作时,本文件是唯一的跨流状态源。
> 每个 session 开工先读此文件 + DECISIONS.md + ISSUES.md;收工前更新本板。

## 流定义与边界

| 流 | 分支前缀 | 允许写 | 禁止写 | GPU 使用 |
|----|---------|--------|--------|---------|
| A 多物理/耦合 | `feat/fluid-*` | demcore/fluid*.py, demcore/fields*.py, tests/, docs/ | sim.py(耦合钩子期除外,需在本板登记) | 偶发 |
| B 案例验证 | `case/*` | scripts/, demcore/edem_import.py, docs/report_*, ISSUES.md | demcore/ 其余(发现 bug 登 ISSUES,不自己修核心) | 大户 |
| C 颗粒功能 | `feat/particle-*` | demcore/sim.py, generate.py, schema/runner, tests/ | fluid*.py | 回归用 |

## 合并协议
1. 流内小步提交;合入 main 前:全量门禁绿(`pytest tests -q`)+ provenance 登记(若引入新算法)。
2. **一次只合一个流**;合并者负责解决与 main 的冲突并复跑门禁。
3. sim.py 的修改:C 流默认所有权;A 流要加耦合钩子时,先在下表登记窗口,错峰进行。

## sim.py 写窗口登记
| 日期 | 流 | 改动范围 | 状态 |
|------|----|---------|------|
| (空) | | | |

## GPU 仲裁
- 默认实例:pro-7810da586e4d(4090D)。用前先 `python scripts/autodl_power.py status pro-7810da586e4d`,
  若他流占用(running 且非自己任务),用 `create` 开第二实例,用完 `release`。
- 长跑一律 nohup 脱挂 + 日志落盘(参照 scripts/case_screw_conveyor.py 的运行方式),完成即关机。

## 流状态板
| 流 | 当前任务 | 分支 | 最近更新 |
|----|---------|------|---------|
| A | CFD 最小核设计(笛卡尔 FVM + 显式投影 + GMG)讨论中 | - | 2026-06-11 |
| B | 螺旋输送案例完成(303M pps, 41min/10s);等待下一个工程案例 | main | 2026-06-11 |
| C | 多球团簇已入库;候选:粒径分布/factory/液桥/热传导 | main | 2026-06-11 |

## 共享约定(全流强制)
- Clean-room 纪律不变:实现自公开文献,旧代码只经"知识级/算法级(登记)"通道(DECISIONS D0b)。
- 案例数据(客户/工作语境来源)不进 git;打包 npz 走实例直传。
- 决策默认先行制:可逆决策按各流判断先行 + DECISIONS.md 留痕;不可逆(⛔)等 Rui。
- 每个流收工:更新本板状态行 + push。
