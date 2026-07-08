# dev/ — 过程与工作产物(非框架主线)

这里收纳**中间的、临时的、分支性的、方法论相关的**东西,让仓库根目录只留框架主线
(`simtalks/` 包 + `docs/` + `tests/` + `examples/` + `validation/`)。本目录内容不是
框架代码,清理/归档时可独立处理。

| 子目录 | 内容 |
|---|---|
| `plans/` | 两模型对抗 loop 的计划产物 `MASTER_PLAN.md` / `CURRENT_PLAN.md`(历史归档,tracked) |
| `review/` | Codex 盲审 review packets(原 `review_packets/`,各 auto/* 分支的评审) |

## 关于 plans/ 与 loop 技能的约定

当前默认 loop 工作模式见 [`plans/LOOP_WORK_MODE.md`](plans/LOOP_WORK_MODE.md)。
默认 verifier 是 Antigravity 的 Gemini 3.1 Pro:`agy` 进入 Antigravity,
`/model` 选择 `gemini 3.1 pro`;非交互可用
`agy --model "gemini 3.1 pro" --print "<review prompt>"`。向外部模型发送
源码/私有上下文前必须有 Rui 明确批准;不能执行时要诚实记录为 blocked,不伪造审查。

`loop-plan` / `loop-execute` 全局技能**默认把 `MASTER_PLAN.md` / `CURRENT_PLAN.md` 写到仓库根**。
为保持根目录干净:

- 当前(已完成阶段的)计划已 `git mv` 到 `dev/plans/`,**保留在版本库**作历史。
- 根路径 `/MASTER_PLAN.md`、`/CURRENT_PLAN.md` 已加入 `.gitignore`:**下次跑 loop 时技能仍会在根生成新计划,但那是本地临时文件,不再进 git、不污染根的提交视图**。
- 一轮 loop 结束后,若想留存该轮计划,把根的两个文件 `git mv` 进 `dev/plans/`(或改名归档)即可。

> 即:根 = 主线 + 临时(gitignored);`dev/plans/` = 计划的可追溯归档。
