# Codex 协同准则(全流通用)

每个 session 都配 Codex 作为第二劳动力。模型设定(Rui 确认):`gpt-5.5` + `xhigh`。

## 调度方式(后台派单,不阻塞主线)

各流在各自 git worktree 工作(2026-06-11 拆分后布局,**以 `git worktree list` 为准**):

| 流 | 分支 | worktree 绝对路径 |
|----|------|------------------|
| A 编排 | main | `C:\_Projects\SimTalks\main` |
| B 颗粒 | feat/particle | `C:\_Projects\SimTalks\particle` |
| C 热→CFD | feat/fields | `C:\_Projects\SimTalks\flow` |
| D MBD | feat/mbd | `C:\_Projects\SimTalks\mbd` |
| E 可微 | feat/diff | `C:\_Projects\SimTalks\diff` |
| F 案例/VV | feat/vv | `C:\_Projects\SimTalks\vv` |

`--cd` 必须给本流 worktree 根的**绝对路径**(下例为 B 流):
```
cmd /c "codex exec --cd C:\_Projects\SimTalks\particle --skip-git-repo-check -s workspace-write -m gpt-5.5 -c model_reasoning_effort=\"xhigh\" \"阅读并严格执行 tasks\codex_B01_xxx.md 中的任务简报。验收命令自己跑,迭代到绿。\" < NUL"
```
- 必须经 cmd 的 `< NUL` 关 stdin,否则后台挂起;
- `--cd` 给绝对路径,brief 路径可相对该 worktree(`tasks\codex_Bnn_xxx.md`);
- 简报文件放本流 worktree 的 `tasks/` 下,编号带流前缀防冲突:`codex_B01_xxx.md`、
  `codex_C01_xxx.md`…;格式按 `tasks/BRIEF_TEMPLATE.md`(目标/上下文/交付物/红线/
  验收标准/完成标记),简报必须自包含——Codex 没有你的对话上下文。

## 分工铁律(9 天实践验证)

**交接范式**(切口划在「正确性风险」与「机械管道」之间——风险归你,管道归它):
一个功能 = 物理 kernel + V&V 判据(**本流写**)→ schema/runner 接线 + 统计/回归测试脚手架 + 解析器 + 诊断工具 + 文档(**Codex 写**)→ 本流验收(跑门禁、抽查红线)。

**派给 Codex(它擅长且 review 成本低):**
- 按 spec 实现的独立模块(IO 层、schema 校验器、解析器)——h5io 就是它写的;
- 测试资产生成(STL/网格/数据集)+ 自检测试——mesh assets 是它写的;
- 后处理与诊断工具(统计、绘图、报告生成)——能量曲线工具是它写的;
- 文档(README/API/quickstart)——给它红线"数字只准出自仓库内报告";
- **对你 kernel 代码的对抗性 review**(便宜的第二双眼睛)。

**不派给 Codex:**
- 核心物理 kernel(正确性风险集中,review 成本吃掉收益)——你自己写,V&V 守门;
- 需要联网的任务(codex exec 沙箱无网络)——文献查证你自己用 WebSearch 做;
- 跨文件大重构(它看不到全局架构决策史)。

## 验收纪律
- Codex 交付**必须过你的验收**:跑它声称绿的命令、抽查红线(如禁改文件列表);
- 它诚实报"做不到"时(如 codex_002 拒绝编造文献数据)是好行为,转人工;
- 失败/超时:读输出尾部定位,改简报重派,不要原样重试。

## 并发礼仪
- Codex 用 Rui 的 ChatGPT Plus,有速率限制。五个流同时重度派单可能触顶:
  **每流同时只挂 1 个 codex 任务**;撞到限流(429/quota 报错)等 10 分钟重派,
  并在 COORDINATION.md 状态板备注,让其他流错峰。
- 登录失效(session terminated)→ 登 ISSUES 并提醒 Rui 跑一次 `codex login`(浏览器交互,只有他能做)。
