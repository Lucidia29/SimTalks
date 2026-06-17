# Codex 任务简报模板

每个简报必须自包含（Codex 没有本对话的上下文）。

```
# 任务编号: codex_NNN_短名
## 目标
一句话说清交付物。
## 上下文
为什么做这件事;相关文件路径。
## 交付物
精确的文件路径 + 内容要求。
## 红线
不可触碰的约束(法律/架构/范围)。
## 验收标准
可机械检查的判据(测试命令/文件结构/字数等)。
## 完成动作
写完后在文件末尾追加一行: <!-- codex_NNN done -->
```

调度方式（Claude 执行；模型设定 Rui 2026-06-10 确认：gpt-5.5 + xhigh）：
`--cd` 指向本流 worktree 根的绝对路径（路径表见 tasks/CODEX_DOCTRINE.md；B 流 = `C:\_Projects\SimTalks\particle`）。
```
cmd /c "codex exec --cd C:\_Projects\SimTalks\particle --skip-git-repo-check -s workspace-write -m gpt-5.5 -c model_reasoning_effort=\"xhigh\" \"阅读并严格执行 tasks\codex_Bnn_xxx.md 中的任务简报\" < NUL"
```
注意：必须经 cmd 的 `< NUL` 关闭 stdin，否则 codex 在后台等待输入挂起。
