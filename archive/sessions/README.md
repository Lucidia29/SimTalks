# progress/ — 跨 Session 进度共享区

所有流的 status 文件集中存放于此目录，A 流统一监督。

## 协议

1. **每个 session 收工时必须更新** `SESSION_X_status.md`（X = A/B/C/D/E/F）
2. **完成里程碑节点时**：在"已完成"区追加条目，附 commit hash 或关键数字
3. **遇到阻塞时**：在"阻塞项"写 `blocked:` + 需要谁提供什么
4. **给 A 流的问题**：写在末尾，A 流会直接在文件下方回复或写到对应接口文件
5. A 流定期巡检所有 status 文件，汇总到 COORDINATION.md 流状态板

## 文件格式（必须遵守）

```markdown
# Session X Status — 简短描述
updated: YYYY-MM-DD

## 当前任务
(一句话)

## 已完成
- (条目 + commit hash / 关键数字)

## 阻塞项
- blocked: (需要谁提供什么)
- (无阻塞则写"无")

## 下一步
(收工后下次该做什么)

## 给 A 流的问题
(技术问题，A 流会回复)
```

## 路径

```
C:\_Projects\SimTalks\progress\SESSION_X_status.md
```

各流开工提示词已包含此路径。
