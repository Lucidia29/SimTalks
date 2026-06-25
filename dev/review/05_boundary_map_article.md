# Review Packet ⑤ — 公众号"可微边界地图"草稿

> 自主 loop 产出（document profile），待 Rui 定稿。**结论：GATE GREEN（经 1 轮 repair）。** 分支 `auto/01-adjoint-into-pkg`。

## 交付物

`docs/articles/differentiable_boundary_map_draft.md` —— 约 2400 字中文**初稿**：
《可微标定的边界地图：在工程仿真里，"可微"到底在哪能用、在哪不能用》。
主轴：真正的 IP 不是"全可微"，而是一张诚实的 4 域能用/不能用边界地图（①fluidbed 最强 → ②fem → ③dem sign-only → ④mbd 最弱），并给出"为什么"的物理成因（平衡态可微 vs 长混沌不可微 / 光滑 vs 非光滑接触 / fp32 天花板）。

## loop 运行（document 红队模式）

| 阶段 | 谁 | 结果 |
|---|---|---|
| 起草 | Claude opus worker 子代理 | 2381 字 + 4 处 `Rui 定夺` 标记 |
| 红队验收 | **Codex（跨模型，read-only）** | **GATE RED**：3 个事实/口径 blocking（IP 查 PASS） |
| repair | orchestrator 按红队精确指正改 5 处 | — |
| 复检 | **Codex（跨模型）** | **GATE GREEN**：3 个原 blocking 全 RESOLVED，无新 blocking |

## Codex 红队抓到的（真问题，已修）

1. "4 域各自双盲对拍" 过头——④ 实为 sign-only 非 FD 双盲，且与文中自相矛盾 → 改为"各自独立验证、强度天差地别"。
2. ③④ 都归因"长混沌轨迹"——错，④ 是静态 IFT 的**病态**（rattler/floppy mode + marginal 平衡），非混沌 → 分开写。
3. 商用 CAE 段外延超出 PLATFORM §4 可支撑 → 收敛到 per-physics/手推/CFD-only/单域，删无源断言。

一篇讲"诚实分级"的文章，初稿自己有 3 处把强度说过头——这正是独立红队（而非自评）的价值。

## 人工校验/定稿清单（给 Rui）

这是**初稿**，gate 只保证"事实不越界、IP 合规、结构完整"，**语气与对外判断仍需你定**：
- [ ] 4 处 `<!-- Rui 定夺 -->`：标题 / 是否保留 family 英文代号 / 精确数字(2.36e-7…)是否钝化 / 要不要加"三合一"收尾
- [ ] 通读语气是否够"judgment-brand"、是否过/欠
- [ ] 对外发布前再确认一次披露尺度（Codex advisory：建议描述性域名 + 数量级表述）
- [ ] 这是草稿，**未做事实之外的润色**；定稿由你

## 注

- 草稿与 packet 叠在 ① 的分支 `auto/01-adjoint-into-pkg`（独立新文件，与 ① 代码改动不冲突）。
- 演示了 loop 的**第二种验证模式**（document 红队），与 ① 的 numerical 双盲互补——证明 loop 对日常/内容工作同样可用。
