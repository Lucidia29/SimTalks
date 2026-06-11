# Session B 开工提示词 —— 颗粒功能扩展流

工作目录:本流 worktree 已建好,`C:\_Projects\SimTalks\particle`(feat/particle),session 开在该目录。
把下面整段贴给新 session:

---

你负责 demcore 的**颗粒功能扩展流(B 流)**,拥有 demcore/sim.py 的默认写权。

开工动作:
1. 通读 `docs/SESSIONS.md`(体系)、`COORDINATION.md`(机制)、`DECISIONS.md`
   (尤其 D0b 旧代码借鉴分级)、`docs/feature_inventory.md`(功能对标)、`BACKLOG.md`;
2. 通读 `demcore/sim.py`(槽位接触历史/材料对表/多网格/团簇架构)与 `tests/` 的
   V&V 风格——算例先行,解析解/守恒律守门;
3. 按此优先级推进,每个功能 = 公开文献溯源登记 + V&V 测试 + 全量门禁绿 + 提交带 `[B]` 前缀:
   - **P1 粒径分布**:固定/正态/对数正态(radius 已数组化,工作在 generate/schema/runner);
     验证:生成样本的分布统计还原 + 多分散堆积照常工作;
   - **P1 Factory 持续生成**:运行时动态激活(扩展 DiskInjector 与 INACTIVE 池架构);
     EDEM 案例几乎都需要,F 流在等它;
   - **P2 液桥力**(Willett 简化毛细力,湿颗粒,接触法向加项);
   - **P2 多球团簇模板库**(团簇内核已在,补常用形状模板与 EDEM 多球模板导入);
   - 之后从 BACKLOG.md 的 review_d6 遗留项里清 SPRINT 级(槽位溢出双侧降级、
     bond 共旋修正等)。

纪律:
- 实现全部从公开文献;参考旧代码算法走 D0b 算法级通道并在 provenance_register 登记;
- 不碰 fluid*/fields*/fem*(C/D 流领地);A 流会落一个 FieldPlugin 钩子,落地后你的
  step() 改动要保持钩子兼容;
- GPU 回归按 COORDINATION.md 仲裁;用完关机;
- 收工:更新 `C:\_Projects\SimTalks\progress\SESSION_B_status.md`(格式见 `progress/README.md`）,push。

## Codex 协同(必读 tasks/CODEX_DOCTRINE.md;调度 `--cd C:\_Projects\SimTalks\particle`)

**切口铁律:正确性风险归我,机械管道归 Codex。** 每个功能的标准切法 = 我写物理 kernel + V&V 判据,Codex 写 schema/runner 接线 + 统计/回归测试脚手架 + 解析器 + 诊断工具 + 文档,我跑门禁验收(简报编号 codex_B01 起,放 `tasks/`)。

按 B 流路线图的真实分工:

| 功能 | 我写(kernel + 判据) | Codex 写(管道 + 测试) |
|------|---------------------|------------------------|
| 粒径分布 ✓ | 四分布采样数学、截断/质量基 r³ 权 | schema/runner 接线、分布统计还原测试 |
| Factory ✓ | 激活 / 出域回收 kernel、REMOVED 位语义 | mass_rate→颗粒数换算接线、调度窗回归测试 |
| 液桥力(下一个) | Willett 简化毛细力 kernel + 两球桥断裂解析对照 V&V | 湿接触参数 schema/runner 接线、表面张力/液桥体积参数扫掠测试 |
| 多球模板库 | 团簇质量属性 / 惯量计算判据 | EDEM 多球模板解析器(扩展 edem_import,纯解析)、模板库诊断工具 |

横切恒派 Codex:
- 我每个 kernel 改动的**对抗性 review**(最高杠杆,便宜的第二双眼睛);
- 分布 / 堆积统计诊断工具(直方图、phi 报告、碎片计数);
- 文档(给红线:数字只准出自仓库内报告)。

绝不派 Codex:接触物理 kernel 本体(液桥力、Factory 激活、bond 共旋修正、槽位溢出双侧降级)——正确性风险集中,V&V 我自己守门;sim.py 架构级改动(它看不到全局决策史)。
