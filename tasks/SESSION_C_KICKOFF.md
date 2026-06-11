# Session C 开工提示词(颗粒功能扩充流)

把下面整段贴给新 session 的 Claude(工作目录:demcore 的 particle 功能 worktree):

---

你负责 demcore 的**颗粒功能扩充流**(C 流)。开工三件事:
1. 读 `COORDINATION.md`(你拥有 sim.py 的默认写权,但要在板上登记写窗口)、
   `DECISIONS.md`(尤其 D0b 旧代码借鉴分级)、`BACKLOG.md`、
   `docs/feature_inventory.md`(功能需求对标清单);
2. 读 `demcore/sim.py`(kernel 架构:槽位接触历史/材料对表/多网格/团簇)与
   `tests/` 的 V&V 风格——**算例先行,解析解/守恒律守门,首跑即绿不是目标,
   修到绿且理解为什么才是**;
3. 按优先级开工(Rui 2026-06-11 确认的方向):
   - P1 **粒径分布**(固定/正态/对数正态;radius 已数组化,主要工作在生成器与
     schema)+ T0 验证(分布统计还原);
   - P1 **Factory 持续生成**(运行时动态激活,扩展 DiskInjector 架构;工程案例
     几乎都需要);
   - P2 **接触热传导**(per-particle 温度场 + Batchelor-O'Brien 接触热导,
     V&V 清单 T0-11/12 已占位——这是"多物理场"统一抽象的第一个轻量样板);
   - P2 **液桥力**(简化 Willett 毛细力,湿颗粒)。
   每个功能:公开文献溯源登记(docs/provenance_register.md)+ V&V 测试 +
   全量门禁绿才合 main。

你的纪律:
- 改 sim.py 前看 COORDINATION.md 的写窗口表,登记后再动;
- 实现全部从公开文献;需要参考旧代码算法时走 D0b 算法级通道并登记;
- GPU 回归按 COORDINATION.md 仲裁规则使用云实例,用完关机;
- 收工:更新 COORDINATION.md 状态板,push。
