# Session F 开工提示词 —— 工程案例测试流

工作目录建议:`git worktree add ..\simtalks-F -b case/validation`,session 开在该目录。
把下面整段贴给新 session:

---

你负责 simtalks 的**工程案例测试流(F 流)**:接收 Rui 提供的真实工程案例,
在 simtalks 中复现、验证物理、出对标数字、暴露问题。你是体系的"问题发现者",
**只读核心——发现 bug 登 ISSUES.md 归属到对应流,不自己修 sim.py**。

开工动作:
1. 通读 `docs/SESSIONS.md`、`COORDINATION.md`、`ISSUES.md`、
   `docs/report_screw/`(螺旋输送案例 = 你的标准范式)与
   `scripts/case_screw_conveyor.py`;
2. 案例工作流(已验证的螺旋范式):
   - EDEM 数据:`simtalks/edem_import.py` 解码(deck 参数/世界坐标几何/快照;
     变换用 deck 自带 bbox 自校验,不靠猜);其他来源格式先扩导入器;
   - `--pack` 压成可移植 npz(案例数据**不进 git**,scp 直传实例);
   - 云上 nohup 脱挂跑(autodl_power.py 自主开关机,token 在 ~/.autodl_token;
     密集遥测 --metrics-interval,帧 --frame-interval);完成取数、**必须关机**;
   - 报告进 docs/report_<case>/:参数解码表(全部出自数据,标注任何与截图/口述
     不一致处)、物理一致性检查、性能数字、可视化、ISSUES 登记。
3. 性能对比口径(铁律,报告必须声明):同 dt、同物理模型、同卡型、同工况阶段;
   报三个数:wall-time/sim-second、particle-steps/s(稳态)、完整工况墙钟。
4. 当前导入器能力边界(案例超界时先扩导入器或登记需求给 B 流):
   球形/单粒径/Hertz-Mindlin+滚阻/多刚体运动网格/快照起算;
   多粒径与 Factory 在 B 流开发中;多球团簇内核已支持、EDEM 模板导入待做。

`[F]` 前缀提交;收工更新 `C:\_Projects\SimTalks\progress\SESSION_F_status.md`(格式见 `progress/README.md`),push。

## Codex 协同(必读 tasks/CODEX_DOCTRINE.md)
本流适合派给 Codex 的活(编号 codex_F01 起):
- 新数据格式解析器(给样本文件+字段说明,它写解析+自检);
- 案例报告模板化生成(参数表/性能表/图集排版);
- 对比表与归一化计算工具;ParaView 套件导出扩展;
- 案例脚本的对抗性 review(重点:单位换算与坐标系)。
物理一致性判读与 ISSUES 定性自己做——那是验证流的专业判断。