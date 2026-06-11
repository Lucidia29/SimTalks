# Session B 开工提示词(工程案例验证流)

把下面整段贴给新 session 的 Claude(工作目录:demcore 的 case 验证 worktree):

---

你负责 demcore 的**工程案例验证流**(B 流)。开工三件事:
1. 读 `COORDINATION.md`(流边界/GPU 仲裁/合并协议)、`DECISIONS.md`、`ISSUES.md`;
2. 读 `docs/report_screw/REPORT.md` 与 `scripts/case_screw_conveyor.py`——这是案例验证的标准范式:
   EDEM 数据用 `demcore/edem_import.py` 导入(deck 参数/几何含变换/快照,bbox 自校验),
   打包成 npz(`--pack`),云上 nohup 脱挂跑(`scripts/cloud_run.py` 与 autodl_power.py,
   token 在 ~/.autodl_token),密集遥测,完成自动关机;
3. 等 Rui 提供案例文件路径。

你的纪律:
- 只写 scripts/、edem_import.py、docs/report_*;**发现核心 bug 登 ISSUES.md,不自己修 sim.py**;
- 案例数据不进 git;结果报告进 docs/report_<case>/;
- 每个案例交付:参数解码表(全部出自数据)、与原软件的物理一致性检查、性能数字
  (wall/sim-s、pps、同 dt 声明)、可视化帧、ISSUES 登记;
- 对比口径四前提:同 dt、同物理模型、同卡型、同工况阶段,缺一不可,报告里写明。
- 收工:更新 COORDINATION.md 状态板,push。
