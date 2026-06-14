# 多 Session 体系总纲(关系、边界、进度)

> 本文件 + COORDINATION.md(运行机制)+ ISSUES.md(问题流转)+ DECISIONS.md(决策)
> 构成跨 session 的共享大脑。各 session 互相看不到对方的对话记忆,**以 repo 为准**。
> 最后更新:2026-06-11(Session A)

## 体系结构

```
            Session A(总编排 / 架构)── Rui 直接对话的主 session
            产品方向、架构决策、接口设计、合并仲裁、跨流协调
                              │
   ┌──────────┬──────────────┼──────────────┬──────────────┐
   ▼          ▼              ▼              ▼              ▼
Session B  Session C     Session D      Session E      Session F
颗粒功能    多物理场       多物理场        可微          案例测试
(sim.py    (热传导→CFD)  (结构FEM-DEM)  (autodiff     (只读核心,
 所有者)                                  标定)          喂真实案例)
```

## 各流章程与依赖

| 流 | 范围 | 写权 | 关键依赖 | 第一阶段目标 |
|----|------|------|---------|-------------|
| A | 架构/产品/编排 | 接口层(FieldPlugin 钩子)、协调文件 | - | **落地 FieldPlugin 扩展点**(见下),让 C/D/E 不再争 sim.py |
| B | 粒径分布→Factory→液桥→… | simtalks/sim.py、generate/schema/runner | - | 粒径分布 + Factory(案例验证已暴露的 gap) |
| C | 热传导→CFD-DEM | simtalks/fields*.py、fluid*.py(经 FieldPlugin) | A 的钩子 | 接触热传导 + T0-11/12 绿;再开 CFD 最小核(笛卡尔 FVM+显式投影+GMG,不可压) |
| D | 结构 FEM-DEM | simtalks/fem*.py(新模块) | 网格边界(已有)、A 的钩子 | 显式小应变 FEM 最小核;**耦合路径=FEM 表面作为可变形网格边界**(顶点由 FEM 驱动,接触力回馈节点)——复用现有网格接触,不另起炉灶 |
| E | 端到端可微 | experiments/diff/*(隔离区),验证后再谈核心钩子 | 冻结 tag 上工作 | PoC:wp.Tape 穿过短仿真段;目标算例:d(回弹)/d(kn) 解析对照 → 休止角反解 μ_r 微型标定环 |
| F | 工程案例验证 | scripts/、edem_import、docs/report_* | - | 接收 Rui 的真实案例;螺旋范式复制 |

**FieldPlugin 扩展点**(A 流下一个交付,所有多物理的地基):
per-particle/per-cell 场注册表 + step() 的 post-force 钩子(注册额外 kernel 串入主循环)。
落地后:热传导/静电/化学组分=「一个场+一个 kernel」,不改核心;CFD/FEM 经同一接口挂载。

## 合并秩序
1. main 唯一真相,合并前全量门禁绿(当前 100 项),一次合一个流;
2. sim.py:B 默认所有;其他流要动,先在 COORDINATION.md 写窗口表登记;
3. E 流在 git tag 冻结点上做 PoC,避免被 B 的内核演进反复破坏;
4. 提交信息带流前缀:`[B] size distribution: ...`。

## 当前进度快照(2026-06-11)

**已完成(全流共享的地基,门禁 100/100)**
- 球形 DEM 闭环:Hertz-Mindlin(no-slip)+滚阻+bond(BPM)+多球团簇;多刚体运动网格边界;
  注入/填充;checkpoint 位级 restart;HDF5 自有格式;声明式 Scene+MCP 六工具
- V&V:T0 解析全套 + T1 四件(休止角/RCP/Beverloo GREEN,柱坍塌分辨率研究中)+ 确定性位级
- T3 工业基线:EDEM 螺旋输送 300k 颗粒 10s=41.3min(303M pps,dt=4e-6,4090D),
  稳态输送率 1.82 kg/s;EDEM 导入器(deck/几何/快照,bbox 自校验)
- 基础设施:AutoDL 全自主(创建/开关机/部署/取数)、Codex 派单、对抗 review 工作流

**进行中**
- [A] 螺旋案例可视化补跑(云上,~42min);FieldPlugin 设计
- [B] P1 两硬核全绿(冲刺二 B 流目标达成):①粒径分布(psd.py 四分布+pack_poly+全接线,
  已被 A 合入 e1a6cd4);②Factory 持续生成(feat/particle be1b6fb:mass_rate/[start,end]
  调度窗/own-source 出域回收 REMOVED 位,解锁 F 流稳态输送案例),待 A 合并。
  门禁 142/142;两轮对抗 multi-agent review 17 项确认全修;下一步 P2 液桥力
- [F→Rui] 等下一个工程案例;EDEM/ZWDEM 同卡对标数字由 Rui 在本地机器出

**待启动**:C/D/E 各流第一阶段(开工提示词见 tasks/SESSION_*.md)

## 冲刺二(6/11–6/22,Fable 5 窗口期)——硬核前置原则

> 窗口期只做"强模型是瓶颈、产出可永久锁定"的事:难内核打到 V&V 绿 + 规格写死;
> 模式已确立的扩展(粒径分布之外的常规功能、工具、文档)留给窗口后的助手。
> 人的分工:Rui 的核心岗位 = 物理验收(每里程碑一页验收单,30 分钟/天)。

| 流 | 6/22 前必须绿(硬核) | 窗口后可做(模式已立) |
|----|---------------------|---------------------|
| C CFD | ①单相方腔 FVM+投影+GMG vs Ghia;②单球沉降终端速度(单向曳力耦合);③固定床压降 vs Ergun | 流化床 Umf、双向密相、湍流 |
| E 可微 | ①解析梯度对照绿;②μ_r 标定环收敛(=标定智能体种子);③可微性约束清单(对 B/C/D 的编码守则) | 标定智能体产品化、曳力闭合反解 |
| D MBD | M0:铰接+驱动刚体(摆周期/曲柄解析验证)+ 网格皮肤接触回馈 | 振动筛全案、FEM(M1 后置窗口外) |
| B 颗粒 | 粒径分布 + Factory(解锁 F 流案例);液桥(如有余力) | 模板库、SPRINT backlog 清理 |
| F 案例 | 随 Rui 供给;EDEM 多球模板导入 | 案例库扩张 |
| A 编排 | FieldPlugin 钩子(解锁 C/D);V&V 对外报告生成器;智能体定义格式 v0;每夜云端全门禁(cron) | L4 工厂平台 |

资源优先级(撞 token/GPU 限制时):C > E > A 钩子 > D > B > F。
MBD 提前为 D 流 M0 按默认先行执行(Rui 可否决);FEM 显式推迟到窗口后。
- 五个并行开发流的真实成本=合并带宽与 Rui 的决策带宽;若感到失速,优先砍 D/E 的并行度
  (D 工程量最大,E 受内核演进扰动最大),二者改为里程碑制;
- E 流是横切关注点:可微性最终要求主循环内零主机往返、损失函数可组合——其 PoC 结论
  会反过来约束 B/C 的写法,这是有意的设计反馈回路。
