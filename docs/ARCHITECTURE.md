# 平台架构(多物理 · 耦合 · AgentFactory 基座)

![平台架构](architecture.svg)

> 状态:2026-06-11 与 Rui 确认的目标架构。当前代码是其 particles 子集的扁平形态;
> 迁移计划见文末。北极星见 docs/SESSIONS.md(AgentFactory 愿景)。

## 三个架构判断(定调)

1. **单仓库、单 Python 包,物理域=子包**。不开新仓库:产品是耦合平台,耦合代码必须
   与两侧物理域原子化共同演进(一次提交/一个门禁/一个版本);端到端可微要求所有域
   在同一 Warp 计算图与内存空间。多 session 并行靠 worktree+分支,与仓库数量无关。
2. **耦合是一等公民**:物理域包互不 import,数据交换只经 `coupling/` 的显式算子。
   这是对"耦合代码涂抹在两侧求解器里"这一行业通病的预防。
3. **网格边界 = DEM 与一切固体类物理的统一耦合接口**:FEM/MBD 对颗粒而言都是
   "会动的表面"——顶点驱动(下行)与接触力回馈(上行)复用现有多网格边界机制。
   流体是唯一异构耦合(P2G/G2P 场交换)。

## 目标包结构

```
simtalks/                      # 单 pip 包(品牌名后定,一次性改名)
├── core/                     # L0 共享基底
│   ├── plugins.py            #   FieldPlugin:场注册表 + step 钩子(A 流)
│   ├── domain.py             #   域与边界语义:墙 / 开放(删除) / 周期
│   ├── scheduler.py          #   时间编排总线:各域报 dt,subcycling 编排
│   └── (确定性/可微为横切属性,不是模块)
├── particles/                # DEM:接触·bond·团簇·生成     [B 流] ✅
├── fluid/                    # CFD:笛卡尔 FVM·显式投影·GMG  [C 流] 🔨
├── thermal/                  # 热场(FieldPlugin 第一个样板) [C 流] 🔨
├── mbd/                      # 刚体+约束+驱动               [D 流 M0] 🔨
├── solid/                    # 显式 FEM(Tet4 起步)         [D 流 M1+] ⏳
├── coupling/                 # 耦合算子(一等公民)
│   ├── particle_fluid.py     #   P2G/G2P·空隙率·曳力半隐式   [C 流]
│   ├── particle_mbd.py       #   MBD 体=动力学化网格边界      [D 流]
│   ├── particle_solid.py     #   FEM 表面=可变形网格边界      [D 流]
│   └── fluid_solid.py        #   远期 FSI                    ⏳
├── scene/                    # 统一 Scene schema + 多域 runner
├── io/                       # h5io·meshio·viz·外部导入器(EDEM…)
└── server/                   # MCP 工具面 + (将来)智能体评测
```

## 耦合的三个机制

**① 时间编排(core/scheduler)**——各域时标天然错位(DEM ~1e-6s,CFD ~1e-4s,
MBD/FEM 显式居中),主循环为 subcycling:

```
for CFD 宏步:
    fluid.step(dt_f)
    G2P:流体速度/压力梯度 → 颗粒曳力
    for i in N 子步:
        particles.step(dt_p)      # 必要时 MBD/FEM 以自身节奏穿插
    P2G:空隙率 ε、动量反作用 → 流体源项(半隐式,Patankar)
    mbd/solid.step(各自 dt)
    边界同步:MBD/FEM 表面位移 → 网格边界顶点;接触力 → 节点/体
```

**② 显式交换算子(coupling/)**——每个耦合对一个模块,只做三件事:
读两侧状态、计算交换量、写回。禁止藏物理模型(曳力闭合是 particle_fluid 的
"模型参数",将来是 E 流可微标定的对象)。

**③ 统一 Scene**——一个 JSON 声明所有域+耦合,runner 由单域执行器升级为
多域编排器;MCP/智能体面不感知域的增加。

## 所有权与纪律(对接六 session 体系)

- 物理域子包归属各流(图示);**X-与-颗粒的耦合算子归 X 流**,接口改动 A 流评审;
- 物理域之间禁止 import;违者门禁加 lint 拦截(待 A 流落);
- 每个子包带自己的 V&V(tests/ 按子包分目录),全量门禁仍是合并闸门;
- E 流(可微)不是域:它是 core 的横切属性,产出对所有包的编码守则。

## 迁移计划(尊重"硬核前置"原则)

| 阶段 | 内容 | 时机 |
|------|------|------|
| P0 | `core/plugins.py`(FieldPlugin)+ `coupling/` 目录以新模块生长;sim.py 不动 | 窗口期内(A 流) |
| P1 | C/D 流的 fluid/ thermal/ mbd/ 直接按目标结构落新子包 | 窗口期内 |
| P2 | sim.py 拆分为 particles/ 子包(纯机械重构,门禁守护) | 6/22 后 |
| P3 | 品牌定名 + 包改名(一次性 sed) | 随产品节奏 |

理由:拆 sim.py 是低模型需求的机械活,不配消耗 Fable 窗口;而 C/D 是绿地,
从第一天就按目标结构写,零迁移成本。
