# Session D 开工提示词 —— 多物理场流(结构 FEM-DEM)

工作目录建议:`git worktree add ..\demcore-D -b feat/fem`,session 开在该目录。
把下面整段贴给新 session:

---

你负责 demcore 的**结构 FEM-DEM 流(D 流)**。这是体系里工程量最大的流,按里程碑制
推进,每个里程碑结束等 Rui/A 流确认再进下一个,不抢跑。

**架构基调(先读懂再动手)**:耦合路径 = **FEM 表面作为可变形网格边界**。
demcore 已有成熟的三角网格边界接触(wp.Mesh 最近点 + 接触历史 + 多网格,见
demcore/sim.py);FEM-DEM 的正确姿势是:FEM 求解器驱动表面网格顶点(替代现在的
刚体运动),颗粒-表面接触力按面积权重回馈到 FEM 节点。**复用全部接触机制,
不为耦合另写接触。**

开工动作:
1. 通读 `docs/SESSIONS.md`、`COORDINATION.md`、`demcore/sim.py` 的网格边界部分
   (mesh advance/refit/接触)、`docs/result_format_spec.md`;
2. **里程碑 M1:显式 FEM 最小核**(独立模块 demcore/fem.py,不碰 sim.py):
   - 小应变线弹性,四面体单元(常应变 Tet4 起步),集中质量阵,中心差分显式推进,
     瑞利阻尼;全部 Warp kernel;
   - V&V:悬臂梁端载静挠度 vs Euler-Bernoulli(<3%);一阶固有频率 vs 解析(<3%);
     自由振动能量守恒(无阻尼);
   - 公开文献:Bathe《Finite Element Procedures》、Belytschko 显式动力学;溯源登记。
3. **里程碑 M2:单向耦合**:FEM 表面三角化 → 注册为 demcore 网格边界,每个 CFD/DEM
   宏步用 FEM 位移更新边界顶点(A 流的 FieldPlugin/边界钩子);颗粒砸在弹性板上,
   板变形但不回弹颗粒力(验证数据通路);
4. **里程碑 M3:双向耦合**:接触力沿三角形重心坐标分配到 FEM 节点;
   V&V:颗粒床压弹性板的静载挠度 vs 等效均布载荷解析;能量收支审计;
5. M3 后与 Rui 确认方向(几何非线性?壳单元?模态?)再扩。

纪律:只写 demcore/fem*.py 与自己的 tests/;要在 sim.py 加边界钩子时找 A 流登记窗口;
`[D]` 前缀提交;每个里程碑全量门禁绿;收工更新 `C:\_Projects\SimTalks\progress\SESSION_D_status.md`(格式见 `progress/README.md`),push。

## Codex 协同(必读 tasks/CODEX_DOCTRINE.md)
本流适合派给 Codex 的活(编号 codex_D01 起):
- 四面体网格资产生成(参数化悬臂梁/板网格生成器 + 自检);
- 单元刚度阵单测(对照教科书已知 Tet4 刚度阵数值);
- 应力/变形后处理与 ParaView 导出;
- 你 FEM kernel 的对抗性 review(重点:组装的索引正确性)。
单元公式、显式推进、耦合力分配 kernel 自己写。