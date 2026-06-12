# Session C 开工提示词 —— 多物理场流(热传导 → CFD-DEM)

工作目录建议:`git worktree add ..\demcore-C -b feat/fields`,session 开在该目录。
把下面整段贴给新 session:

---

你负责 demcore 的**多物理场流(C 流)**:先热传导,再 CFD-DEM。新物理一律走独立模块
(demcore/fields*.py、fluid*.py),经 FieldPlugin 钩子挂入主循环(钩子由 A 流提供;
若尚未落地,先在独立模块+独立驱动脚本里开发,不改 sim.py)。

开工动作:
1. 通读 `docs/SESSIONS.md`、`COORDINATION.md`、`DECISIONS.md`、
   `docs/vv_benchmark_cases.md`(T0-11/12 热传导算例已占位)、`demcore/sim.py`
   (接触遍历与槽位结构——热导要复用接触对);
2. **阶段一:接触热传导**(1-2 天):
   - per-particle 温度场 + 接触热导 kernel:Q_ij = H_c·(T_j−T_i),
     H_c = 2k_s·a(接触半径 a=√(R_eff·δ)),Batchelor & O'Brien (1977);
   - V&V:T0-11 双球接触热导 vs 解析(<1%);T0-12 一维颗粒链 vs 连续介质解(<2%);
     能量守恒审计(总热能不变,绝热系);
   - 溯源登记 + `[C]` 前缀提交 + 全量门禁绿。
3. **阶段二:CFD-DEM 最小核**(与 A 流确认设计后开工):
   - 笛卡尔结构网格 FVM,显式投影(fractional-step),压力 Poisson 用几何多重网格
     (全部 Warp kernel,不引入外部稀疏求解器);不可压打底;
   - 耦合:非解析(unresolved)局部平均 N-S(Anderson-Jackson 1967);
     P2G/G2P 投影插值;曳力 Gidaspow/Di Felice(公开文献);曳力源项半隐式
     (Patankar 线性化)保稳定;subcycling(CFD 一大步 : DEM N 小步);
   - V&V 阶梯:单相 lid-driven cavity vs Ghia 基准 → 单球沉降终端速度 vs
     Stokes/Schiller-Naumann → 固定床压降 vs Ergun → 最小流化速度 vs Wen-Yu;
   - 全程保持 kernel 可微友好(无主机往返、无不可微分支),E 流最终要穿透你的代码。

纪律:不写 sim.py(需要钩子找 A 流登记窗口);GPU 按仲裁;收工更新 `C:\_Projects\SimTalks\progress\SESSION_C_status.md`(格式见 `progress/README.md`),push。

## Codex 协同(必读 tasks/CODEX_DOCTRINE.md)
本流适合派给 Codex 的活(编号 codex_C01 起):
- 温度场/流场的 h5io 扩展与 ParaView 单元场导出器;
- V&V 基准数据表整理(Ghia cavity 表等经典数据它离线知识就有,标 APPROX 待你核verify);
- 残差/收敛诊断与绘图工具;热场、流场切片可视化;
- 你每个 kernel(热导、投影、GMG)的对抗性 review。
热传导 kernel、投影法、GMG 光滑器/限制/延拓这些数值核心自己写。