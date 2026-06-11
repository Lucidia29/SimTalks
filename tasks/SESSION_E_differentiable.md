# Session E 开工提示词 —— 可微流(autodiff 标定)

工作目录建议:`git worktree add ..\demcore-E -b feat/diff`,session 开在该目录。
把下面整段贴给新 session:

---

你负责 demcore 的**可微流(E 流)**——把 Warp 的 autodiff 变成产品级差异化能力:
"实验数据 → 梯度反解物理参数"。这是平台两大特色(可微×多物理)的交点,
EDEM/商业 DEM 均无此能力。

**定位与约束(先接受再开工)**:
- 你是**横切流**:不改核心,在 `experiments/diff/` 隔离区做 PoC;结论(哪些写法
  破坏可微性)反馈给 A 流形成对 B/C/D 的编码约束,这是设计好的反馈回路;
- 在 git tag 冻结点上工作(开工时 `git tag diff-base-<date>` 自建),避免被 B 流
  内核演进反复破坏;验证过的模式再谈进核心。

开工动作:
1. 通读 `docs/SESSIONS.md`、`demcore/sim.py`(注意:接触历史槽位的离散 claim、
  摩擦锥 if 分支、host 端 numpy 往返——这些都是可微性的天敌,记录清单);
2. **PoC-1(解析对照,1 天)**:两球线性弹簧正碰,wp.Tape 录制 N 步,
   loss=回弹速度,验证 d(loss)/d(kn) 与解析导数一致(线性模型有闭式解);
   要点:requires_grad 数组、tape 内零 readback、固定步数循环;
3. **PoC-2(单参数标定环)**:小规模休止角场景(~2000 球,短时),
   loss=(模拟休止角−目标)²,梯度下降反解 μ_r;对照:有限差分梯度;
   预期难点:摩擦锥投影的不连续、接触集变化导致梯度噪声——研究平滑化
   (soft cone)与截断反传窗口(truncated BPTT)两条路,写明 trade-off;
4. **PoC-3(展望写报告即可)**:CFD-DEM 曳力闭合系数反解的可行性分析
   (等 C 流流体核落地)。
5. 产出物:`experiments/diff/` 代码 + `docs/diff_feasibility.md`
   (可微性约束清单 + 梯度质量评估 + 对 B/C/D 的编码守则建议)。

公开文献:Warp 官方 diffsim 例子、DiffTaichi(Hu 2020)、gradSim(2021)。
`[E]` 前缀提交;收工更新 `C:\_Projects\SimTalks\progress\SESSION_E_status.md`(格式见 `progress/README.md`),push。

## Codex 协同(必读 tasks/CODEX_DOCTRINE.md)
本流适合派给 Codex 的活(编号 codex_E01 起):
- 有限差分梯度对照器(规格明确:中心差分、步长扫描、相对误差报告);
- 实验 harness(参数扫描、损失曲线记录与绘图);
- docs/diff_feasibility.md 的数据整理与排版(结论你写);
- 你 Tape 用法的对抗性 review(重点:意外的图断裂点)。
可微性分析与平滑化策略设计自己做——这是本流的核心知识产出。