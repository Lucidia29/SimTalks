# Review Packet ⑦ — 拓扑 benchmark 套件 + Heaviside 投影

> 自主 loop 产出（numerical 双盲），待 Rui 工程校验 + 目检拓扑。**结论：GATE GREEN。** 分支 `auto/07-topo-benchmarks`（基于 auto/06，含 ⑥ 的 cg 解）。

## 做了什么

把 ② SIMP MVP 升级成**可信 showcase**：

- **标准 benchmark**：`mbb_beam_scene`（MBB 半梁 + 对称 roller BC）、`lbracket_scene`（L 型 + passive-void），共享 `_box_mesh`。新增逐-DOF Dirichlet `fixed_dofs`（对称面只锁 u_x），贯穿 direct/cg solve（旧整节点 `fixed_nodes` 路径不变）。
- **Heaviside 3-field 投影**：设计 ρ→密度滤波 ρ̃→Heaviside ρ̄（锐利 0/1）+ **链式灵敏度** + β continuation。`projection="heaviside"`, `beta`, `eta`；`grayness` 度量。
- **性能**（让 benchmark 可跑）：`assemble_global_K` 向量化、cg/Jacobi/filter 的 scatter `np.add.at`→`np.bincount`（6×，worker 称位等价——⑥ 的 cg match-dense 测试在 447 套件中仍全绿，证实）。
- `scripts/topopt_showcase.py` + `tests/test_topopt.py` +8 测试。

## Gate 证据（三重独立）

| gate | 结果 |
|---|---|
| **Codex 跨模型盲验**（核心新数学=Heaviside 链式灵敏度）| 全链 `dc/dρ=H_sᵀ(∂ρ̄/∂ρ̃·dc/dρ̄)` vs 独立中心 FD：β=4 rel **6.4e-9**、β=16 **1.0e-9**（≪1e-3）。**额外排错**：跑 3 OC step 形成非均匀设计后重验（排除"均匀场掩盖链式 bug"）仍 5e-10/1.5e-9。grayness：Heaviside β=16 把 0.61→0.21。Codex 自写 FD。|
| **全量 pytest**（我）| **447 passed, 2 skipped**（449 collected = ⑥ 的 441 + 8 新 ⑦ 测试；零回归，含 ⑥ cg 测试在 bincount 改动后仍绿）。|
| **benchmark 收敛**（worker）| MBB 4608 Tet4：c 1.56e4→3.17e3、vf 0.500、经典 **Michell 桁架**；L-bracket 6144 Tet4：c→1.20e3、vf 0.400、passive-void 不漏料；cg vs dense @benchmark：u_rel 7.4e-11。grayness：MBB 0.96→0.10、L 0.83→0.065，同 setup 柔度反而 −3%/−6.5%。|

## 人工工程校验清单（给 Rui）

- [ ] **目检拓扑 PNG**（`out/topopt_{mbb,lbracket}.png` + `_simp.png` 基线）：MBB 是否经典 Michell 桁架、L-bracket 再入角加强是否合理。
- [ ] Heaviside schedule（β 1→2→4→8→16，factor 2；η=0.5 volume-preserving）是否认可。
- [ ] **move limit 决策**：worker 把默认 move 0.2→**0.1**（高 β 下 0.2 出 period-2 振荡 2–7%，0.1 压到 0.6%）。认可否。
- [ ] **收敛判据**：高 β 下 `change<tol` 因阈值附近单元每步翻转**永不触发**；worker 自加 **compliance lag-2 flat-line 判据**（c_tol=2e-3）兜底——这是启发式，别的 setup 下可能过早/过晚停，请审。
- [ ] **未声称文献柔度**（setup 相关）：只报"收敛到经典拓扑 + 大体单调 + 体积命中"；柔度与 ② 自比。L-bracket 载荷在臂中高（非角点尖载，避奇异），与某些文献不同。
- [ ] 体积约束在**物理场 ρ̄**（OC 每步 bisection 重算 ρ̄ 的体积，因投影非线性）；vf 精确命中。

## 注

- `out/topopt_*.png` + `topopt_showcase.json` 是产物（`out/` gitignored）。
- relax solver 不支持 partial-DOF BC（MBB/L-bracket 只能 direct/cg；relax 仅 cantilever 交叉验证）。
- scipy 实际已装（1.17.1）但按约束全程纯 numpy（无新依赖）。
- 分支链：`auto/07`(⑦) ← `auto/06`(⑥) ← main。
