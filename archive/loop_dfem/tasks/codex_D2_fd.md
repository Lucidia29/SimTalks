# Codex 简报 — D2 双盲 FD 金标准（frozen-contact dL/dE，common-mode）

## 角色
双盲金标准。**不读** `loop_dfem/work/adjoint_fem_d2.py` 的伴随实现细节（你独立做 FD）。
但**必须吃同一份冻结载荷**——否则不是 common-mode，载荷误差不相消，对不齐（这是 D2 的关键）。

## 关键：common-mode 冻结载荷
D2 = 在 settled DEM-on-FEM-mesh 的冻结接触载荷 `_fem_fext` 下，对 fp64 `DiffFemForward` 求 dL/dE。
伴随与 FD **必须用同一份冻结 fp64 载荷向量**（detached 常量），这样 DEM 接触载荷的误差在
adjoint 与 FD 之间共模相消，唯一被检验的是 FEM 侧 dL/dE。

## 任务
1. 取冻结载荷：调 `adjoint_fem_d2.build_frozen_load()`（返回冻结 fp64 f_ext + 诊断 dict）。
   **直接复用它**，不要自己重算接触（重算会破坏 common-mode）。
2. 独立做中心 FD：用 fp64 `DiffFemForward`（`simtalks/solid/fem_diff.py`），在该冻结 f_ext 下，
   `dL/dE ≈ (L(E+h) − L(E−h))/(2h)`，h_rel ∈ {1e-2, 1e-3, 1e-4}，报收敛值 + 相邻 rtol。
   观测量 L 用与 D2 同一个（probe deflection，见 adjoint_fem_d2 / fem_diff `observable_probe`）。
3. 对账 `ADJOINT_D2 dL/dE=...`（跑 `python loop_dfem/work/adjoint_fem_d2.py` 取标记行）。
   判据 rel < 1e-3（fp64 路径实际应 ~1e-5~1e-6）。

## 产出
`loop_dfem/work/golden_D2.json`：`{"dL_dE_fd": <收敛值>, "h_rels": [...], "fd_per_h": [...],
"rel_vs_adjoint": <rel>, "consistent": <bool>, "frozen_load_source": "build_frozen_load"}`。
脚本留 `loop_dfem/work/fd_reference_fem_d2.py`。用 .venv 的 python，cwd=main。完成回报 dL/dE_fd + rel。
```bash
codex exec --cd C:/_Projects/SimTalks/main --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" "执行 loop_dfem/tasks/codex_D2_fd.md" < /dev/null
```
