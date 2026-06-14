# Review Packet ① — adjoint 后端进包

> 自主 loop 产出，待 Rui 工程校验。**结论：GATE GREEN。** 分支 `auto/01-adjoint-into-pkg`，commit `442d7c5`。

## 做了什么（BACKLOG g）

把 4 个可微 adjoint 后端 + 1 个依赖模块从 scratch `loop*/work/` 移入包内 `simtalks/adjoint/`，
消除"shipped 包运行时 sys.path 注入外部目录、装包/迁移即断"的缺口：

- `loop/work/adjoint_steady.py` + `adjoint_step.py` → `simtalks/adjoint/`
- `loop_dfem/work/adjoint_fem.py` → `simtalks/adjoint/`
- `loop_agent/work/adjoint_dem.py` + `adjoint_mbd.py` → `simtalks/adjoint/`
- `simtalks/calibration.py` 的 4 个 `_*_adjoint_grad_fn` loader：`sys.path.insert + from adjoint_* import` → `from simtalks.adjoint.* import`
- 旧 5 个路径留 **re-export shim**（`globals().update(vars(包模块))`），历史 loop*/ gate 脚本零改动仍可 import。

## Gate 证据（双盲）

| gate | 结果 |
|---|---|
| **Bitwise 梯度**（我，客观）| 三族确定性梯度搬迁前后逐位一致：fluidbed JAC `[[0.05277892…,1.17145264…],[0.07916839…,2.63576865…]]`、fem `[[2.1917…e-11]]`、mbd `[[-2.0242…e-09]]`，value 同样全等 |
| **Codex 跨模型独立审计**（read-only，不同模型）| **PASS**：逐文件确认只差 import/path 行（给了 insert/delete 计数），函数体/kernel/solver/gradient 逻辑零变化；4 loader 仅改 import；shim 符号面完整；`simtalks/` 无 sys.path 注入残留 |
| **全量 pytest** | **430 passed, 2 skipped**（2 skip = CUDA-parity，CPU 机预期）；与搬迁前基线 430/2 一致，零回归 |
| 导入连通 | 包 import 图通、4 loader 可调、5 shim 符号齐 |

DEM adjoint 是 ensemble（非 bitwise，无 fp 锁），由 pytest 的 dem 切片覆盖，未纳入 bitwise 探针。

## 人工工程校验清单（给 Rui）

- [ ] `git diff 442d7c5~1 442d7c5 -- simtalks/` 扫一眼 `simtalks/adjoint/` 包结构是否合理
- [ ] shim 方案是否接受（备选：直接改 7 个历史脚本的 import，或等 Stage 3-A 删 loop*/ 时一并清）
- [ ] （可选）干净环境 `pip install -e .` 后 `import simtalks.calibration` 跑一次标定，验证"装包不再断"
- [ ] merge `auto/01` 的目标分支与时机由你定（当前基于 `feat/calib-lm-and-guide`）

## 注

- `git diff` 把搬迁显示为 delete+add 而非 rename（因旧路径被 shim 占用）；内容完整可读，rename 语义不影响正确性。
- `docs/GUIDE_zh.pdf` 未版本化（untracked，`scripts/build_guide_pdf.py` 可复现）。
