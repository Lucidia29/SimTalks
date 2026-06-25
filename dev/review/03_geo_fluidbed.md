# Review Packet ③ — 几何泛化 fluidbed adjoint

> 自主 loop 产出（numerical 双盲），待 Rui 工程校验。**结论：GATE GREEN。** 分支 `auto/03-geo-fluidbed`（基于 auto/01）。

## 做了什么（BACKLOG f）

流化床稳态 adjoint 原硬锁到一个验证床（n_cells=4），现**几何泛化**：

- `simtalks/adjoint/adjoint_step.py`：新增 `Geom`（frozen dataclass）作几何单一真值源（`from_primitives` / `from_scene`，mirror `TwoPhaseFluid3D` 与 `FluidbedScene`）；`build_eps` / `field_c_vjp` 的数组尺寸、循环、`1/h²` 全走 `geom`，不再用模块级常量。`VALIDATED_GEOM` = 历史常量。
- `simtalks/adjoint/adjoint_steady.py`：`_state_offsets(n)` / `_unpack` 几何化；`_make_solver` / `steady_adjoint_grad` 接受 `Geom`/`FluidbedScene`；`bicgstab` 加 restart-on-breakdown（n=8 conditioning 需要）。
- `simtalks/calibration.py`：`_require_validated_geometry` → `_require_supported_geometry`（只拒非-2^k≥4 / 非-cpu，保留旧名 alias）；`_fluidbed_jacobian` 把场景几何传进 adjoint。
- `simtalks/mcp_server.py` + `tests/test_calibration_tools.py`：更新"只验证床"文案/测试（`test_gradient_rejects_unvalidated_geometry` → `test_gradient_generalizes_to_new_geometry` + 新增 `test_gradient_rejects_unsupported_device`）。

## Gate 证据（三重独立）

| gate | 结果 |
|---|---|
| **Bitwise 回归**（我 + Codex 各自查）| 验证床（默认 FluidbedScene, u_s=[0.02,0.03], 150/1.75）value+jacobian 与基线**逐位一致**（double hex 全等）。restart 在 n=4 不触发，故 byte-identical。|
| **Codex 跨模型盲写 FD golden** | 新几何 **n=8 rows=8 layers=4** 与 **n=8 rows=16 layers=6**，4 个分量 adjoint vs 独立中心 FD rel **1.2e-6 ~ 3.9e-6**，全 <1e-3。Codex 自写 FD（未信 worker 自测）。|
| **全量 pytest** | **431 passed, 2 skipped**（基线 430/2；+1 = 新增 device-rejection 测试；零回归）。|
| 三方交叉 | worker / 我 / Codex 的 n=8 adjoint 值逐位吻合（如 viscous=0.056540828198194504）。|

## 人工工程校验清单（给 Rui）

- [ ] 几何支持面是否认可：`n_cells` 须 2^k≥4（GMG 立方体粗化）、**cpu only**（cuda 显式 raise，未验证）。
- [ ] 测试改动是否认可：旧"n=8 应被拒"测试 → "n=8 出有效梯度"（Codex FD 已确认 n=8 梯度正确，是**真泛化**非削弱）+ 新增 device 拒绝测试。
- [ ] BiCGStab restart 是 worker 新加的求解器逻辑（n=4 不触发、bitwise 保持；n=8 FD 1e-6 证明正确产出）——如需可深审 `adjoint_steady.py:81` 的 restart 分支。
- [ ] 已知限制（worker 诚实标注）：ρ(J) 只实测 n∈{4,8}≈0.983；**n≥16 大网格未做 perf/收敛验证**（成本高），若用极细网格需先验 ρ(J)<1。

## 注

- adjoint 现位于 `simtalks/adjoint/`（① 的成果），③ 在其上改；分支 `auto/03` 基于 `auto/01`（含 ①⑤）。
- `docs/GUIDE_zh.pdf` 仍 untracked。
