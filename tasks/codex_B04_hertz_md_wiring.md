# 任务编号: codex_B04_hertz_md_wiring

## 目标
把已实现且 V&V 全绿的 **hertz_md 接触模型**（Mindlin-Deresiewicz 部分滑移切向）接到
声明式 Scene 管道：`simtalks/schema.py` 的 `ContactModel.type` 加 `"hertz_md"`，
`simtalks/runner.py` 的 `_auto_dt` 走 hertz 分支，补 schema/runner 测试 + 一个示例场景。
**纯接线 + 测试，不碰任何物理。**

## 上下文
simtalks 是 Python 系统层 + NVIDIA Warp kernel 的 DEM 内核，工作目录（本流 worktree）：
`C:\_Projects\SimTalks\particle`（分支 feat/particle）。运行 python 用全局解释器
（`python -m pytest ...`；Warp 1.14，CPU 可跑全部测试）。

物理内核已在 `simtalks/sim.py`（`model="hertz_md"`，provenance #20），V&V 全绿
（`tests/test_t0_4_md.py`，勿改）。`DemSim(model="hertz_md", ...)` 与 `"hertz"` 用法
完全相同（材料要 E/nu，可选 restitution→beta）；`stable_timestep("hertz_md", ...)`
已支持（同 Rayleigh 判据）。你只暴露 Scene 接口。

### schema 接线点（`simtalks/schema.py`）
- `class ContactModel`: `type: Literal["linear", "hertz"]` → 加 `"hertz_md"`。
  description 注明：hertz_md = Hertz 法向 + Mindlin-Deresiewicz 部分滑移切向
  （修正近法向斜碰撞 e_t 高估；opt-in，默认仍 linear）。
- `Scene._check_refs` 中 hertz 的材料校验分支（`else` 路径要求 young）已覆盖一切
  非 linear——确认 `"hertz_md"` 走同一支即可，**确认而非重写**。

### runner 接线点（`simtalks/runner.py`）
- `_auto_dt`: `if scene.contact_model.type == "linear"` 的 else 分支已是 hertz 公式
  ——`"hertz_md"` 自然落入 else ✓ 确认即可。`build()` 的 `model=scene.contact_model.type`
  直接透传 ✓ 确认即可。**预期 runner 零改动或最小改动**。

## 交付物
1. `simtalks/schema.py`：`ContactModel.type` Literal 加 `"hertz_md"`（含 description）。
2. `tests/test_hertz_md_wiring.py`（新文件）：
   - schema 往返：`contact_model: {"type": "hertz_md"}` 的 Scene dump/validate 还原；
     `json_schema()` 含 `hertz_md`；
   - 非法拒绝：`type: "md"` 等未知值被拒；hertz_md + 材料缺 young 被拒；
   - runner 透传：两颗粒 explicit 最小 Scene（hertz_md，dt auto），
     `run(scene, return_sim=True)` 断言 `sim.model == 2`（MODEL_HERTZ_MD）、
     `report["final"]["finite"]`、`report["dt"] > 0`；
   - 对照：同场景 hertz vs hertz_md 跑短斜碰，断言终态速度不同（证明模型真切换）。
3. `examples/scenes/`：加 `NN_oblique_md_*.json`（单球斜抛落墙或两球斜碰，hertz_md），
   `tests/test_examples.py` glob 自动发现，无需改它。看现有编号定名。

## 红线
- **禁改** `simtalks/sim.py`、`tests/test_t0_4_md.py`、`tests/test_t0_4.py`、
  `scripts/kharaz_oblique.py`、`docs/provenance_register.md`、`BACKLOG.md`。
- 不碰 MD 物理与任何系数。不碰 `fluid*/thermal*/coupling*/mbd*/fem*`。
- 示例数字只准出自仓库内实跑。既有门禁保持绿。

## 验收标准
- `python -m pytest tests/ -q` 全绿（建议加 `--basetemp out\pytest-B04`）。
- `python -c "from simtalks.schema import json_schema; assert 'hertz_md' in str(json_schema())"` 通过。
- 示例可跑出 `finite: true`。
- `git diff --name-only` 只含：`simtalks/schema.py`、（如确需）`simtalks/runner.py`、
  `tests/test_hertz_md_wiring.py`、`examples/scenes/<新文件>.json`。红线文件出现即判失败。

## 完成动作
写完后在本文件末尾追加一行：`<!-- codex_B04 done -->`
<!-- codex_B04 done -->
