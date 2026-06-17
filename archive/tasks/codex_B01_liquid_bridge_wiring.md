# 任务编号: codex_B01_liquid_bridge_wiring

## 目标
把已经写好并通过 V&V 的**液桥力物理内核**接到声明式 Scene 管道上：在 `simtalks/schema.py`
增加 `LiquidBridge` 模型与 `Scene.liquid_bridge` 字段，在 `simtalks/runner.py` 把它映射到
`DemSim(liquid_bridge=...)`，并补 schema 往返测试 + 参数扫掠回归测试 + 一个示例场景。
**纯管道接线 + 测试，不碰任何物理公式。**

## 上下文
simtalks 是 Python 系统层 + NVIDIA Warp kernel 的 DEM 内核，工作目录（本流 worktree）：
`C:\_Projects\SimTalks\particle`（分支 feat/particle）。运行 python 用全局解释器即可
（`python -m pytest ...`；Warp 1.14，CPU 模式可跑全部测试）。

液桥物理内核**已实现且 11 项 V&V 全绿**（`tests/test_liquid_bridge.py`，勿改）。
模型 = 简化 Willett 毛细力（pendular 正则），溯源见 `docs/provenance_register.md` #19。
你**只做接线**，把已有的 `DemSim` 入口暴露给 Scene JSON。

### 已就绪的 DemSim API（你接到这里，不要改它）
`simtalks/sim.py` 的 `DemSim.__init__` 已接受关键字参数：

```python
DemSim(..., liquid_bridge=None, ...)
# liquid_bridge: None/{} 关闭；否则 dict：
#   {"surface_tension": <float, N/m, >0>,
#    "volume":         <float, m^3 每桥, >0>,
#    "contact_angle":  <float, 弧度, >=0>}
# surface_tension 与 volume 必须都 > 0 才启用（否则静默保持关闭）。
# 单一全局液体，作用于所有 particle-particle 对（v1）。
```

构造后可读 `sim.lb_gamma / sim.lb_vol / sim.lb_theta / sim.lb_scmax`。
checkpoint（`sim.save/load`，_fmt=5）已持久化这三个参数，无需你处理。

### runner 接线点（`simtalks/runner.py`）
`build(scene)` 在第 153–171 行构造 `DemSim(...)`，已有 `bond_kn=...`, `global_damping=...`
等映射。你在同一处 `DemSim(...)` 调用里加一个 `liquid_bridge=...` 参数，从
`scene.liquid_bridge` 取值（None 时传 None）。参考紧邻的 `bonds = scene.bonds` 写法
（第 152、163–167 行）。

### schema 接线点（`simtalks/schema.py`）
- 仿照已有的 `class Bonds(BaseModel)`（第 291–298 行）和它在 `Scene` 上的可选字段
  `bonds: Optional[Bonds] = None`（第 325 行）。
- 新增 `class LiquidBridge(BaseModel)`，字段：
  - `surface_tension: float = Field(..., gt=0, description="液体表面张力 N/m")`
  - `volume: float = Field(..., gt=0, description="每个液桥体积 m^3")`
  - `contact_angle: float = Field(0.0, ge=0, lt=math.pi/2, description="接触角 rad")`
    （上界 π/2 是物理合理范围；`import math` 已在文件可加）
- `Scene` 加字段 `liquid_bridge: Optional[LiquidBridge] = None`。
- 不需要新的跨字段校验；若加，保持与现有 `model_validator` 风格一致。

## 交付物
1. `simtalks/schema.py`：`LiquidBridge` 模型 + `Scene.liquid_bridge` 字段（含单位/描述）。
2. `simtalks/runner.py`：`build()` 里 `DemSim(..., liquid_bridge=<from scene>)` 映射。
3. `tests/test_liquid_bridge_wiring.py`（新文件，与物理 V&V 分开）：
   - **schema 往返**：构造含 `liquid_bridge` 的 Scene → `model_dump()` →
     `Scene.model_validate(...)` 还原一致；`json_schema()` 含 `liquid_bridge`。
   - **校验**：`surface_tension<=0` / `volume<=0` / `contact_angle>=π/2` 被 pydantic 拒绝。
   - **runner 透传**：跑一个含 `liquid_bridge` 的最小 Scene（两颗粒 explicit），
     断言 `report` 正常、`run(scene, return_sim=True)` 返回的 `sim.lb_gamma` 等于场景值。
   - **参数扫掠回归**：用 `DemSim` 直接（可 import `tests/test_liquid_bridge.py` 里的
     `_willett` 与 `_measure_force` 复用，或自写等价 helper），在
     **{volume × contact_angle × 半径比}** 网格上（各取 2–3 个值）断言内核力与解析
     Willett 力一致（rel≈2e-4）。这是把单点 V&V 扩成矩阵的回归网，**不引入新物理**。
4. `examples/scenes/`：加一个 `NN_wet_*.json` 示例（两组/小堆湿颗粒，开启 liquid_bridge），
   并在 `tests/test_examples.py` 的既有参数化清单里登记（若该测试自动发现 *.json 则免）。
   先看 `examples/scenes/` 现有命名与 `tests/test_examples.py` 的发现方式再决定编号与登记。

## 红线
- **禁改** `simtalks/sim.py`（物理内核是 B 流亲写，V&V 守门）、`tests/test_liquid_bridge.py`、
  `docs/provenance_register.md`。
- **禁改液桥任何公式/系数**：F*=cosθ/(1+2.1S⁺+10S⁺²)、R=2rᵢrⱼ/(rᵢ+rⱼ)、
  S_c=(1+θ/2)(V*^⅓+V*^⅔/10)R 一律照搬，你只搬运参数。
- 不碰 `fluid*/fields*/fem*`（其他流领地）。
- 示例/文档里任何数字只准出自仓库内实跑结果，禁止编造。
- 不改既有测试的预期值；既有门禁必须保持绿。

## 验收标准
- `python -m pytest tests/ -q` **全绿**（既有 + 你新增的 wiring 测试 + 物理 V&V）。
- `python -c "from simtalks.schema import json_schema; assert 'liquid_bridge' in str(json_schema())"` 通过。
- 你的示例场景能跑：
  `python -c "from simtalks.runner import run_json; print(run_json(open('examples/scenes/<你的文件>.json',encoding='utf-8').read())['final'])"`
  输出 `finite: true`。
- `git diff --name-only` 只包含：`simtalks/schema.py`、`simtalks/runner.py`、
  `tests/test_liquid_bridge_wiring.py`、`examples/scenes/<新文件>.json`、（可能）
  `tests/test_examples.py`。出现红线文件即判失败。

## 完成动作
写完后在本文件末尾追加一行：`<!-- codex_B01 done -->`

<!-- codex_B01 done -->
