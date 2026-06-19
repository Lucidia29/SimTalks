# simtalks 产品说明手册（操作 + 架构）

> 这是 simtalks 的**总入口文档**：先读这份，建立心智模型 + 学会跑案例，再按需深入。
> 关系：本文 = 操作手册 + 架构总览；细节散见 ——
> [QUICKSTART.md](QUICKSTART.md)（10 分钟正向上手）、[api.md](api.md)（字段全表）、
> [ARCHITECTURE.md](ARCHITECTURE.md)（**目标**多物理架构，未来态）、
> [PLATFORM_STATE_2026-06-14.md](PLATFORM_STATE_2026-06-14.md)（诚实状态快照）、
> [VISION_agent_native_multiphysics.md](VISION_agent_native_multiphysics.md)（战略）。
>
> 维护日期：2026-06-14（命名/入口 2026-06-19 随 repack 校准）。本文描述**当前真实可跑的**用法与架构。
>
> **canonical 入口（repack 后）**：正向执行器 `simtalks.forward`（原 runner）、反演 `simtalks.inverse`（原 calibration）、颗粒 `simtalks.particle.DEMSolver`、多体 `simtalks.multibody.MBDSolver`；旧 `DemSim`/`MbdSystem` 别名已于 R5b-7 移除，请用 `DEMSolver`/`MBDSolver`。本手册以 **DEM 域**为主（最成熟）；多物理场分层与轻量 import 见 [ARCHITECTURE.md](ARCHITECTURE.md) 和 README「架构与 canonical 入口」。

---

## 0. 一分钟心智模型

simtalks 是一个 **agent-native 多物理 CAE 框架**。和传统 CAE（前处理 GUI → 求解器 → 后处理）不同，它的"用户界面"是**两份声明式 JSON**，而不是点选菜单：

```
              ┌─ 正向：Scene JSON ──────────► run_scene ──► report + 状态  （"模拟什么"）
  你 / agent ─┤
              └─ 逆向：CalibrationSpec JSON ─► run_calibration ──► 拟合参数  （"拟合什么"）
                                            └► compute_gradient ─► 精确梯度/灵敏度
```

- 两份 JSON 是**孪生、平级**的输入格式（不是父子）。
- 两者都能用 `get_scene_schema` / `get_calibration_schema` 让 agent 自描述读懂——这就是 "agent-native"。
- 底下是**两套引擎**（见 §3）：正向生产引擎 `DEMSolver`（fp32、GPU 可扩展）和可微引擎（fp64、用于求梯度/标定）。它们目前未统一，在"休止角"这类 observable 上对齐。

**一句诚实话**：在**求解器层**和**逆问题层**，"particles 只是众多物理域之一" 已经成立；但在**顶层 Scene 入口**目前仍是 **DEM-centric**（`Scene` JSON 只有颗粒字段，`run_scene → DEMSolver`）。FEM/CFD/MBD 现在只能经 Python API 或标定后端触达。统一编排层（`MultiPhysicsEngine`）是下一步，见 §5。

---

## 1. 安装与环境

仓库根目录（`C:\_Projects\SimTalks`，已无 `main/` 子目录），Windows / PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

只跑 CPU 示例不需要 CUDA；Warp 自动选设备，Scene/Spec 里也可显式写 `"device": "cpu"` 或 `"cuda"`。本机若无 GPU，大规模算例请走云端 GPU（见 §2.6）。

---

## 2. 操作手册 —— 像传统 CAE 那样跑案例

传统 CAE 的闭环是 **建模 → 求解 → 后处理 → 对比验证**。simtalks 一一对应：

| 传统 CAE | simtalks 对应 | 工具 |
|---|---|---|
| 前处理建模 | 写/选一份 Scene JSON | `examples/scenes/*.json`, `get_scene_schema` |
| 输入检查 | 校验 JSON（字段级报错） | `validate_scene` |
| 求解 | 跑仿真 | `run_json` / `run_scene` |
| 后处理 | 查数值状态 + 渲染/ParaView | `query_state`, `render_snapshot`, `out/*.vtp` |
| 验证对比 | 跨工况对比 + 对标基准 | `report.json` diff, V&V gate, T1 文献带 |

下面用**休止角堆积**这个案例贯穿全程。

### 2.1 选/写一份 Scene JSON

最小例子见 [01_settle_box.json](../examples/scenes/01_settle_box.json)；休止角堆积见
[02_pour_heap.json](../examples/scenes/02_pour_heap.json)（注入器浇 2000 球，`friction=0.5`、`rolling_friction=0.3`）。
完整字段表（`Material/Domain/MeshBoundary/PourInjector/Bonds/Solver/Output/...`）见 [api.md](api.md)，或：

```powershell
.\.venv\Scripts\python.exe -c "from simtalks.schema import json_schema; import json; print(json.dumps(json_schema(), indent=1, ensure_ascii=False))"
```

### 2.2 校验

```powershell
.\.venv\Scripts\python.exe -c "from simtalks.schema import Scene; Scene.model_validate_json(open('examples/scenes/02_pour_heap.json',encoding='utf-8').read()); print('valid')"
```

### 2.3 求解

像传统 CAE 那样，传一个案例文件给运行器即可：

```powershell
.\.venv\Scripts\python.exe scripts\run_scene.py examples\scenes\02_pour_heap.json
```

带进度条、跑完打印可读报告（粒子数、步数×dt、终态 KE、有限性、输出位置）。常用开关：`--view` 跑完直接开交互播放器、`--json` 打印完整机器可读报告。

输出落 `out/02_heap/`：`frame_*.vtp`（ParaView 直读）、`report.json`（机器可读：dt、步数、能量历史、有限性检查）。

### 2.4 后处理 / 检查

- **ParaView**：`File > Open` 载入 `out/02_heap/frame_*.vtp`，点渲染或 Glyph，肉眼查是否成堆、有无穿墙/飞散/NaN。
- **数值状态**（脚本/agent）：`report.json`，或 MCP `query_state`（summary/energy/bounds）。
- **快照 PNG**：MCP `render_snapshot`（view=side/top/iso）。

### 2.5 对比验证（传统 CAE 的"做比较"）

三种对比，都支持：

1. **参数扫描对比**（micro→macro）。直接改 JSON 里的 `rolling_friction` 跑多次，比 `report.json`。
   现成的三参数并排展示脚本（`mu_r = 0.05/0.20/0.40`，出并排堆形图）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\showcase\case4a_heaps_viz.py --n-target 4000 --steps 4000
   ```
   → `docs/showcase/figs/case4a_heaps.png`。**注意**：粒子数要 ≥4000 角度分离才明显（小规模 flank 发育不出来）。

2. **对标基准 / 文献带**（传统 CAE 的"验证 verification"）。simtalks 的 V&V 套件就是干这个：
   休止角 T1-1 文献带 17–35°、Beverloo 流量、RCP 填充 φ≈0.64、柱坍塌 runout 等，见
   [vv_benchmark_cases.md](vv_benchmark_cases.md) 与各 `docs/report_t1_*`。跑门禁：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\gates\gate_t0.ps1     # 完整 gate
   .\.venv\Scripts\python.exe -m pytest -q tests\test_t0.py tests\test_bonds.py   # 快速子集
   ```
   （MCP 等价：`run_vv_gate(scope="fast"|"full")`。）

3. **回归对比**（确定性）。同 seed 双跑应 bitwise 一致（GPU 路径已证，见 §3）。比两次 `report.json` 即可。

### 2.6 上 GPU（大规模）

本机无 GPU 时，云端一键开机→部署→跑→拉回→关机：

```powershell
.\.venv\Scripts\python.exe scripts\cloud_run.py --host connect.nmb1.seetacloud.com --port 27827 `
  --cmd "python scripts/showcase/case4a_heaps_viz.py --n-target 4000 --steps 4000" `
  --fetch docs/showcase/figs
```

---

## 3. 操作手册 —— 逆向：可微标定闭环

这是 simtalks 区别于一切商业 DEM 的能力：**给定实测宏观量，反推微观参数**（梯度穿过求解器本身，非黑箱搜索、非 ML 代理）。

### 3.1 正向 Scene → 逆向 CalibrationSpec 的映射

逆问题**不是**在 Scene JSON 上加字段，而是切到平级的 `CalibrationSpec` JSON：

| 正向 Scene | → | 逆向 CalibrationSpec |
|---|---|---|
| `rolling_friction: 0.3`（已知输入） | → | **未知数**：`parameters:[{target:"rolling_friction", init:0.32}]` |
| `friction: 0.5` | → | 固定值 `particle.mu_s: 0.5` |
| 浇注几何 | → | 标定场景块 `particle`（kind/scale/ensemble_seeds/...） |
| *（无）* | → | **观测目标**：`observables:[{type:"dem_repose", operating_points:[{target:0.377}]}]` |
| 入口 `run_scene` | → | 入口 `run_calibration` / `compute_gradient` |

完整可跑示例见 [repose_rolling_friction.json](../examples/calibration/repose_rolling_friction.json)。Schema 自描述：

```powershell
.\.venv\Scripts\python.exe -c "from simtalks.inverse import json_schema; import json; print(json.dumps(json_schema(), indent=1, ensure_ascii=False))"
```

### 3.2 求梯度 / 跑闭环

```powershell
# 求梯度 + 当前观测值（等价 MCP compute_gradient）
.\.venv\Scripts\python.exe -c "from simtalks.inverse import CalibrationSpec, compute_jacobian; print(compute_jacobian(CalibrationSpec.model_validate_json(open('examples/calibration/repose_rolling_friction.json').read())))"

# 闭环标定（等价 MCP run_calibration）
.\.venv\Scripts\python.exe -c "from simtalks.inverse import CalibrationSpec, run_calibration as R; print(R(CalibrationSpec.model_validate_json(open('examples/calibration/repose_rolling_friction.json').read()), verbose=True))"
```

### 3.3 诚实边界（必读）

- 标定有**两个化身**：(a) `scripts/showcase/case4a_calibrate.py` 手写演示脚本（带 step-clip + 线搜索 + 符号护栏，**能收敛**，报告图源）；(b) 框架原生 `run_calibration`（声明式 JSON，无需脚本）。
- **`run_calibration` 用 Levenberg-Marquardt 阻尼 + 边界投影**（2026-06-14 修复，原为纯 GN）：光滑良态 family（fluidbed/FEM）λ→floor 退化为 GN、一两步收；DEM 休止角这种混沌、量级衰减的梯度由 LM 信赖域驯服，**不再冲过头**（修复前纯 GN 实测 0.32→−0.305→奇异崩溃）。实测 DEM 4-seed 闭环 5 步收进 tol，recovered mu_r≈0.216。
- **诚实**：DEM recovered mu_r 离真值 0.20 还差 ~0.016——残差（休止角）已达标，但混沌可观测的 magnitude 平缓/噪声大，要把 mu_r 收更紧需更多 seed（16）+ 更小 tol，是 family ③ 的本性，非 driver 问题。

---

## 4. 架构说明

### 4.1 分层（当前真实态）

```
声明面（agent-native 输入）
   • Scene JSON (schema.py) — 正向「模拟什么」
   • CalibrationSpec JSON (inverse.py) — 逆向「拟合什么」+ family registry
        │
控制面（MCP control surface · mcp_server.py · 9 工具）
   • 正向  get_scene_schema · validate_scene · run_scene · query_state · render_snapshot · run_vv_gate
   • 逆向  get_calibration_schema · compute_gradient · run_calibration
        │
引擎层（两套引擎，未统一）
   • 生产正向  DEMSolver (particle/engine.py · fp32 · GPU)
   • peer 求解器  two_phase · FemSolid · MBDSolver · ThermalField（各有独立 step()）
   • 可微逆向  4 个 adjoint backend（fixed-point / IFT / windowed-pathwise）
        │
耦合层（一等公民 · coupling/）
   • fluid↔particle · particle↔FEM · particle↔MBD（显式交换算子，禁止物理藏两侧）
        │
执行基座
   • NVIDIA Warp（CPU/GPU 同源 kernel · wp.Tape 自动微分 · 确定性树形归约）
```

### 4.2 两套引擎为什么并存

| | 生产正向引擎 | 可微引擎 |
|---|---|---|
| 代表 | `DEMSolver` (`particle/engine.py`) | `particle/diff.py`/`adjoint_*`, `_repose_sim.py` |
| 精度/特性 | fp32、in-place、快、GPU 可扩展 | fp64、双缓冲、可 `wp.Tape` 反传 |
| 用途 | 跑真实算例（`run_scene`） | 求梯度/标定（`compute_gradient`） |
| 现状 | DEMSolver 非 diff-safe（分离接触瞬间 adjoint 爆炸等，见 BACKLOG h） | 走独立可微前向，不复用生产路径 |

统一这两套（让生产前向也可微）是远期工作；当前在 observable 层对齐即可用。

### 4.3 物理域盘点（诚实成熟度）

| 域 | 求解器 | 独立 step？ | 成熟度 |
|---|---|---|---|
| DEM 接触核 | `DEMSolver` | 平台主求解器 | **Production**（3 法向-切向模型、Kharaz oblique RMS 0.017） |
| CFD 两相 | `TwoPhaseFluid3D` | YES | **Strong V&V**（Anderson-Jackson，Umf<2%） |
| FEM 显式 | `FemSolid` | YES | **Early-clean**（Tet4 线弹性，patch test ~1e-15） |
| MBD 多体 | `MBDSolver` | YES | **Solid 运动学**（case3 wheel 最强耦合 demo） |
| Thermal | `ThermalField` | NO（DEM hook） | Validated solver，但非独立 peer |

peer-readiness：CFD ≈ FEM > MBD（DEM-coupled 用）>> Thermal。完整带 `file:line` 见 [PLATFORM_STATE](PLATFORM_STATE_2026-06-14.md) §2。

### 4.4 可微标定 4-family 矩阵（验证强度不均，勿等同）

| family | observable | adjoint | 验证强度 |
|---|---|---|---|
| ① fluidbed_excess_dp | 稳态超额 Δp | steady fixed-point BiCGStab | **最强**：双盲 rel 1e-6~1e-7（几何 locked） |
| ② fem_deflection | 探针挠度 | 对称-K CG IFT | **次强**：双盲 rel<1e-3，几何泛化 |
| ③ dem_repose | 休止角 | windowed pathwise ensemble | **较弱**：仅 sign 双盲，magnitude 衰减 |
| ④ mbd_sinkage | 轮沉陷 | given-contact-set IFT | **最弱**：sign-only v0，仅 kn 轴 |

### 4.5 文件地图

| 路径 | 内容 |
|---|---|
| `simtalks/schema.py` | 正向 Scene 声明格式 |
| `simtalks/inverse.py` | 逆向 CalibrationSpec + 4-family registry + 分派 |
| `simtalks/mcp_server.py` | 9 个 MCP 工具（agent 控制面） |
| `simtalks/forward.py` | 正向执行器（`run`/`run_json`） |
| `simtalks/particle/engine.py` | DEMSolver 生产求解核 |
| `simtalks/{particle,solid,fluid,multibody,fields}/` | 物理域包（各含 `<方法>Solver`） |
| `simtalks/particle/diff.py`、`simtalks/multibody/diff/` | 可微前向 |
| `simtalks/coupling/` | 跨域耦合算子（一等公民） |
| `loop*/work/adjoint_*.py` | 4 个 adjoint 后端（**注**：当前在 scratch 区经 sys.path 注入，productionization 债，见 BACKLOG g） |
| `examples/scenes/`, `examples/calibration/` | 正向/逆向 JSON 示例 |
| `scripts/showcase/` | 打包展示算例（case1-4） |

> 目标（未来）架构见 [ARCHITECTURE.md](ARCHITECTURE.md)（多物理 core/domain/coupling/scene 包结构 + 迁移计划 P0-P3）。当前代码是其 particles 子集的扁平形态。

---

## 5. 现状矩阵 —— 能用 / 待补

| 能力 | 状态 |
|---|---|
| 正向跑 DEM 算例（run_scene） | ✅ Production |
| 后处理（VTP/report/query/render） | ✅ |
| V&V 对标（T0/T1 文献带、确定性双跑） | ✅ |
| 求梯度 compute_gradient（4 family） | ✅ 已接线（验证强度①②强 ③sign ④sign-only） |
| 闭环 run_calibration | ✅ 四族通吃：光滑族 GN、DEM 混沌族 LM 阻尼+边界投影（2026-06-14 修复）。DEM 4-seed 5 步收进 tol；mu_r magnitude 受混沌噪声限，更紧需更多 seed |
| 非 DEM 域的 Scene 级入口 | ❌ 顶层 Scene 仍 DEM-only；FEM/CFD/MBD 仅经 Python/标定后端 |
| 统一多物理编排（MultiPhysicsEngine） | ❌ 未起（VISION §3，~1.5-2 天，计划 wrap DEMSolver 为域、不拆） |
| adjoint 后端进包 | ❌ 仍在 `loop*/work/`，安装/迁移即断（BACKLOG g） |

完整 backlog（含出处 + 严重度）见 [PLATFORM_STATE](PLATFORM_STATE_2026-06-14.md) §6。

---

## 6. 扩展性：未来加新域，用法会变吗？

**结论：操作方法（"动词"）是设计内不变量，不会变；变的只是 JSON 多出字段（加法，非破坏）。**

为什么稳定：

1. **契约是"声明式 JSON → 机器可读结果"**，且可经 `get_*_schema` 自描述。无论加多少域，你和 agent 的交互方式不变：写 JSON → validate → run → inspect → compare（正向）；或 pose CalibrationSpec → compute_gradient / run_calibration（逆向）。

2. **入口函数固定**。`run_scene / run_calibration / compute_gradient / query_state / render_snapshot / run_vv_gate` 这组动词不随域增加而改。新域不新增入口，只在既有入口下被分派。

3. **新物理 = 注册一条 family，不是改框架**。逆问题侧已是活样板：新增一个 observable type + 一个 adjoint backend，登记进 `PARAM_REGISTRY / OBSERVABLE_TYPES / FAMILY_SCENE`（`inverse.py:35-62`），分派器自动认领；**未注册的会 fail-loud，绝不静默**。正向侧同理：新域加一个 Scene 子块 + 一个 `step()` 求解器。

4. **唯一一次"看得见的扩展"是 Scene 长字段**。当 `MultiPhysicsEngine` 落地，顶层 Scene 会从 DEM-only 长出 FEM/CFD/MBD 子块（今天这些只能经 Python 触达）。这是**对同一 JSON 格式的加法扩展**，不是换一种用法——你依然是"写 JSON → run → 后处理"。届时 DEMSolver 从"平台入口"降级为"粒子域求解器"（wrap 不拆），对你的操作透明。

一句话：**今天学会的这套跑法（正向四步 + 逆向标定），就是未来的跑法。** 新域是"在同一张桌子上多上一道菜"，不是"换一家餐厅"。

---

## 7. 速查：最常用命令

```powershell
# 正向：跑一个案例文件（休止角堆积），跑完可加 --view 看动画
.\.venv\Scripts\python.exe scripts\run_scene.py examples\scenes\02_pour_heap.json

# 正向：三参数对比出图（GPU 友好）
.\.venv\Scripts\python.exe scripts\showcase\case4a_heaps_viz.py --n-target 4000 --steps 4000

# 逆向：标定演示（带护栏，能收敛）
.\.venv\Scripts\python.exe scripts\showcase\case4a_calibrate.py

# 逆向：框架原生求梯度
.\.venv\Scripts\python.exe -c "from simtalks.inverse import CalibrationSpec, compute_jacobian; print(compute_jacobian(CalibrationSpec.model_validate_json(open('examples/calibration/repose_rolling_friction.json').read())))"

# V&V 门禁
.\.venv\Scripts\python.exe -m pytest -q tests\test_t0.py tests\test_bonds.py

# 注册 MCP（让任意 agent 驱动上述全部）
claude mcp add simtalks -- .\.venv\Scripts\python.exe -m simtalks.mcp_server
```
