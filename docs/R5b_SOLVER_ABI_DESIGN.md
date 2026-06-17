# R5b 落地设计草案 —— Solver ABI + 可微归域 + 去别名

> 状态:**DRAFT,待 Rui + Codex 评审**(2026-06-16)。R1–R5a(机械域重排 + 去 shim)已完成并待推送;
> 本文是 R5b 的**落地设计**,不是再抄 ARCHITECTURE.md §4——而是把 §4 的规格**落到现有真实代码**上,
> 给出"哪些已有、哪些要补、分几步做、几个待定"。评审通过后再动代码,每子步全量门禁。

## 0. 一句话
R5b = 给现有各域求解器**罩一层统一 ABI(能力发现 + 可组合协议)**,**适配而非重写**;同时把中央 `adjoint/`
**解散归域**(可微归域),并清掉 R5a 暂留的类别名。核心原则:**behavior-preserving + 只新增能力**。

## 1. 现状 ↔ ABI 的 gap(grounded,来自当前代码)
| 现状 | 位置 | 与 §4 ABI 的差距 |
|---|---|---|
| 各域 solver 各有 ad-hoc API:`DEMSolver` 有 `step(dt)`/`set_state`/`get_state`/`save`/`load`/`energy`/`momentum`/`register_coupler`/`add_field` | particle/engine.py 等 | 无统一基类、无 `capabilities()`、无 `from_spec`、无 `observe()` |
| 造 solver 集中在 `forward.build(scene)`(按 scene 派发) | forward.py:63 | §4 的 `Solver.from_spec(spec)` 是 per-domain;需决定集中 vs 分散 |
| 耦合走 `Coupler.update(sim, dt)`(读两侧状态、算、写回) | core/couplers.py:48 | 非 §4 `CoupledSolver`(无量类型/单位/时刻/守恒元数据;无事务式 accept/reject) |
| 可微靠独立 backend:`dem_adjoint_grad(scene, theta)` 等 + diff forward(`particle/diff.py`) | adjoint/*.py | 非 solver 上的 `DifferentiableSolver.compute_gradient`;中央 adjoint/ 未归域 |
| checkpoint = `save(path)`/`load(cls,path)`(文件式) | engine.py:1964/2029 | §4 `RestartableSolver.checkpoint/restore` + `state_access` 分级 |

**结论**:gap 主要是"没有统一接口面 + 能力自描述",不是行为缺失。R5b 是**加一层薄抽象 + 元数据**,让 forward/inverse/coupling/agent **对 ABI 编程**而非对各域具体类编程。

## 2. ABI 形态(具体 Python —— 关键决策点)
**主张:用 `typing.Protocol`(结构化/鸭子类型)+ 机器可读 `capabilities()` dict,不用重继承 ABC。**
理由:§4 的"实现者只实现能做的、`capabilities()` 广播、coupler/forward 据此适配"本质是鸭子类型;
让外部 adapter/surrogate **被迫继承一个大基类、假装实现全套**是反模式。编排层查 `capabilities()`(机器可执行),不靠 `isinstance`。

```python
# simtalks/core/solver.py  (R5b 新增)
class Solver(Protocol):                       # 人人必备(结构化)
    @classmethod
    def from_spec(cls, spec, *, device=None) -> "Solver": ...
    def capabilities(self) -> dict: ...        # 机器可读:见下
    @classmethod
    def spec_schema(cls) -> dict: ...
    @property
    def time(self) -> float: ...
    def observe(self, name: str): ...          # scalar|field

class SteppableSolver(Protocol):
    def preferred_dt(self) -> float: ...
    def advance(self, dt: float) -> None: ...   # = 现有 step(dt) 的别名/规范名
    # 事务式(仅隐式耦合需要,R5b 先标 optional,默认 explicit loose):
    # def prepare_step / advance_candidate / accept_step / reject_step / supports_reiteration

class CoupledSolver(Protocol):
    def interface(self) -> "Interface": ...
    def coupling_fields(self) -> list["FieldSpec"]: ...   # 带 量类型/单位/参考系/时刻/守恒律/符号
    def read_coupling(self, field, data, time_tag, iteration): ...
    def write_coupling(self, field, time_tag, iteration): ...

class RestartableSolver(Protocol):
    def state_access(self) -> str: ...          # full|restart|observable|none
    def checkpoint(self, kind="restart"): ...    # 现有 save() 归此
    def restore(self, ref): ...                  # 现有 load() 归此

class DifferentiableSolver(Protocol):            # 仅自研域 + surrogate
    def parameters(self) -> dict: ...
    def compute_gradient(self, objective, wrt) -> dict: ...

class ExternalSolver(Protocol):                  # 外部黑盒时间语义(R6 才有实例)
    def advance_to(self, t): ...
    def next_output_time(self) -> float: ...

class FieldSolver(Protocol):                     # 场:hosted 或 standalone
    def bind(self, host_discretization, host_state_view): ...
```

`capabilities()` 机器可读 dict(§4 D6,驱动 agent 安全编排):
```python
{
  "domain": "particle", "method": "dem",
  "steppable": True, "preferred_dt": 1e-6,
  "state_access": "full",            # full|restart|observable|none
  "differentiable": "native_adjoint",# native_adjoint|surrogate|none
  "device": "cpu|cuda", "precision": "fp32", "deterministic": False,
  "coupling_fields": [ {name, location, quantity, unit, frame, time_tag, conservation, sign} ],
  "supported_bc": [...], "supported_loads": [...],
}
```

## 3. 各域 solver 如何适配(mapping —— 最小改动)
| Solver | 实现协议 | 已有 → 规范名 | 需补 |
|---|---|---|---|
| **DEMSolver**(particle) | Steppable+Coupled+Restartable(full)+Differentiable | `step`→`advance`;`save/load`→`checkpoint/restore` | `from_spec`(包 forward.build 的 DEM 分支)、`capabilities()`、`observe()` |
| **MPMSolver / FEMSolver**(solid) | 同上(可微:fem_diff 已在) | fem_explicit/mpm 的 step | 同上 |
| **MACSolver**(fluid) | Steppable+Coupled+Restartable | mac2d/mac3d 的 step | 同上 |
| **MBDSolver**(multibody) | Steppable+Coupled+Restartable+Differentiable(mbd_diff) | system.step | 同上 |
| **FieldSolver**(fields/thermal) | Field + Steppable(寄生宿主离散) | thermal 现有 | `bind()` 规范化、capabilities |

**适配手法**:不动各类内部逻辑;加 `from_spec`/`capabilities`/`observe` 薄方法 + 规范名别名(`advance=step`)。
`forward.build` 保留为编排入口,内部改为调用各域 `from_spec`(逐步)。

## 4. 可微归域 + DifferentiableSolver
- 中央 `adjoint/` 解散:`adjoint_dem`→`particle/adjoint.py`、`adjoint_fem`→`solid/adjoint.py`、
  `adjoint_mbd`→`multibody/adjoint.py`、`adjoint_steady`+`adjoint_step`→`fluid/adjoint.py`(两相流化床定点,属 fluid/CFD-DEM)。
- `DifferentiableSolver.compute_gradient(objective, wrt)` **委托**对应域的 adjoint backend(现有 `dem_adjoint_grad(scene,theta)` 等),
  即:把"散在 adjoint/ 的 scene+theta→grad 函数"收成"solver 上的方法"。
- diff forward(`particle/diff.py` 等)仍是可微前向实现,被 `compute_gradient` 内部使用。
- **D4 不变**:外部/昂贵梯度主路 = surrogate;自研域 = 原生 adjoint;FD 仅 debug。

## 5. 去别名(R5a 暂留的)
- `CalibrationSpec → InverseSpec`(类改名):动 schema title/MCP 文案/测试 + 短期留 `CalibrationSpec = InverseSpec` 别名一轮。
- 去掉 `DemSim = DEMSolver`、`MbdSystem = MBDSolver` 别名:把残余 `DemSim()/MbdSystem()` 用法迁到 `DEMSolver/MBDSolver`(grep 扫 tests/scripts),再删别名。

## 6. 迁移子步(每步全量门禁;behavior-preserving)
- **R5b-1** 新增 `core/solver.py`(Protocols + capabilities 规范)+ 给 DEMSolver 加 `from_spec/capabilities/observe/advance 别名`(单域试点)。
- **R5b-2** 其余域(solid/fluid/multibody/fields)同样适配。
- **R5b-3** `forward`/`inverse` 改为对 ABI 编程(forward.build 调 from_spec;observe 统一)。
- **R5b-4** coupling 升级到 `CoupledSolver`(coupling_fields 带元数据);事务式 step 仅在需要隐式耦合时再加。
- **R5b-5** adjoint 归域 + `DifferentiableSolver.compute_gradient` 委托。
- **R5b-6** 类改名/去别名(CalibrationSpec→InverseSpec;去 DemSim/MbdSystem)。

## 7. 待确认开问(Rui + Codex)
1. **Protocol(结构化)vs ABC(名义继承)**——本稿选 Protocol + capabilities()。同意?
2. **from_spec 集中 vs 分散**:保留 `forward.build` 派发 + 各域 `from_spec` 薄包(本稿),还是把 build 逻辑全搬进各域?
3. **事务式 step(prepare/candidate/accept/reject)现在做还是缓**:本稿缓到隐式耦合需求出现(v1 explicit loose 够用)。同意?
4. **adjoint_steady/adjoint_step 归 `fluid/` 还是 `coupling/`**(它是 CFD-DEM 定点,跨域)?
5. **capabilities() 的字段集**够不够驱动 agent 安全编排(尤其 coupling_fields 元数据)?
6. **R5b 是否拆成多个 PR/分支**(R5b-1..6 各一)还是一个大分支分阶段提交?
7. **CalibrationSpec→InverseSpec 改名时机**:并入 R5b-6,还是等 inverse 线稳定后单独做?
