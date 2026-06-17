# R5b 落地设计 —— Solver ABI + 可微归域 + 去别名(v2,Codex 评审已并入)

> 状态:**v2 DRAFT,待 Rui 最终确认**(2026-06-16)。v1 经 Codex 跨模型评审(grounded 核对了 forward.build /
> DEMSolver / Coupler / fluid step 签名 / adjoint 入口),结论"有条件同意",关键修正已并入本稿(见标注 ⟦Codex⟧)。
> R1–R5a(机械域重排 + 去 shim)已合并 main 并推送。R5b 评审通过后再动代码,**拆多个小 PR,每步全量门禁**。

## 0. 一句话
给现有各域求解器**罩一层统一 ABI(能力发现 + 可组合协议)**,**适配而非重写**;中央 `adjoint/` **解散归域**;
清掉 R5a 暂留的类别名。**核心原则:先把"agent 能安全发现、选择、拒绝组合 provider"做扎实——不急着把所有 solver 伪装成同一对象。**

## 1. 现状 ↔ ABI gap(grounded)
- 各域 solver ad-hoc API:`DEMSolver.step(dt)`/`set_state`/`get_state`/`save`/`load`/`register_coupler`/`add_field`;无 `from_spec/capabilities/observe`。
- 造 solver 集中在 `forward.build(scene)`——但它**不只造 DEMSolver**,还处理 sources/injectors/output/dt(⟦Codex⟧:别把这堆 orchestration 搬进 solver 构造器)。
- 耦合走 `Coupler.update(sim,dt)`,且 `Coupler.register()` 有 device guard / owned-mesh / double-write 防护(运行时安全约束)。
- 可微 = 独立 backend:`adjoint_dem.dem_adjoint_grad(scene,theta)` 等 + diff forward(`particle/diff.py`)。**production `step()` 不是可微 tape**。

## 2. ABI 形态(关键决策,Codex 修正后)
**主张:`typing.Protocol`(结构化)+ `capabilities()` 返回 typed/versioned 模型。编排层查 capabilities(机器可执行),不靠 isinstance。**

⟦Codex 修正 1⟧ **capabilities 必须 typed/versioned,不能裸 dict**(用 Pydantic/TypedDict + `abi_version`)。字段集需扩到足以让 agent 安全编排:
```python
# simtalks/core/solver.py
class Capabilities(BaseModel):
    abi_version: str
    domain: str; method: str
    spec_schema_version: str
    steppable: bool; supports_reiteration: bool = False; can_rollback: bool = False   # ⟦Codex 修正 6⟧ 显式标记
    preferred_dt: float | None; dt_range: tuple[float,float] | None; cadence: str | None
    state_access: Literal["full","restart","observable","none"]; restart_fidelity: str
    differentiable: Literal["none","native_adjoint","surrogate"]
    device: str; precision: str; deterministic: bool
    coupling_fields: list[FieldSpec]        # 见下
    observables: list[ObservableSpec]       # ⟦Codex 修正 5⟧
    supported_bc: list[str]; supported_loads: list[str]
    cost_hint: str | None; failure_modes: list[str]
    validity_domain: dict | None; uncertainty: dict | None   # surrogate 用

class FieldSpec(BaseModel):     # 耦合场元数据(只读声明)
    name: str; location: str; quantity: str; unit: str; frame: str
    direction: Literal["read","write","bidir"]; shape: tuple; dtype: str
    time_tag: str; conservation: Literal["conservative","intensive","extensive"]; sign: str
    discretization_binding: str | None

class ObservableSpec(BaseModel):    # ⟦Codex 修正 5⟧ 避免 agent 把昂贵 readback 当热路径
    name: str; unit: str; shape: tuple; location: str
    host_readback: bool; needs_sync: bool; time_tag: str; diagnostic_only: bool
```
协议(结构化):
```python
class Solver(Protocol):
    @classmethod
    def from_spec(cls, spec, *, device=None) -> "Solver": ...
    def capabilities(self) -> Capabilities: ...
    @classmethod
    def spec_schema(cls) -> dict: ...
    @property
    def time(self) -> float: ...
    def observe(self, name: str): ...           # 受 ObservableSpec 约束
class SteppableSolver(Protocol):
    def preferred_dt(self) -> float: ...
    def advance(self, dt: float) -> None: ...    # ⟦Codex 修正 4⟧ 各域真实 wrapper,非 step 机械别名
    # 事务式 prepare/advance_candidate/accept/reject:缓实现,但 can_rollback/supports_reiteration 现在就声明
class RestartableSolver(Protocol):
    def state_access(self) -> str: ...
    def checkpoint(self, kind="restart"): ...    # ⟦Codex 修正 7⟧ 区分:文件式 save/load(返回新实例)≠ instance-level restore/lightweight snapshot(rollback 用)
    def restore(self, ref): ...
class FieldSolver(Protocol):
    def bind(self, host_discretization, host_state_view): ...
# 可微不在 solver 上,见 §4。外部黑盒 ExternalSolver(advance_to/...)R6 才有实例。
```

## 3. 各域适配(最小改动,Codex 修正后)
| Solver | 协议 | 关键注意 |
|---|---|---|
| **DEMSolver**(particle) | Steppable+Restartable(full) | `advance(dt)` 包 `step(dt)`;`from_spec` 包 forward.build 的 DEM 分支;补 capabilities/observe |
| **MACSolver/TwoPhase**(fluid) | Steppable+Restartable | ⟦Codex 修正 4⟧ **fluid 单独处理**:`step()` 用内部 `self.dt`、参数是 pressure tol → `advance(dt)` 要 assert/update `self.dt`,否则语义错配 |
| **MPMSolver/FEMSolver**(solid) | Steppable+Restartable | 同 DEM 手法 |
| **MBDSolver**(multibody) | Steppable+Restartable | 同 |
| **FieldSolver**(fields/thermal) | Field+Steppable | `bind()` 规范化 |
| **Coupler**(core/couplers) | ——**不鸭子化** | ⟦Codex 修正 3⟧ 保留 nominal class + 现有 guards;ABI 只声明 `coupling_fields` 元数据,**不改 `Coupler.update()` 执行模型** |

## 4. 可微归域(Codex 修正:GradientProvider,不挂 solver)
⟦Codex 修正 2⟧ **可微保持 backend 独立**,经 `GradientProvider` adapter 暴露给 ABI——**不**给 production `DEMSolver` 加 `compute_gradient`(那会暗示当前 step 可微,实则不是)。
- 中央 `adjoint/` 解散:`adjoint_dem`→`particle/adjoint.py`、`adjoint_fem`→`solid/adjoint.py`、`adjoint_mbd`→`multibody/adjoint.py`、`adjoint_steady`+`adjoint_step`→`fluid/adjoint.py`(围绕 `TwoPhaseFluid3D.step()`)。
- 新增 `GradientProvider` registry:`{domain/observable → backend}`;`inverse` 经它取梯度。
- **未来**真正跨 DEM state + P2G/G2P 的 coupled fixed-point adjoint → `coupling/fluid_dem_adjoint.py`(现在不做)。
- D4 不变:外部/昂贵梯度主路 = surrogate;FD 仅 debug。

## 5. 去别名(R5a 暂留)
- `CalibrationSpec → InverseSpec`(public schema/API churn)+ 短期 `CalibrationSpec = InverseSpec` 别名。
- 去 `DemSim/MbdSystem` public 别名:先迁内部引用 + 加 deprecation warning,再删。

## 6. 拆 PR(⟦Codex⟧ 必须多 PR,一个大分支无法定位回归;每步全量门禁)
- **R5b-0** 新增 `core/solver.py`:versioned `Capabilities`/`FieldSpec`/`ObservableSpec` + Protocols,**不改任何行为**。
- **R5b-1** DEM 试点:`advance(dt)`/`capabilities()`/`observe()`/checkpoint wrapper;**不碰 forward**。
- **R5b-2** 抽 `forward.build` 内 DEM factory;`forward` 仍是唯一编排入口。
- **R5b-3** 适配 fluid/solid/multibody/fields(**fluid 的 `advance(dt)` 语义单独处理**)。
- **R5b-4** coupling 元数据(`coupling_fields`)**只读落地**,先不动 `Coupler.update()` 执行模型。
- **R5b-5** adjoint 归域(保留兼容 import)+ `GradientProvider` registry。
- **R5b-6** `CalibrationSpec→InverseSpec`(单独 PR)。
- **R5b-7** 去 `DemSim/MbdSystem` 别名(先内部迁移 + deprecation)。

## 7. 开问的决议(Codex 推荐;待 Rui 确认)
1. Protocol vs ABC → **Protocol + typed capabilities**(capabilities 用 Pydantic,非裸 dict)。
2. from_spec 集中 vs 分散 → **forward 保留编排 + 各域薄 factory**(build 含 sources/injectors/output/dt,不宜全搬进 solver)。
3. 事务式 step → **缓实现,但现在就声明 `can_rollback=False/supports_reiteration=False`**(否则 agent 误排 implicit loop)。
4. adjoint_steady/step → **现归 `fluid/adjoint.py`**;未来真正 coupled DEM-CFD adjoint 才进 `coupling/`。
5. capabilities 字段 → **不够,已扩**(见 §2:abi_version/spec_schema/dt_range/field 方向·shape·dtype·location/discretization 绑定/validity/cost/sync/failure_modes/restart_fidelity/surrogate 边界)。
6. 多 PR vs 大分支 → **必须多 PR**(R5b-0..7)。
7. CalibrationSpec 改名时机 → **R5b-6,单独 PR**(与 ABI 无强依赖,先稳 inverse dispatch)。

**Rui 待拍板**:以上决议是否全采纳?是否现在开 **R5b-0**(只加 `core/solver.py` 的 models/Protocols,零行为变更,最安全的第一刀)?
