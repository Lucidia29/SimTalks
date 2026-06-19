# SimTalks 架构蓝图(agent-native · 多物理 · 可微 · 可接外部求解器)

> 状态:**2026-06-16 与 Rui 定稿的目标架构**,取代 06-11 版(其"单仓/域=子包/耦合一等公民/
> 网格边界=统一耦合接口/scheduler subcycling"骨架在此保留并扩展)。本轮新增:Solver ABI
> (能力分层)、外部求解器 adapter、surrogate/ROM 层、几何+网格上游层、fields 横切层、命名约定。
> Codex 跨模型评审已并入。这是后续**分阶段重构的蓝图**,非当前代码现状。北极星见 docs/SESSIONS.md;**可视化总图见 docs/architecture.svg**(关系大纲见 docs/ARCHITECTURE_OUTLINE.md)。

## 0. 愿景与护城河

SimTalks = **能驾驭任意求解器的 agent-native、可微多物理编排框架**。
- **护城河 = agent-native 编排 + 可微这一层**,不是求解器本身。
- **自研引擎**:轻量、有特色的若干物理域(不在每域和 Ansys/Dassault/Siemens 逐个 PK)。
- **外部求解器**:客户成熟/已采购的商业或知名开源求解器,经统一接口接入。
- **可微**:自研域原生 adjoint;外部黑盒经 **surrogate** 获得梯度(把护城河接到黑盒上)。

## 1. 架构原则

1. **单仓库、单 Python 包,物理域 = 子包**。耦合代码与两侧物理域原子化共演进(一次提交/一个门禁/
   一个版本);端到端可微要求自研域同处一个 Warp 计算图。多 session 并行靠 worktree+分支。
2. **耦合是一等公民**:物理域包**互不 import**,数据交换只经 `coupling/` 显式算子(违者 lint 拦截)。
   防"耦合代码涂抹在两侧求解器里"的行业通病。
3. **整合巨头,不重建**:CAD 内核(OpenCASCADE)、mesher(Gmsh/Netgen)、成熟求解器(OpenFOAM/
   Abaqus/EDEM)当 adapter 包进来;自研只做轻量/有特色的。该策略贯穿求解器、几何、网格三层。
4. **可微分层**:自研 = 原生 adjoint;surrogate = 学习/降阶且可微(黑盒梯度主路);**FD 仅 debug,
   不作逆问题主路**(DEM/CFD/外部 FD 贵+噪+不可复现)。
5. **agent-native**:每个求解器/几何/网格机器可自描述(`capabilities()` + `spec_schema()`),agent 统一
   内省与编排异构(自研/外部/surrogate)组件。
6. **网格边界 = DEM 与一切固体类物理的统一耦合接口**:FEM/MBD 对颗粒都是"会动的表面"(顶点驱动下行
   + 接触力回馈上行);流体是异构耦合(P2G/G2P 场交换)。

## 2. 分层包结构(目标)

```
simtalks/
│  ── L0 几何 / 网格(上游 setup;native + adapter)──
├─ geometry/   形状来源,实现 Geometry 接口
│   ├─ import/        外部 CAD(STEP/IGES/STL,via OpenCASCADE adapter)
│   ├─ parametric/    参数化/CSG(box/clump/screw…)
│   └─ generative/    生成式 AI(文本→几何 / 生成式设计)   ← AI 几何浪潮接入点
├─ mesh/       离散化:Geometry → 求解器离散(Discretizer 接口;mesh 只是离散的一种)
│   ├─ native/        颗粒堆积(DEM)、voxel(MPM)、轻量 tet
│   └─ adapters/      Gmsh / Netgen / 商业 mesher
│
│  ── L1 入口 / 编排(框架公开面;只对 Solver ABI 编程)──
├─ schema.py   Scene + InverseSpec(正/逆 孪生 schema)
├─ forward.py  正向求解(run_scene → 多域编排/分派)      [原 runner.py]
├─ inverse.py  逆向求解(run_calibration / compute_gradient) [原 calibration.py]
├─ mcp_server.py  agent/MCP 接口
│
│  ── L2 求解器 ABI ──
├─ core/solver.py  Solver 基 + 能力协议(见 §4)
│
│  ── L3 求解器提供方(三类,均实现 Solver ABI,可互换/混搭耦合)──
├─ particle/   DEM:engine(class DEMSolver)· generate · psd · edem_import · diff · adjoint
├─ solid/      FEM/MPM:fem_explicit · mpm · topopt · fem_diff · adjoint
├─ fluid/      CFD:mac · poisson · two_phase · adjoint
├─ multibody/  MBD:system · kernels · diff · adjoint
├─ adapters/   外部黑盒:openfoam · abaqus · edem …(实现 Solver ABI 能力子集)
├─ surrogate/  学习/降阶:NN 替身 · ROM(POD/Galerkin);通常可微 → 黑盒梯度主路
│
│  ── L4 横切(场 + 耦合)──
├─ fields/     场物理求解器(寄生宿主域离散):thermal · electromagnetic …
├─ coupling/   显式算子:particle_fluid · particle_solid · particle_multibody · 电-热-变形 · fluid_solid(远期)
│
│  ── L5 基础设施 ──
└─ core/ (plugins · domain · scheduler) · io/ (h5io · meshio · viz)
```

## 3. 命名约定(成文)

1. **域包名 = 物理域(单数)**:`particle` / `solid` / `fluid` / `multibody`。
2. **场 = `fields/<场>`**(横切,非域):`thermal` / `electromagnetic`。判据:**域自带物体,场寄生在某域离散上解一个场 PDE**。
3. **域内模块 = 方法/组件描述名**:`fem_explicit` · `mpm` · `mac`。
4. **主求解器类 = `<方法>Solver`**:`DEMSolver`(particle)· `MPMSolver`/`FEMSolver`(solid)· `MACSolver`(fluid)· `MBDSolver`(multibody)。**去掉 "Sim"**。
5. **公开 API 从域包根暴露**:`from simtalks.particle import DEMSolver`。
6. **正/逆对称**:`forward.py` / `inverse.py`(镜像 Scene / InverseSpec 孪生 schema)。
7. **耦合 = `coupling/<域A>_<域B>.py`**,域名固定字母序(`particle_fluid`,非 `fluid_particle`)。
8. **可微归域**:每域内自带 `diff.py`/`adjoint.py`(域 = 正向+梯度自洽);中央 `adjoint/` 解散进各域;跨域逆编排留 L1 `inverse.py`。

## 4. Solver ABI —— 能力分层(经 Codex 修订)

**不做"扁平接口、四类都假装实现全套"**(会逼外部/surrogate 假装它们做不到的语义)。一个 Solver 基
+ 可组合能力协议,实现者只实现能做的,`capabilities()` 广播,coupler/forward/inverse 据此适配。

```python
class Solver:                 # 基:人人必备
    @classmethod
    def from_spec(cls, spec, *, device=None) -> Solver
    def capabilities(self) -> dict     # 机器可执行:state 访问级 · 单位 · cadence · 可微模式
                                       #   · device/precision/determinism · 支持的 BC/载荷
    @classmethod
    def spec_schema(cls) -> dict       # 接受 spec 的 JSON schema
    @property
    def time(self) -> float
    def observe(self, name) -> scalar|field

class SteppableSolver(Solver):         # 事务式推进(隐式耦合迭代/回滚/失败恢复)
    def preferred_dt(self) -> float
    def prepare_step(self, t, dt)
    def advance_candidate(self, dt)    # 试探推进(可被 reject 重算)
    def accept_step(self) ; def reject_step(self)    # rollback:Aitken 松弛/FD/line-search 的前提
    def supports_reiteration(self) -> bool           # false → 只能 explicit loose coupling

class CoupledSolver(Solver):           # 分区耦合 + 富元数据
    def interface(self) -> Interface
    def coupling_fields(self) -> list[FieldSpec]     # 每场带:位置(node/face/particle)· 量类型
                                       #   (displacement/force/traction/heat_flux/temperature/source)
                                       #   · 单位 · 参考系 · 时刻语义(t_n/t_{n+1}/midpoint)
                                       #   · 守恒律(conservative/intensive/extensive)· 符号
    def read_coupling(self, field, data, time_tag, iteration)
    def write_coupling(self, field, time_tag, iteration) -> array
    def coupling_norms(self) -> dict   # 隐式耦合收敛判据

class RestartableSolver(Solver):       # checkpoint 一等公民(外部=文件式;逆问题必需)
    def state_access(self) -> "full|restart|observable|none"
    def checkpoint(self, kind="restart|adjoint|lightweight") -> CheckpointRef
    def restore(self, ref)
    def get_state(self) / set_state(self, s)         # 通用命名数组容器(异构;按 state_access 分级)

class DifferentiableSolver(Solver):    # 仅自研域/场/surrogate
    def parameters(self) -> dict ; def set_parameters(self, p)
    def compute_gradient(self, objective, wrt) -> dict

class ExternalSolver(Solver):          # 外部黑盒的时间语义
    def advance_to(self, t) ; def next_output_time(self) -> float ; def can_step(self, dt) -> bool

class FieldSolver(Solver):             # 场物理:hosted(寄生宿主域离散)或 standalone(自带离散)
    def bind(self, host_discretization, host_state_view)   # hosted:thermal/EM 绑到 solid/particle 离散
                                                           # standalone:从 Discretizer 取自有离散,作独立 solver 参与耦合
```

**四类实现画像**:
- 自研域 = Steppable + Coupled + Restartable(full)+ Differentiable。
- 场(thermal/EM)= 上 + FieldSolver(bind 宿主)。
- 外部 adapter = Steppable(advance_to)+ Coupled(按 output cadence)+ Restartable(file)+ External;**不**实现 Differentiable(`differentiable=false`)。
- surrogate = Steppable(latent)+ Differentiable + 声明 **validity domain / 不确定性 / 外推标志** + **discretization 访问级 `none|reference|full`**(纯隐空间=none;需投影/可视化/回写场量=reference 或 full)。

### 6 个关键决策(Codex 修订版)
- **D1 耦合 v1 = 分区交错** + 事务式 step(prepare/candidate/accept/reject)+ 收敛契约。Monolithic(组装残差/Jacobian)= 自研-only、未来(外部黑盒做不到)。
- **D2 State 通用命名数组 + 访问分级**(full/restart/observable/none),不假设人人暴露全状态。
- **D3 跨离散映射由 coupler 做**;但场带**量类型元数据** → 支持守恒投影,非匹配网格上力/能不丢。
- **D4 可微 = per-solver**;穿耦合的 coupled adjoint = 自研-only、未来;**外部/昂贵的梯度主路 = surrogate**,FD 仅 debug。
- **D5 时间**:coupler 选 dt(各 `preferred_dt` 最小或子循环);外部经 `advance_to`/`can_step` 表达自有节奏。
- **D6 capabilities 机器可执行**(非布尔):驱动 agent 安全编排异构组件。

## 5. 耦合机制(三件,保留自 06-11)

**① 时间编排(core/scheduler + D5)**——各域时标天然错位(DEM ~1e-6s,CFD ~1e-4s,MBD/FEM 居中),
主循环 subcycling;coupler 取各 `preferred_dt` 编排子步:
```
for CFD 宏步:
    fluid.step(dt_f);  G2P:流体速度/压力梯度 → 颗粒曳力
    for i in N 子步:  particles.step(dt_p)        # MBD/FEM 以自身节奏穿插
    P2G:空隙率 ε、动量反作用 → 流体源项(半隐式 Patankar)
    边界同步:MBD/FEM 表面位移 → 网格边界顶点;接触力 → 节点/体
```
**② 显式交换算子(coupling/)**——每耦合对一个模块,只做三件:读两侧状态、算交换量、写回。
**禁止藏物理模型**(曳力闭合是 `particle_fluid` 的"模型参数",是 inverse 可微标定的对象)。
**③ 统一 Scene**——一个 JSON 声明所有域+场+耦合;forward 由单域执行器升级为多域编排器;agent 面不感知域增加。

## 6. 几何 + 网格(L0)——三套独立接口,均 native/external/learned 三来源

接口家族(Geometry/Discretizer/Solver)与来源(native/external/learned)是**两根正交轴**:
"用外部""用 AI"不是求解器专属,几何与离散同样三来源(关系详见 `docs/ARCHITECTURE_OUTLINE.md`)。

- **Geometry 接口** → 产出 **`GeometryModel`**(不止形状:拓扑 · region · boundary tags · named selections · 参数 · 单位 · provenance;薄了后面 BC/coupling/mesh attribution 会断)。来源:native(parametric/CSG)· external(OpenCASCADE/Parasolid 导入)· learned(生成式几何)。`representation`(brep/tessellated/sdf)· `bounds`/`contains`/`sample_surface`。
- **Discretizer 接口**(原 Mesher;mesh 只是离散的一种)→ 消费 GeometryModel、产出 **`Discretization`**(spatial support · DOF/basis · region/boundary tags · partition · quality · version · provenance · mapping)。`discretize(geom, target="tet|hex|particles|voxel|fluid_mesh") -> Discretization`;来源:native(颗粒堆积/voxel/轻量 tet)· external(Gmsh/Netgen)· learned(ML 剖分,留位)。
- **Discretization 喂给谁**:native 域必消费;外部 adapter 由 capabilities 声明模式 `accepts_full | accepts_surface(半带表面网格) | internal_mesh | returns_discretization | observable_only`;surrogate 按 `none|reference|full`。
- 管线:**Scene 几何块 → geometry/ → mesh/ → Discretization → Solver.from_spec**。同一 GeometryModel 可剖成不同域的离散。
- **运行时反馈**:Discretization 版本化;Solver 求解中可发 `refine/remap`,coupler 回调 Discretizer 重剖。**这不是唯一上游↔运行时触点**——moving geometry / 接触磨损 / FSI 边界运动 / 拓扑优化 / 外部自重剖 都会在运行时改几何或离散。**Discretizer 仍是独立接口,只是被运行时调用,不并入 Solver ABI**。

## 7. 所有权与纪律

- 物理域子包归属各负责人;**X-与-颗粒的耦合算子归 X**,接口改动经架构(A 流)评审。
- 物理域之间禁止 import;lint 门禁拦截。每子包自带 V&V(tests/ 分目录),全量回归是合并闸门。
- 可微不是域:它是横切能力(DifferentiableSolver 协议 + adjoint 归域)。

## 8. 迁移(分阶段;每阶段单独全量回归 + GPU 实测)

⚠️ 全量重组 churn 极大(~每个 import 都动),**必须分阶段,别一次掀翻**。建议序:
1. **particle/ 包**:sim.py→particle 包、`DemSim`→`DEMSolver`、收编 generate/psd/diff/edem_import(~74 import 面)。
2. **正/逆改名**:runner→forward、calibration→inverse。
3. **横切层**:fields/(thermal 归位)、io/。
4. **multibody/**:并 mbd + mbd_diff;adjoint 解散进各域。
5. **Solver ABI**:抽 `core/solver.py` 能力协议,各域实现;forward/inverse/coupling 改为对 ABI 编程。
6. **adapters/ + surrogate/ + geometry/ + mesh/**:新层,按需逐个落地(每个外部求解器/几何来源一个 adapter)。

**当前↔目标差距(2026-06-19 更新)**:§8 迁移 **1–5 已完成**——顶层散落文件全部域化(particle/solid/
fluid/multibody/fields/io/core/coupling),`DemSim→DEMSolver`、`runner→forward`、`calibration→inverse`、
`mbd→multibody`、`CalibrationSpec→InverseSpec` 改名+别名清除完毕;Solver ABI 基石(`core/solver.py`)落地,
**particle/multibody 两域已采纳**(capabilities/from_spec/observe/advance),有 `tests/test_solver_abi.py`
护契约;`import simtalks` 已懒化、不拉 Warp。**未完成**:① fluid/solid/fields 接 ABI(fluid 是稳态、需
SteadySolver 协议);② coupling 仍是旧式 DEM hook,未按 capabilities 派发;③ 可微两套结构(inverse 的
family registry 与 Solver ABI 的 GradientProvider)未收敛、GradientProvider registry 未建;④ **顶层 forward
仍 DEM-centric**(Scene 只有颗粒字段),通用 MultiPhysicsEngine 未起;⑤ §8 第 6 项 adapters/surrogate/
geometry/mesh 新层未落地。**这些按真实用例(如散热 CHT demo)驱动,不空想先建。**

---
**Provenance**:本蓝图出自 2026-06-16 Rui↔Claude 架构讨论 + Codex 跨模型评审(Solver ABI 能力分层、
事务式 step、checkpoint 一等公民、耦合场元数据、surrogate 为黑盒梯度主路)。相关:`docs/DEM_CAPABILITIES.md`、
`docs/MPM_PLAN.md`、`docs/VISION_agent_native_multiphysics.md`、`docs/SESSIONS.md`。
