# SimTalks 架构关系大纲(v3 — Codex 三轮评审已并入 · Rui 确认 2026-06-16)

> v2→v3 变更:① `CalibrationSpec → InverseSpec`(逆问题 ⊋ 标定,且对齐 inverse.py);② Discretizer 中文定为「离散器」;③ 视觉/关系:上游(Geometry+Discretizer)按"整合巨头"收敛、Solver 为深度护城河;数据契约统一为家族接口层(在三档 provider 之上);fields=Solver、coupling=离散间算子,二者都 consume Discretization。图见 `docs/architecture.svg`。④ 总图最终用词:来源三档标为 **自研 / 外部 / AI**（= native/external/learned，避免与"Agent 原生"撞词）;每个家族各有接口契约（**Geometry 接口 / Discretizer 接口 / Solver ABI**），均由三档来源实现;数据对象链 GeometryModel → Discretization → **求解结果**（State/Observables）。

> 目的:在画 SVG 前,把**抽象之间的关系**理准。本文只讲"谁是谁、谁连谁",不展开实现。
> v1→v2:经 Codex 跨模型评审 + Rui 拍板。两处命名定案:`Shape`→**`GeometryModel`**、family `Mesher`→**`Discretizer`**。
> 触发(v1):上一版图两处错——(1) 几何/网格被画成只喂自研域;(2) Solver ABI 箭头只指 surrogate。本质修正见 §1。
> 本文确认后并入 `docs/ARCHITECTURE.md`,据此重画 SVG。

## 1. 两根正交轴

**轴 A — 接口家族(三套独立契约,靠数据对象串联,互不继承)**
```
Geometry ──产出 GeometryModel──▶ Discretizer ──产出 Discretization──▶ Solver(ABI) ──▶ State/Observables
(形状+拓扑+标签)              (离散化;mesh 只是其一)              (在离散上解物理)
```
- 三套是**对等的独立接口**;连接靠**数据对象**(`GeometryModel`、`Discretization`),不是包含/继承。
- Solver ABI **不包含** Geometry/Discretizer。

**轴 B — provider class(每个接口家族都可有这三类实现,正交于轴 A)**
- **native 自研** · **external adapter 外部黑盒** · **learned 学习**
- ⚠️ Codex 修正:严格说 `learned` 是**方法**不是出身。底层元数据拆两维:**origin** = native/external,**method** = classical/learned/hybrid;capabilities 另带 differentiable/blackbox/licensed/stochastic 等标志。**图与日常叙述用"native/external/learned"三个常见档作直觉桶,类型系统里 origin/method 分开记。**

## 2. 家族 × provider class(这张表是关键)

| 接口家族 | native 自研 | external 外部 | learned 学习 |
|---|---|---|---|
| **Geometry** | parametric / CSG | CAD 导入(OpenCASCADE/Parasolid) | 生成式几何(AI) |
| **Discretizer**(原 Mesher) | packing / voxel / 轻量 tet | Gmsh / Netgen / 商业 mesher | ML 剖分(留位,未来) |
| **Solver** | particle / solid / fluid / multibody | OpenFOAM / Abaqus / EDEM | surrogate(ROM/NN) |

→ 即:**"用外部" / "用 AI" 不是求解器专属——导入几何、剖网格同样三来源。** native/external/learned 横贯三家族。

## 3. 数据流(谁产谁、谁消费谁)

- `Geometry` 产出 **`GeometryModel`**(不止形状:拓扑 · region · boundary tags · named selections · 参数 · 单位 · provenance——薄了后面 BC/coupling/mesh attribution 会断)。
- `Discretizer` 消费 GeometryModel、产出 **`Discretization`**(spatial support · DOF/basis · region/boundary tags · partition · quality · version · provenance · mapping;**不只是"网格"**)。
- `Solver.from_spec(spec, discretization)` 消费 Discretization,产出 **`State / Observables`**。
- **Solver ABI** 是 **Solver 家族三类 provider 共同实现的契约**(native ✅ / external ✅ / surrogate ✅)——**不是只 surrogate**。

## 4. Discretization 喂给哪些 Solver

- **native 域**:必消费 Discretization。
- **external adapter**:由 capabilities 声明消费模式(Codex:不止"消费我方离散 / 自带网格"两态,要显式枚举)——
  `accepts_full_discretization | accepts_surface_mesh(半带表面网格) | internal_mesh(自带 volume mesh) | returns_discretization | observable_only`。
- **surrogate**:discretization 访问级 **`none | reference | full`**(Codex 修正——纯隐空间=none;但要耦合/投影/可视化/回写场量就需 `reference`(轻量引用/basis/ref-domain)或 `full`。**不是"完全不碰"**)。

## 5. 驱动 / 横切 / 基础设施

- **入口/编排**:`schema`(Scene ⇄ **InverseSpec** 孪生;原 CalibrationSpec,因逆问题 ⊋ 标定还含设计/拓扑反演)· `forward` · `inverse` · `scheduler`;**只对三套接口编程**。
- **agent / MCP**:统一发现(`capabilities()`)与编排异构 provider。
- **fields 场**(thermal/EM):是 Solver 家族下的 **FieldSolver / PhysicsSolver**,**不作第四接口家族**;但**两态**——hosted(寄生宿主域离散,如接触导热)/ standalone(自带离散、作独立 solver 参与耦合,如独立 thermal/EM FEM)。Codex 修正:thermal/EM 常是会耦合的独立物理,不只寄生。
- **coupling 耦合**:域↔域显式算子(物理域互不 import)。需明确契约:`InterfaceMap · TransferOperator · ConservationPolicy · TimeCoupling`(已在 ARCHITECTURE.md 的 `coupling_fields` 元数据里——量类型/单位/参考系/守恒律)。
- **core / io**:registry · scheduler · diagnostics · provenance;h5 · mesh · viz。

## 6. 上游↔运行时触点:不止网格自适应

- `Discretization` 版本化;Solver 求解中可发 `refine/remap` → 回调 **Discretizer 接口**重剖 → coupler 更新映射版本。
- Codex 修正:**这不是唯一触点**——moving geometry / 接触磨损 / FSI 边界运动 / 拓扑优化 / 外部 solver 自重剖 都会在运行时改几何或离散。
- **Discretizer 仍是独立接口,只是被运行时调用,不并入 Solver ABI**。

## 7. 护城河落在哪

- **agent-native 编排**:横贯所有家族 × provider class。
- **可微**:是一种**能力**,native solver / surrogate 持有(◆);**外部黑盒梯度主路 = surrogate**(D4),但保留 adjoint / FD(debug)/ 厂商敏度 API / 明确不可微 等其他路径——不写死"只经 surrogate"。几何/网格可微 = 前沿(native/generative 才有)。
- **战略**:深度(少数高价值可微闭环)> 广度(adapter/wrapper 数量)。

## 8. 开问的决议(Codex + Rui)

| # | 开问 | 决议 |
|---|---|---|
| 1 | "家族 × provider class" 二维是否正确顶层组织? | ✅ **是**。但底层把 source 拆成 origin×method+capabilities,**不让 source 进接口继承层级**(source 是 provider metadata,不是 contract)。 |
| 2 | 外部 adapter 网格模式 capabilities 够不够?有"半带"中间态吗? | ✅ **够,但显式枚举**(见 §4 五态),半带表面网格是真实态。 |
| 3 | learned 作 Discretizer 第三来源现在留位还是过早? | ✅ **文档留位,代码暂不为 ML 剖分扩接口**——它仍服从 `GeometryModel→Discretization`,无需新 contract。 |
| 4 | surrogate 完全不碰 Discretization 成立吗? | ❌ **不成立**。改 `none/reference/full`(见 §4)。 |
| 5 | fields 是 Solver 子类还是第四家族? | ✅ **子类**(FieldSolver/PhysicsSolver),非第四家族;但显式支持 hosted/standalone 两态。 |
| 6 | geometry/mesh 的 external adapter 与 solver 的是否共用 AdapterJob? | ✅ **共用轻量 `ExternalJob` 生命周期 + provenance**(prepare/launch/parse/license/version),**artifact/input/output 细节家族内各定**。 |

**Codex 其余采纳点**:`Shape`→`GeometryModel`(加厚)、family `Mesher`→`Discretizer`、`Discretization` 作一等富对象、§6 软化、§7 软化、coupling 契约抬明。**未采纳**:把 origin/method/capabilities 拆成三根**图轴**(过度设计——图保持二维,三分只进元数据)。

## 9. SVG 画法(据此画)

3 列矩阵 = 横向数据流 `GeometryModel → Discretization → State/Observables`,纵向每列三档 provider(native/external/learned);**Solver ABI 横覆盖全部 3 类 solver provider**(不再只指 surrogate);◆ 标 differentiable(native + surrogate);ML 剖分用虚线框(留位);一条虚线表示运行时反馈(remesh/remap)。
