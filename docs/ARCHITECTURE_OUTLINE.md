# SimTalks 架构关系大纲(DRAFT,待 Rui + Codex 确认)

> 目的:在画 SVG 前,先把**抽象之间的关系**理准。本文只讲"谁是谁、谁连谁",不展开实现。
> 触发:上一版图有两处错——(1) 几何/网格被画成只喂自研域;(2) Solver ABI 箭头只指 surrogate。
> 修正的本质见下:**接口家族 与 来源 是两根正交轴**。确认后并入 `docs/ARCHITECTURE.md` 并重画图。

## 1. 两根正交轴

**轴 A — 接口家族(三套独立契约,靠数据对象串联,互不继承)**
```
Geometry ──产出 Shape──▶ Mesher ──产出 Discretization──▶ Solver(ABI)
(形状)                  (剖分)                          (在离散上解物理)
```
- 三套是**对等的独立接口**;连接靠**数据对象**(`Shape`、`Discretization`),不是包含/继承。
- Solver ABI **不包含** Geometry/Mesher。

**轴 B — 来源(每个接口家族都可有这三种实现,正交于轴 A)**
- **native 自研**
- **external adapter 外部**(商业/开源黑盒)
- **learned 学习**(几何=生成式;求解器=surrogate;网格=未来 ML 剖分)

## 2. 家族 × 来源(这张表是关键,确认它)

| 接口家族 | native 自研 | external 外部 | learned 学习 |
|---|---|---|---|
| **Geometry** | parametric / CSG | CAD 导入(OpenCASCADE/Parasolid) | 生成式几何(AI) |
| **Mesher** | packing / voxel / 轻量 tet | Gmsh / Netgen / 商业 mesher | (未来 ML 剖分) |
| **Solver** | particle / solid / fluid / multibody | OpenFOAM / Abaqus / EDEM | surrogate(ROM/NN) |

→ 即:**"用外部" 不是求解器专属——导入几何、剖网格同样可走外部。** native/external/learned 横贯三家族。

## 3. 数据流(谁产谁、谁消费谁)

- `Geometry` 产出 **`Shape`** → `Mesher` 消费 Shape、产出 **`Discretization`** → `Solver.from_spec(spec, discretization)` 消费。
- `Discretization` 是 **Mesher↔Solver 的边界契约**(一等数据类型,版本化——见 §6 自适应)。
- **Solver ABI** 是 **Solver 家族三类 provider 共同实现的契约**(自研域 ✅ / 外部 adapter ✅ / surrogate ✅)——不是只 surrogate。

## 4. Discretization 喂给哪些 Solver(需确认的细节)

- **自研域**:必消费 Discretization。
- **外部 adapter**:**两种模式**——(a) 消费我们的 Discretization;(b) 自带网格(Abaqus 等内置 mesher)。**由 adapter 在 capabilities 里声明**走哪种。
- **surrogate**:多在隐空间/降阶,**通常不需要完整 Discretization**(声明 state_access=observable/none)。

## 5. 驱动 / 横切 / 基础设施(其余层,不变)

- **入口/编排**:`schema`(Scene⇄CalibrationSpec 孪生)· `forward` · `inverse` · `scheduler`;**只对三套接口编程**。
- **agent / MCP**:统一发现(`capabilities()`)与编排异构 provider。
- **fields 场**(thermal/EM):是 **FieldSolver**,绑定某 Solver 域的离散(横切 solver 域,不是独立物体域)。
- **coupling 耦合**:域↔域显式算子(物理域互不 import)。
- **core / io**:registry · scheduler · diagnostics · provenance;h5 · mesh · viz。

## 6. 唯一的"上游↔运行时"触点:网格自适应

- `Discretization` 做成**版本化对象**;Solver 求解中可发 `refine/remap` → 回调 **Mesher 接口**重剖 → coupler 更新映射版本。
- **Mesher 仍是独立接口,只是被运行时调用**,不混入 Solver ABI。

## 7. 护城河落在哪

- **agent-native 编排**:横贯所有家族 × 来源。
- **可微**:是一种**能力**,native solver/surrogate 持有;外部黑盒经 surrogate 取梯度。(几何/网格可微=前沿,native/generative 才有。)
- **战略**:深度(少数高价值可微闭环)> 广度(adapter/wrapper 数量)。

## 8. 待确认的开问(给 Codex + Rui)

1. §2 的"家族 × 来源"二维结构是否是正确的顶层组织方式?
2. §4 外部 adapter "消费我方离散 vs 自带网格"由 capabilities 声明——够不够?有没有"半带"(只带表面网格)的中间态要建模?
3. "learned" 作为 Mesher 的第三来源(ML 剖分)是现在就留位,还是过早?
4. surrogate 完全不碰 Discretization 是否成立?(若 surrogate 输出场量需映射回某离散做耦合,是否仍需一个轻量 discretization 引用?)
5. fields 是 Solver 家族的一个子类(FieldSolver),还是应作第四个接口家族?(本稿按子类。)
6. geometry/mesh 的"外部 adapter"和 solver 的"外部 adapter"是否共用同一套 `AdapterJob` 生命周期(prepare/launch/parse/license/version),还是各家族一套?
