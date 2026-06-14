# 网格边界力回馈接口设计（mesh ⇄ particle 双向耦合）

> A 流架构裁决，2026-06-11。D 流力回馈接口请求的回应。
> 基调见 docs/ARCHITECTURE.md（"网格边界 = DEM 与一切固体类物理的统一耦合接口"）。
> 经 3 路独立设计 + 对抗验证（pressure-test）综合。

## 0. 结论与裁决（TL;DR）

- **接口概念批准**：mesh body = 动力学化边界。下行（body pose → 网格顶点）+ 上行
  （接触 wrench → body force/torque）。复用现有三角网格接触机制，不另起炉灶。
- **D 提案的 atomic-add 反作用 wrench 累加 —— 否决** ❌。atomic scatter 破坏位级确定性
  （T0-16，护城河之一）且敌对 Warp autodiff（E-1/E-9，护城河之二）。全 sim.py 唯一的
  `atomic_add` 是无关的 removed 计数器（line 765）；接触力路径零原子，这是确定性的根因。
- **强制改为 atomic-free 设计**：把"多颗粒 → 单体"的 scatter-reduce **反演 clump_reduce**
  （sim.py 593-615，已验证确定性 + tape-safe 的"多成员 → 单团簇"模式）。每个接触线程
  只写**自己独占的 cell**（用既有 history slot k 作键），再由独立 kernel 定序 gather。
- **代价**：内存（1e6 颗粒端 ~600MB），换确定性 + 可微。MBD 设备工况（~1e4 颗粒）成本可忽略。

---

## 1. 背景

simtalks 已有成熟三角网格边界接触（wp.Mesh 最近点 + 接触历史 + 多网格；sim.py 316-340），
网格按**规定刚体运动**移动（vel/omega/pivot），质量无穷大——颗粒对网格的反作用被丢弃。
D 流要把网格变成**动力学体**：

- **上行**：每体总接触 wrench `F_b = -Σ_i f_contact(i,b)`，`T_b = -Σ_i (cp_i - pivot_b) × f_contact(i,b)`，喂给 MBD/FEM 积分器。
- **下行**：每步用 body pose（刚体：pos+quat；FEM 后续：节点位移）驱动网格顶点，refit BVH。

## 2. 红线：为什么否决 atomic-add

| 护城河 | atomic-add 的破坏 |
|--------|-------------------|
| **位级确定性（T0-16）** | atomic 求和顺序不定 → fp32 非结合律 → 同 seed 双跑不再 bitwise。整个无原子架构（固定槽位）正是为避免此。 |
| **端到端可微（E 流）** | atomic 是 read-modify-write 共享态，E-1 列为 CRITICAL 天敌；且 reduce 若走 host（`.numpy()` 求和）则 E-9/G-1 断图。 |

D 的成本顾虑（"不想在 FieldPlugin 里重算接触"）是**对的**——下面的设计同样只算一次接触力，
但用 atomic-free 的方式回收反作用，两全。

## 3. 上行机制（atomic-free，反演 clump_reduce）

### Stage 1 — 接触核内写自有 cell（唯一热核改动，register-neutral）
mesh 分支（sim.py 317-340）已算出 `ft`（颗粒受的 wrench）、`cp`（世界接触点）、`k`
（`find_or_claim_slot(i, MESH_PARTNER - mesh_i)` 给的槽位）。**复用这个 (i,k)**，紧接 fi/ti 累加后写：

```python
if couple_on != 0 and k >= 0:
    mw_force[i, k] = -wp.spatial_bottom(ft)   # 体受的反作用力 = -颗粒受力（世界系）
    mw_point[i, k] = cp                        # 世界接触点（力臂原点；存点不存力矩）
```

- **存力 + 点，不存预烘焙力矩**：让 gather 用**当步活的 pivot** 形成 `(cp - pivot_b) × f_react`。
  这把 sim.py（physics-agnostic）与 body-frame 选择（coupling/）解耦，且 `cross(cp - pv, fr)`
  先减 pivot 再叉乘，天然规避远离原点体的 fp32 抵消（world-origin 力矩会灾难性抵消）。
- 写的全是第 i 行 → 与既有 `f[i]=fi` 同样 write-once，无原子。两条写复用已在寄存器的
  `ft/cp/k` → **零新寄存器、零新数学、P-P 热路径零新分支**。mesh 分支本就是冷的低占用路径。

### 槽位清零放在 prune_slots（关键优化，护住热核）
槽位从 mesh 接触回收为 P-P 接触时，残留反作用必须清。**不在 compute_forces 入口 blanket-zero**
（那是 192MB/步写流量砸在最该保护的热核上，且随 n 而非 mesh 接触比例增长）。而是在
`prune_slots`（sim.py 124-127，本就遍历每个 (i,k) 清 xi_t/th_r）处加一行 `mw_force[i,k]=0`——
几乎免费，彻底移除热核的 blanket-wipe。

### Stage 2 — 两段式定序 gather（镜像 clump_reduce）
"多颗粒 → 单体" = "多成员 → 单团簇"（sim.py 593-615）的镜像，直接继承其确定性 + tape 证明：

1. **per-particle staging kernel**（dim=n，每线程独占第 i 行）：循环自己的 k_slots，把每个
   mesh 槽的反作用按 `ids[i,k] → mesh → mw_body[mesh] = b` 累加进 `stage_f[i, b]` / `stage_t[i, b]`
   （torque 用 `cross(mw_point[i,k] - pivot[b], mw_force[i,k])`）。写自有行，无原子。
2. **per-body column-sum kernel**（dim=n_body）：线程 b 按**升序 i** 求和 `stage_*[·, b]` →
   `b_force[b]`、`b_torque[b]`。定序 → bitwise。

输出 `b_force/b_torque` 是**设备 wp.array**（G-1：主循环零 host readback），供 coupling/ 取用。

### 多体：自然分槽，不丢
颗粒接触 >1 体时用 >1 槽（每 mesh 一个 distinct partner id），每体反作用落各自 (i,k) cell：
- 同体的两 mesh → staging 同列相加；不同体 → 不同列。**不丢、不重复**。
- 唯一失效：history 槽溢出（k_slots=16 满）。单球物理上不可能同时触 16 个 distinct 体；
  若采内存优化的 k_mesh_slots=4 预算则需在 mesh 槽 claim 返回 -1 时**报警**（debug 计数器，
  per-particle bool，无原子）——满足"无静默截断"，不靠默默降级。

## 4. 下行机制（复用 advance_mesh_points）

`advance_mesh_points`（sim.py 681-698）是**闭式刚体运动、设备端、无 host 往返、无增量漂移**
（`p = pivot0 + disp + R(theta,axis)(p0-pivot0)`）。MBD 只需把 axis/theta/disp **改由 body pose
提供**（替代 host 运动时钟），refit + BVH 管线不动。需加 **driven-mesh mask**，让 `_advance_meshes`
跳过 coupler 拥有的 mesh（避免两个运动源打架）。

### ⚠️ 必须补的缺口：mesh 速度表的设备端更新
现状 `_advance_meshes`（sim.py 1295-1302）每次平移用 `wp.array(pivs, ...)` 从 **host numpy
重建** mesh_pivots；`_sync_mesh_arrays` 全 host。对每步变 pose/vel 的动力学体，刷新
`mesh_vels/omegas/pivots` 走此路 = **value-path 上的每步 host 往返**（mesh 速度 → vmesh
sim.py:327 → 下步接触力 → 梯度）。**必须新增设备 kernel 从 body state 更新这三张表**，
否则可微性主张不成立（这是 atomic-free reduce 之外，本接口对 sim.py 的第二处必要改动）。

## 5. 耦合循环（staggered，诚实标注）

```
每步（或 MBD 子步）:
  compute_forces → 每颗粒 f/tq + mw_force/mw_point（自有 cell 写）   [既有 + 2 行]
  for c in self._couplers: c.update(sim, dt):                        [coupling/]
      staging + reduce → b_force/b_torque（设备）
      MBD/FEM integrate body（revolute/prismatic/driver + 接触 wrench）
      body pose → axis/theta/disp → advance_mesh_points → refit BVH
      device kernel: body state → mesh_vels/omegas/pivots
  _advance_meshes 跳过 driven mesh
```

**这是显式单向-每步（staggered/loose）耦合**：体感受本步 wrench，网格下步才动 → 一步滞后。
刚性显式 DEM 小 dt 下没问题；**极轻体 / 刚性 FEM 耦合稳定性不保证**，可能需 subcycling 或
隐式 MBD 子步——出本设计范围（FEM M3 真问题，届时再议）。

## 6. sim.py 写窗口（A 拥有，最小，physics-agnostic）

sim.py 只学会"每 mesh 槽的反作用力 + 点"（纯颗粒侧 observable），**不出现 body/mbd/fem 字样**：

1. `compute_forces` 签名 +3 参：`couple_on: int`、`mw_force: wp.array2d(vec3)`、`mw_point: wp.array2d(vec3)`；mesh 分支 +2 写（§3）。
2. `prune_slots` +1 行：`mw_force[i,k]=0`（§3 槽位清零）。
3. `DemSim.__init__`：`self._couplers=[]`；mw_force/mw_point **惰性分配**（注册 coupler 时才建，非耦合跑零成本）。
4. `DemSim.step`：传 `couple_on=(1 if self._couplers else 0)` + 两数组进 compute_forces；
   post_integrate 之后、`_advance_meshes` 之前插 `for c in self._couplers: c.update(self, dt)`；driven-mesh mask。
5. `register_coupler(coupler)` 方法（**镜像 attach_plugin**）：惰性分配 mw、append、标记 owned mesh 为 driven。
6. **新增设备 kernel**：从 body state 更新 mesh_vels/omegas/pivots（§4 缺口）。

合计 ~3 kernel 参 + 1 行 prune + 2 行 mesh 分支 + 2 数组 + 1 list + 1 step 循环 + 1 注册法 + 1 设备 kernel。
其余（mw_body 映射、staging tile、reduce、advance-from-pose、MBD 桥）全在 coupling/ 与 mbd/。

## 7. Coupler ABC（镜像 FieldPlugin，统一扩展点）

复用已祝福的 `_plugins` / post_force / post_integrate 模式（core/plugins.py）。新增 `core/couplers.py`：

```python
class Coupler:                       # 类比 FieldPlugin
    owned_meshes: list               # 本 coupler 驱动的 mesh 索引（_advance_meshes 跳过）
    def register(self, sim): ...     # 惰性建 mw 数组、建 mesh→body 映射
    def update(self, sim, dt): ...   # collect（reduce wrench）→ integrate body → apply（pose→verts→refit→vel tables）
```

body/MBD/FEM 严格在 coupling/ 与 mbd/。这让 sim.py 对耦合无知，且不发明新机制。

## 8. 可微性映射（E 流天敌清单 docs/diff_feasibility.md）

| E 项 | 对本接口的含义 |
|------|----------------|
| E-1/E-2（CRITICAL，状态/历史原地 RMW） | 本接口**不新增** RMW：mw_* 每步 fresh 写自有 cell。但端到端 diff 窗口**继承**前向接触核既有的 history-RMW 天敌——非本接口引入，标定时需 E 的 double-buffer/freeze 纪律。 |
| E-4（BVH refit 原地） | 下行每步 refit。diff 窗口内须按 E 处方冻结 BVH。前向/MBD 不受影响。 |
| E-9 / G-1（零 host readback） | reduce 全设备 kernel，wrench 出为设备 wp.array。**§4 的 mesh 速度表设备 kernel 是 G-1 合规的硬要求**。为护可微，MBD 积分器最终也应设备化（M3 前 host 可接受）。 |
| E-11（mesh_query 对顶点无梯度，face 切换 kink） | 对 **mesh 顶点位置**（FEM 形状梯度）求导是已知硬限制——出范围，与 E"一期不做形状梯度"一致。刚体 **pose 参数**（少数标量）不受此害。 |
| G-3（读旧写新） | mw_* 写 fresh，合规。 |
| G-4（力对状态连续） | 反作用 = -ft，继承前向接触力的连续性，不新增不连续。**建议 G-4 升格为 MBD/FEM 新 kernel 强制 review 项**（呼应 E 流请求）。 |

这正是设计反馈回路：E 的 PoC 结论约束 D 的接口写法。

## 9. 确定性论证

每个 mw_* cell 由独占线程 write-once；staging 写自有行；column-sum 按升序 i 定序——与已验证
确定性的 clump_reduce（sim.py 609-612）同构。全程零原子、零 host 往返。T0-16 级位级双跑应保持。
**实施后须以 T0-16 同款双跑回归确认**（耦合开启工况）。

## 10. 内存 / 计算成本

| n | mw_force+mw_point (k=16) | staging (n_body=10) | 合计高水位 |
|---|---|---|---|
| 1e4（MBD 设备，常见） | 3.8 MB | <1 MB | ~5 MB，可忽略 |
| 1e6（FEM 板入床，罕见） | 384 MB | 240 MB | ~600 MB |

优化：mesh 槽预算 k_mesh_slots=4（非全 16）→ 1e6 端 mw 降至 ~96MB；惰性分配 → 非耦合跑零成本。
计算：staging O(n·k)、reduce O(n·n_body)（1e7 adds，微秒级）。
**逃生舱（1e6 内存敏感时）**：segmented/sorted reduction（按体排序接触记录再分段求和），
O(n_contacts) 内存而非 O(n·n_body)——但确定性 GPU 排序需自带确定性证明，故暂列为文档化备选。

## 11. 已知限制

1. 内存（1e6 端 ~600MB），为确定性 + 可微付的价（atomic 方案只需 O(n_body)）。
2. staggered 单向-每步耦合：一步滞后；轻体/刚性 FEM 稳定性不保证（M3/FEM 再议）。
3. mesh 槽溢出（>k_mesh_slots distinct 体）：**报警不静默**；k=16 下非物理。
4. mesh→body 映射假定静态划分；断裂/拓扑变（体分裂）需重建映射 + 重拍 base 顶点——未处理。
5. mesh_eval_position 在 face/edge/vertex 过渡有 kink，梯度仅分段光滑（继承既有，非本接口引入）。

## 12. 实施分期（吻合 D 的里程碑；D 可立即开 M0）

| 里程碑 | 内容 | 需要本接口? |
|--------|------|-------------|
| **M0** 铰接+驱动刚体（摆周期/曲柄解析验证） | 纯 mbd/：刚体 + revolute/prismatic + driver + 积分器，对解析解验证 | **否**——D 现在就能开，不等 sim.py 写窗口 |
| **M2** 单向耦合 | 下行半场：register_coupler + body pose → 顶点 + 设备速度表 kernel；颗粒感受动网格 | 下行 + §4 |
| **M3** 双向耦合 | 上行 wrench reduce → MBD 感受接触；能量收支审计 | 全接口 |

**给 D 的话**：M0 的解析验证（摆周期/曲柄运动学）是纯 MBD，**不需要颗粒接触回馈**——
现在就开 mbd/ 核心，照本设计的耦合形状写（wrench 出为设备数组、body pose 驱动 advance_mesh_points）。
sim.py 写窗口在你到 M2/M3 时由 A 落地（§6 已精确到行，机械实现）。

## 13. 溯源

- 上行 atomic-free gather = clump_reduce（provenance #15，刚体动力学标准方法）的反演，同族。
- 下行闭式刚体运动 = advance_mesh_points（provenance #9）复用。
- MBD 刚体 + 约束 + driver 积分 = 标准多体动力学（D 流 mbd/ 自行溯源登记）。
