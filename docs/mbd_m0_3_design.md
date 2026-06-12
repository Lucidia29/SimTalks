# MBD M0.3 设计文档（上行力回馈 + Coupler ABC 迁移）

状态：2026-06-11 设计草稿（**落笔不落代码**）。等 A 流落 `docs/coupling_mesh_feedback.md`
§6 的 sim.py 写窗口后，按本文机械实现。范围 = M0.3 双向耦合的**上行半场**（接触 wrench
→ MBD body 力矩）+ FieldPlugin→Coupler ABC 迁移。下行半场（body pose → 网格皮肤 + 表面
速度表）已在 M0.2 落地（`coupling/particle_mbd.py` 的 `_skin_update` / `_surface_motion_update`，
设备 kernel、零 host 往返，超前满足 §4）。

权威接口 = `docs/coupling_mesh_feedback.md`（A 流 2026-06-11，3 路设计 + 对抗验证）。本文
是该接口 §3/§5/§6/§7 在 D 侧的**实现级展开**，不改其任何裁决。

---

## 0. TL;DR

- 上行用 **atomic-free 两段式定序 gather**（镜像 `clump_reduce`，sim.py:662-682），**否决
  atomic-add**（破坏位级确定性 T0-16 + 敌对 autodiff E-1/E-9）。
- 接触核（sim.py:380-406 mesh 分支）**只加两行**写自有 cell `mw_force[i,k]`/`mw_point[i,k]`
  （复用已在寄存器的 `ft`/`cp`/`k`，零新数学、零新分支）。
- gather 在 coupling/ 内两 kernel：per-particle staging（写自有行）→ per-body 升序列求和
  （定序 = bitwise）。输出设备 `b_force`/`b_torque` → MBD `f_ext`/`t_ext`（fp64）。
- **存力 + 接触点 cp，不存预烘焙力矩**：gather 用当步活 pivot 形成 `(cp−pivot)×f`，先减后
  叉乘规避远原点 fp32 灾难抵消（§3 的 A 校正）。
- T0-M6：单球静压 MBD-driven 板，回馈力矩对照 `m g d` 解析（< 5%）+ 能量收支有限性。
- FieldPlugin → Coupler ABC 机械迁移（§7）：`post_force` → `update`（钩点移到 post_integrate
  后、`_advance_meshes` 前，§6）。
- **设备一致性**：上行 kernel 同时读 sim 数组（mw_*、ids）与 mbd 数组（f_ext、b_x），必须
  同设备——`bind()` 的 `mbd.device==sim.device` 护栏（025f63f）覆盖此，迁移后保留。

---

## 1. 数据流总览

```
compute_forces (sim.py:380-406, mesh 分支)
  每颗粒 i、每命中 mesh 槽 k：算 ft(颗粒受 wrench)、cp(世界接触点)、k(history 槽)
  ── [M0.3 新 2 行] ──>  mw_force[i,k] = -spatial_bottom(ft)   # 体受反作用力(世界系)
                         mw_point[i,k] =  cp                    # 世界接触点(力臂原点)
        │
integrate (颗粒)                                                [既有]
        │
Coupler.update(sim, dt)   ── 钩点：post_integrate 后、_advance_meshes 前 (§6) ──
   ┌─ collect (上行, M0.3 新):
   │     body_pivot32[b] ← cast(mbd.b_x[b])                     # fp64→fp32, dim=n_body
   │     mbd_stage_wrench  (dim=n):   per-particle 写自有行 stage_f/stage_t[i,b]
   │     mbd_reduce_wrench (dim=n_body): 升序 i 列求和 → mbd.f_ext/t_ext (fp64)
   ├─ integrate body:
   │     mbd.step(dt)        # mbd_bias 读 f_ext/t_ext 作外 wrench；含 revolute/driver
   └─ apply (下行, M0.2 既有):
         _skin_update      (dim=verts):  body pose → msh.points (fp64→fp32) + refit
         _surface_motion_update (dim=bindings): body state → mesh_vels/omegas/pivots
        │
_advance_meshes(dt)  跳过 coupler-owned mesh (driven-mask)        [§6 A 落]
```

一步滞后的 staggered（loose）耦合（§5）：体感受本步 wrench，网格下步才动。刚性显式 DEM
小 dt 下没问题；极轻体稳定性不保证（出范围，FEM M3 再议）。

---

## 2. Staging 数组 schema（`mw_force` / `mw_point`）

| 数组 | 形状 | dtype | 设备 | 含义 |
|------|------|-------|------|------|
| `mw_force` | (n, k_slots) | `wp.vec3`（fp32） | sim.device | 第 i 颗粒经 mesh 槽 k 施于体的**反作用力** = −颗粒受力（世界系） |
| `mw_point` | (n, k_slots) | `wp.vec3`（fp32） | sim.device | 该接触的**世界接触点 cp**（力臂原点；存点不存力矩） |

- **索引与 history 数组同构**：`(i,k)` 与 `ids`/`xi_t`/`th_r`（sim.py 的接触历史，k_slots 默认
  16）一一对应。槽 k 的 partner 由 `ids[i,k]` 给（mesh partner = `MESH_PARTNER - mesh_i`）。
- **dtype = fp32**：与 sim 接触侧全 fp32 一致（`ft`/`cp` 本就 fp32）。上行精度阶梯：fp32 收集
  → reduce 在 fp64 寄存器累加 → 写 MBD fp64 `f_ext`（§3 的精度处理）。
- **惰性分配**：`register_coupler` 时才建（§6 item 3）；无 coupler 跑零成本、零内存。
- **内存**：n=1e4(MBD 常见) → 2×(n·16·12B)=3.8MB 可忽略；n=1e6 → 384MB（§10；可选
  k_mesh_slots=4 降至 96MB）。

### 生命周期与清零时机（关键，护住热核）

```
step():
  prune_slots (sim.py:1414)   ── [M0.3 +1 行] 槽 k 失活时  mw_force[i,k] = 0
  compute_forces (1420)       ── [M0.3 +2 行] 活接触 write-once 覆写 mw_force/mw_point[i,k]
  ...
  Coupler.update():  mbd_stage_wrench 读 mw_force/mw_point[i,k]
```

- **清零放 `prune_slots`（sim.py:100-135），不在 compute_forces 入口 blanket-zero**：后者是
  192MB/步写流量砸在最该保护的热核上（§3 的 A 优化）。`prune_slots` 本就逐 (i,k) 判活，
  加一行 `mw_force[i,k]=0` 几乎免费。
- **正确性论证**：staging 时刻 `mw_force[i,k]` 只有两种值——(a) 本步活接触的 fresh 写（对），
  (b) `prune` 清零后 compute_forces 未重认领（0，对）。槽从 mesh→P-P 复用必经 `EMPTY_SLOT`
  （prune 置空时已清 mw_force），故 P-P 槽的 mw_force=0。staging 又以 `ids[i,k]` 是否
  owned-mesh 为门（见 §3），双保险。
- **已知边界（留痕，非阻塞）**：退化接触 `dm ≤ 1e-9`（颗粒恰在面上）时 compute_forces 跳过
  写、prune 仍判活 → `mw_force[i,k]` 残留上步值。但该 sliver 接触力 ≈0，贡献可忽略；严格
  消除需 compute_forces 认领槽但 `dm≤1e-9` 时显式写 0（实现时加一行即可）。

---

## 3. 两段式定序 gather（伪代码，镜像 `clump_reduce`）

"多颗粒 → 单体" = "多成员 → 单团簇"（`clump_reduce` sim.py:662-682）的镜像，直接继承其
确定性 + tape 证明。

### Stage 1 — 接触核内写自有 cell（sim.py mesh 分支 +2 行，A 的 sim.py 窗口 §6 item 1）

```python
# compute_forces, mesh 分支，紧接 sim.py:402-403 的 ti/fi 累加之后
#   ft = contact_response(...)        # 已算（颗粒受 wrench）
#   cp = wp.mesh_eval_position(...)   # 已算（世界接触点）
#   k  = find_or_claim_slot(...)      # 已算（history 槽）
if couple_on != 0 and k >= 0:
    mw_force[i, k] = -wp.spatial_bottom(ft)   # 体受反作用 = −颗粒受力
    mw_point[i, k] = cp
```
全写第 i 行 → 与既有 `f[i]=fi` 同样 write-once，**无原子、零新寄存器、热路径零新分支**
（mesh 分支本就是冷的低占用路径）。`couple_on` 由 `step()` 传 `1 if self._couplers else 0`。

### Stage 2a — per-particle staging（coupling/，dim=n，每线程独占第 i 行）

```python
@wp.kernel
def mbd_stage_wrench(
    ids:       wp.array2d(dtype=wp.int32),   # sim 接触历史 partner（设备）
    mw_force:  wp.array2d(dtype=wp.vec3),
    mw_point:  wp.array2d(dtype=wp.vec3),
    k_slots:   int,
    mw_body:   wp.array(dtype=wp.int32),     # mesh_i → MBD body 索引（-1=未耦合）
    pivot32:   wp.array(dtype=wp.vec3),      # 每体世界 pivot（=COM），fp32
    n_body:    int,
    stage_f:   wp.array2d(dtype=wp.vec3),    # (n, n_body) 输出，写自有行
    stage_t:   wp.array2d(dtype=wp.vec3),
):
    i = wp.tid()
    for b in range(n_body):                  # 先清自有行（own-row，无原子）
        stage_f[i, b] = wp.vec3(0.0, 0.0, 0.0)
        stage_t[i, b] = wp.vec3(0.0, 0.0, 0.0)
    for k in range(k_slots):
        partner = ids[i, k]
        if partner <= MESH_PARTNER:          # 是 mesh 槽
            mesh_i = MESH_PARTNER - partner
            b = mw_body[mesh_i]              # 该 mesh 绑哪个体
            if b >= 0:                       # owned-mesh 才收
                fr = mw_force[i, k]
                cp = mw_point[i, k]
                stage_f[i, b] = stage_f[i, b] + fr
                stage_t[i, b] = stage_t[i, b] + wp.cross(cp - pivot32[b], fr)
```
- **以 `ids` 是否 owned-mesh 为门**（非靠 mw_force!=0）：robust，且天然处理"一颗粒触同体两
  mesh → 同列相加"、"触不同体 → 不同列"（§3 多体不丢不重）。
- **torque 当场 `(cp − pivot)×fr`**：先减 pivot 再叉乘，规避远原点 fp32 抵消。pivot32 为 fp32
  与 cp 同精度。

### Stage 2b — per-body 升序列求和（coupling/，dim=n_body，定序 = bitwise）

```python
@wp.kernel
def mbd_reduce_wrench(
    stage_f: wp.array2d(dtype=wp.vec3),
    stage_t: wp.array2d(dtype=wp.vec3),
    n:       int,
    f_ext:   wp.array(dtype=wp.vec3d),       # MBD 外力（fp64！直接写 mbd.f_ext）
    t_ext:   wp.array(dtype=wp.vec3d),
):
    b = wp.tid()
    fs = wp.vec3d(0.0, 0.0, 0.0)             # fp64 累加器（升精度 + 定序）
    ts = wp.vec3d(0.0, 0.0, 0.0)
    for i in range(n):                       # 升序 i → 双跑 bitwise（同 clump_reduce）
        f = stage_f[i, b]
        t = stage_t[i, b]
        fs += wp.vec3d(wp.float64(f[0]), wp.float64(f[1]), wp.float64(f[2]))
        ts += wp.vec3d(wp.float64(t[0]), wp.float64(t[1]), wp.float64(t[2]))
    f_ext[b] = fs                            # 覆写（每步 fresh，无需额外清零）
    t_ext[b] = ts
```
- **直接写 `mbd.f_ext`/`t_ext`（fp64 vec3d）**：M0.1 finalize 已建（`self.f_ext =
  wp.zeros(nb, vec3d)`，`mbd_bias` 读它作外 wrench）。覆写语义 → 每步重算，无需清零；未耦合
  体的列全 0 → 写 0。
- **n_body 小**（MBD 设备工况 ~几）：O(n·n_body) reduce 微秒级（§10）。
- **`pivot32` / `mw_body` 由 coupler 每步/注册时建**：pivot32 每步 cast `mbd.b_x`（小 kernel
  dim=n_body）；mw_body 注册时建静态映射。

### 确定性论证（§9）
每个 mw_* cell 独占线程 write-once；staging 写自有行；列求和升序 i 定序——与已验证确定性的
`clump_reduce`（sim.py:677-682）同构。全程零原子、零 host 往返。**实现后须以 T0-16 同款
双跑回归确认**（耦合开启工况）。

---

## 4. `Coupler.update()` 流程（collect → integrate → apply）

```python
def update(self, sim, dt):
    mbd = self.mbd
    # 0. 设备一致性（GPU 教训 025f63f）：上行 kernel 跨读 sim+mbd 数组，必须同设备
    #    —— 由 register() 时的 mbd.device==sim.device 护栏保证（见 §7）
    # 1. collect（上行）
    wp.launch(_body_pivot_f32, dim=mbd.nb, device=sim.device,
              inputs=[mbd.b_x, self._pivot32])
    wp.launch(mbd_stage_wrench, dim=sim.n, device=sim.device, inputs=[
        sim.ids, sim.mw_force, sim.mw_point, sim.k_slots,
        self._mw_body, self._pivot32, mbd.nb, self._stage_f, self._stage_t])
    wp.launch(mbd_reduce_wrench, dim=mbd.nb, device=sim.device, inputs=[
        self._stage_f, self._stage_t, sim.n, mbd.f_ext, mbd.t_ext])
    # 2. integrate body（接触 wrench 已在 f_ext/t_ext）
    mbd.step(dt)                       # mbd_bias 读 f_ext/t_ext
    # 3. apply（下行，M0.2 既有，从 post_force 搬到这里）
    for mesh_index, body, r_local in self._bindings:
        msh = sim.meshes[mesh_index]
        wp.launch(_skin_update, dim=len(r_local), device=sim.device,
                  inputs=[r_local, mbd.b_x, mbd.b_q, body, msh.points])
        msh.refit()
    wp.launch(_surface_motion_update, dim=len(self._bindings), device=sim.device,
              inputs=[mbd.b_x, mbd.b_v, mbd.b_w, self._bind_body, self._bind_mesh,
                      sim._mesh_vels, sim._mesh_omegas, sim._mesh_pivots])
```

新增 coupler 状态（`register()` 时建，惰性）：`_mw_body`（mesh→body int32）、`_pivot32`
（n_body vec3）、`_stage_f`/`_stage_t`（(n, n_body) vec3）、`_body_pivot_f32` kernel。

**钩点变化**：M0.2 在 `post_force`（integrate 前）跑 mbd.step+下行；M0.3 迁到 `update`
（§6：post_integrate 后、`_advance_meshes` 前）。两者每步都把网格推到 pose_{t+1}，颗粒
integrate 不读网格 → **T0-M5 等价应不受钩点变化影响，但迁移后须重确认**（§6 实现时回归）。

---

## 5. T0-M6 静载回馈算例设计

**目的**：钉死整条上行链（mw 写 → staging → reduce → f_ext → mbd.step → 回馈力矩）对解析
静力学。是"接触力可信回馈到机构"的地基，呼应 T0-M2 驱动乘子可信。

### 构型
- 重力 `(0, −g, 0)`，g=9.81。
- **MBD body = 水平板**：质量 M=1，COM 在原点（**落在铰轴上 → 板自重对轴力矩 = 0**，
  隔离出颗粒项），惯量 diag。`add_revolute(plate, GROUND, point=(0,0,0), axis=(0,0,1))`
  + `add_angle_driver(..., omega=0)`（恒持水平）。
- **板网格**：x-z 平面 y=0 的平板（4 顶点 2 三角，或复用 box flat 面），绑到 plate body
  （`bind(sim, mesh_index, plate)`，声明零运动）。
- **单球**：半径 r=0.01、质量 m=0.01，初置 `(d, r+ε, 0)`（d=0.05 水平偏移），静止释放，
  重力下落、接触阻尼 cn 耗散、沉降至静止。

### 解析对照
静止后，球重 mg 经接触点 cp≈`(d, 0, 0)` 压板，板受反作用 `f_react ≈ (0, −mg, 0)`：
- 回馈到体的接触力矩（绕轴 z）：`t_ext_z = ((cp−pivot)×f_react)_z = (d,0,0)×(0,−mg,0)|_z
  = −d·mg`。
- 持板水平的驱动乘子（电机力矩）：`λ_driver = +m g d`（板自重项 = 0，因 COM 在轴）。

**判据**（§6 T0-M6：相对误差 < 5% + 能量收支审计）：
1. `|t_ext_z(回馈) − (−m g d)| / (m g d) < 5%`（直钉上行 reduce 输出）；实测目标 ~1%。
2. `|λ_driver − m g d| / (m g d) < 5%`（机构持载乘子，端到端）。
3. **能量收支有限性**：持板（ω=0）不做净功；系统总能（球 KE+PE_grav + 接触 PE）单调有界、
   无爆量；沉降后 KE→0。断 `np.isfinite(...).all()` + 末态球 KE < 阈。

### 留痕 / 边界
- 板自重项验证：另跑 COM 偏轴版（COM 在 `(d_p,0,0)`），核 `λ_driver ≈ m g d + M g d_p`
  （§6 的 "+ 板自重项"），确认两项可加（可选第二断言）。
- 沉降判据靠接触阻尼，需足够步数（~0.5s/dt=1e-4）；若静不下来，是接触参数非回馈 bug。
- 设备自适应（同 T0-M5）：sim+mbd 同 `_device()`，让 GPU gate 真跑上行 kernel。

---

## 6. FieldPlugin → Coupler ABC 迁移 diff scope（机械）

§7 裁决：复用已祝福的 `_plugins`/post_force/post_integrate 模式，新增 `Coupler` 平行扩展点。
迁移按归属切两半：

### A 流落地（sim.py 写窗口 §6，physics-agnostic，不出现 body/mbd 字样）
| # | 改动 | 位置 |
|---|------|------|
| 1 | `compute_forces` 签名 +3 参 `couple_on:int`、`mw_force/mw_point: array2d(vec3)`；mesh 分支 +2 写 | sim.py:259 签名 / :402 后 |
| 2 | `prune_slots` +1 行 `mw_force[i,k]=0` | sim.py:135 内 |
| 3 | `DemSim.__init__`：`self._couplers=[]`；mw_force/mw_point **惰性分配** | sim.py ctor |
| 4 | `step()`：传 `couple_on` + 两数组进 compute_forces（:1420）；post_integrate 后（:1476）、`_advance_meshes`（:1477）前插 `for c in self._couplers: c.update(self, dt)`；driven-mask | sim.py:1411-1478 |
| 5 | `register_coupler(coupler)`（镜像 `attach_plugin` sim.py:1068）：惰性建 mw、append、标记 owned mesh 为 driven | sim.py |
| 6 | driven-mesh mask：`_advance_meshes`（:1346）跳过 coupler-owned mesh | sim.py:1333 |

注：§4 的"mesh 速度表设备 kernel"缺口**已由 M0.2 的 `_surface_motion_update` 闭合**（在
coupling/，非 sim.py）；下行皮肤用 M0.2 的 `_skin_update`（body pose→顶点，比 advance_mesh_points
的单轴 θ 更一般），故 sim.py 下行侧只需 driven-mask。

### D 流落地（coupling/particle_mbd.py + mbd/，本文 §2-§5）
| # | 改动 |
|---|------|
| a | `core/couplers.py` 新增 `Coupler` ABC（A 提供或 D 按 §7 模板建）：`owned_meshes`、`register(sim)`、`update(sim, dt)` |
| b | `ParticleMbdCoupling` 基类 `FieldPlugin → Coupler`；`post_force → update`（§4 流程）；`register_fields → register`；加 `owned_meshes=[mesh_index]` |
| c | `register()`：保留 M0.2 的 bind 逻辑 + **设备护栏**（025f63f）；新建 `_mw_body` 映射、`_pivot32`、`_stage_f/_stage_t`、`_body_pivot_f32` kernel |
| d | 新增上行 kernel：`mbd_stage_wrench`、`mbd_reduce_wrench`、`_body_pivot_f32`（§3） |
| e | `update()` = collect(上行) → mbd.step → apply(下行，搬自 M0.2 post_force) |
| f | 测试：新增 T0-M6（§5）；T0-M5 改用 `register_coupler` 并重确认等价（钩点迁移） |

**机械性**：物理公式无新增（上行 = clump_reduce 反演，下行 = M0.2 既有）；迁移是搬钩点 +
接线 staging。risk 集中在 T0-M5 钩点迁移后的等价复确认 + T0-16 双跑确定性回归。

---

## 7. 设备一致性（GPU 教训前置，025f63f）

上行 kernel `mbd_stage_wrench` 同时读 **sim 数组**（`ids`/`mw_force`/`mw_point`）与 **coupler/
mbd 数组**（`_pivot32`/`_stage_*`），`mbd_reduce_wrench` 写 **mbd 数组**（`f_ext`/`t_ext`）。
单 launch 跨域数组**必须同设备**，否则 CUDA 上解引用外设备指针硬 segfault（025f63f 实测）。

- M0.2 已在 `bind()` 加 `mbd.device != sim.device → raise` 护栏；迁移后 `register()` 保留同款
  护栏（`Coupler.register` 入口校验）。
- 测试（T0-M5/M6）用设备自适应 `"cuda" if wp.is_cuda_available() else "cpu"`，sim 与 mbd 同
  设备，让 GPU gate 真跑上行 kernel（而非停在 CPU）。
- `_pivot32`/`_stage_*` 在 `register()` 用 `device=sim.device` 建。

---

## 8. 可微性映射（E 流天敌，对照 coupling_mesh_feedback.md §8）

| E 项 | 本上行的含义 |
|------|--------------|
| E-1/E-2（CRITICAL，原地 RMW） | 上行**不新增** RMW：mw_* 每步 fresh 写自有 cell；stage 写自有行；reduce 写自有 body。继承前向接触核既有 history-RMW（非本接口引入）。 |
| E-9/G-1（零 host readback） | reduce 全设备 kernel，wrench 出为设备 `f_ext`/`t_ext`；mbd.step 主循环零 host 回读（M0.1 已守）。**diff 窗口内 MBD 积分器须设备化**（M0.1 已是 Warp kernel）。 |
| G-3（读旧写新） | mw_*/stage_* 写 fresh，合规。 |
| G-4（力对状态连续） | 回馈 = −ft，继承前向接触力连续性，不新增不连续。**G-4 建议升格 MBD 新 kernel 强制 review 项**（A §8 同议）。 |
| 非光滑点 | `mbd_solve` 的 in-place LU 仍不可直接 autodiff（M0 §7 已注，需 adjoint-at-convergence）——上行不改变此结论。 |

---

## 9. 给 A 流的问题 / 待确认

1. **driven-mask 形态**：§6 item 6 的显式 driven-mask 接口（如 `sim._mesh_driven[i]=True`）你
   定后我切；在此之前 M0.2/M0.3 沿用"绑定 mesh 声明零运动 → `_advance_meshes` 自然跳过"。
2. **`Coupler` ABC 归属**：`core/couplers.py` 你建还是我按 §7 模板建？倾向你建（与 FieldPlugin
   同在 core/，统一扩展点），我只在 coupling/ 实现 `ParticleMbdCoupling(Coupler)`。
3. **mw 数组所有权**：惰性分配在 `register_coupler` 时建（§6 item 3/5）——确认 `sim.mw_force`/
   `sim.mw_point` 命名 + array2d(vec3) 形状，我 staging 直接按此读。
4. **`couple_on` 传参**：确认 `step()` 传 `1 if self._couplers else 0`，非耦合跑零额外写。
5. **f_ext 所有权**：M0.3 上行**覆写** `mbd.f_ext/t_ext`（非累加）。若将来多 wrench 源（多
   coupler / 用户外力），需改累加 + 步首清零——当前单源覆写够用，留痕为边界。

---

## 10. 实施顺序（A 落 §6 写窗口后，机械执行）

1. A 落 sim.py §6（compute_forces +3 参 + mesh +2 写、prune +1、_couplers、step 循环、
   register_coupler、driven-mask）+（可选）`core/couplers.py` Coupler ABC。
2. D 迁移 `ParticleMbdCoupling: FieldPlugin → Coupler`（§6 表 b/e），下行从 post_force 搬入
   update。**先不接上行**，跑 T0-M5（register_coupler 版）确认下行等价仍绿（隔离钩点迁移）。
3. D 接上行：新增 `mbd_stage_wrench`/`mbd_reduce_wrench`/`_body_pivot_f32` + register 接线（§3）。
4. D 写 T0-M6（§5），CPU 绿。
5. **T0-16 同款双跑确定性回归**（耦合开启工况），确认上行 atomic-free gather 位级一致（§9）。
6. 全量门禁绿 → 请 A 合并 + 云 GPU 回归（设备自适应测试覆盖上行 kernel）。

每步全量门禁绿才提交；钩点迁移与上行接线分两笔提交（隔离 risk）。

---

## 11. 溯源

- 上行 atomic-free gather = `clump_reduce`（provenance #15，刚体动力学标准 scatter-reduce）的
  反演，同族。
- 下行闭式刚体皮肤 = M0.2 `_skin_update`（body pose → 顶点，超 advance_mesh_points #9 单轴）。
- 接口裁决 = `docs/coupling_mesh_feedback.md`（A 流 §3/§5/§6/§7）。
- 设备一致性护栏 = 025f63f（GPU segfault 根因修复）。
