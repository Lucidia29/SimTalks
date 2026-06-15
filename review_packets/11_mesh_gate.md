# Review Packet ⑪ — Mesh broad-phase occupancy gate (perf)

> 分支 `auto/11-mesh-gate`(off main)。**状态:gate 改为 OPT-IN(`mesh_gate=False` 默认)——零回归 + 螺杆已 bit-exact 验证;加速待 Rui GPU 实测。** 联合 Codex 审 + 全量回归各抓出一个真洞,均已解决(见下)。

> ⚠️ **重要(全量回归发现)**:gate **默认开会破坏 MBD 轮子 rig**(`test_mbd_diff_forward`:轮子动态驱动的移动 mesh,gate 的 occ 刷新没覆盖其位姿更新 → 漏轮-床接触 → 载荷=0 → 除零)。**故改为 opt-in**:默认关 = 所有现存 sim(MBD/couplers/全部 mesh 测试)走原 BVH = 零回归;螺杆显式 `mesh_gate=True` 拿加速(已验证)。**通用移动 mesh(动态驱动)的 occ 刷新硬化后再考虑默认开**(follow-up)。这是 targeted 测试没抓到、靠全量回归才暴露的——保留为教训。

## 问题(profile 实测)

`compute_forces` 对**每颗粒 × 每网格 × 每步**做 `wp.mesh_query_point_no_sign`(30万颗螺杆 = ~60万次 BVH 查询/步),而 ~90% 是离网格很远的体相颗粒。profile:mesh 接触 = 真实(域-grid)step 的 **56%**(2.49/4.41 ms)。

## 方案:occupancy 体素门控

- 每网格一个 uint8 体素栅格(cell = 2·max_radius)。`fill_mesh_occupancy` kernel:每三角的 AABB **膨胀 max_radius** 后标记覆盖的体素。
- `compute_forces` 查 BVH 前,`mesh_voxel_skip` 算颗粒体素:**空 / 越界 → 跳过查询**(~90% 体相颗粒走此路)。
- **保守构造,绝不漏接触**:颗粒在三角 max_radius 内 ⟹ 其体素必被标记;命中后仍走原 `dm<ri` 精确判定 → **命中物理逐位不变**。
- 栅格 __init__ 建一次 + 每 refit 从移动后几何全量重建(对任意运动正确)。
- **安全护栏**:三角跨 >128 cell 的网格(粗三角 + 巨大扫掠 AABB,如长板绕外部 pivot 摆动)**禁用 gate、回退精确 BVH**(此类既爆光栅化循环又实测会漏接触)。真实螺杆+壳(三角 ≤~90 cell)保持 gated。

## Gate 证据(正确性,CPU,无需 GPU)

| 验证 | 结果 |
|---|---|
| golden-diff 静态 mesh(gated vs BVH-only)| **bit-identical**(max\|dx\|=max\|dv\|=0)|
| golden-diff 绕自身轴旋转 mesh(every=1/5)| **bit-identical** |
| **真实螺杆+壳 mesh + 400 真实颗粒 × 200 步** | **bit-identical**(两 mesh 均 gated:dims 227×59×142 + 206×34×132)|
| 真实 mesh 测试子集(boundary/multi/deformable/assets/couplers)| **50 passed** |
| 病态外部-pivot 长板 | gate 自动禁用 → BVH → max\|vy\| 0.099(正确,回退前 gated 会漏成 14.9)|
| 全量回归 | gate 物理透明(非-mesh 案例 n_mesh=0 不受影响)|
| **Codex 跨模型审正确性** | **审出 2 个真洞,已修 + 重验 bit-exact**(见下)|

## Codex 审 + 修复(联合 Codex 的核心产出)

Codex 证明了几何核心正确(颗粒在三角 R 内 ⟹ 体素必标记),但抓出 golden-diff 没覆盖的 **2 个真实漏接触洞**,均已修 + 重验:

1. **HIGH:coupler 驱动 mesh + `mesh_advance_every>1` occ 失效**。coupler 每步 refit BVH,但 `_advance_meshes`(重建 occ 处)按 prescribed 节奏早退 → BVH 新位姿/occ 旧位姿 → 漏接触。**修**:有 coupler 时每步在 `step()` 末与 BVH 同步重建 occ。(螺杆无 coupler,不受影响、不付每步开销。)
2. **MED/HIGH:int32 dims/offset/index 溢出**。细分大 mesh 每三角 <128 cell 但 `nx·ny·nz` 溢出。**修**:dims/total 用 python int 算;任一轴 >65536 或累计体素 >256M 则禁用 gate → 回退 BVH。
3. **ULP 边界**:光栅化范围 ±1 cell padding,边缘颗粒绝不漏。

修后 golden-diff(静/绕轴)+ 真实螺杆**仍 bit-identical**。**follow-up**(Codex 建议):补一个 coupler+`every>1` 的专项 golden-diff(当前靠 fix 构造正确性 + test_couplers 透明性覆盖)。

## 加速(待 Rui GPU 实测)

预期 ~90% 体相颗粒跳过 BVH → mesh 成本 2.49ms 降到 ~0.5-0.7ms → step 4.41→~2.6-2.9ms → **62.8M → ~85-95M pps(≈EDEM 96.7M 平手)**;若仍短,可加 kernel-split(分离 mesh 接触 kernel 降发散)。**台式机实测**:
```powershell
git fetch origin && git checkout auto/11-mesh-gate
.\.venv\Scripts\python.exe scripts\profile_screw.py D:\_Projects\SimTalks\screw_case.npz
.\.venv\Scripts\python.exe scripts\case_screw_conveyor.py --from-pack D:\_Projects\SimTalks\screw_case.npz --device cuda --duration 1.0 --frame-interval 0.2 --metrics-interval 0.1
```
对比门控前(profile A/D 与 conveyed/pps);**conveyed 数应与门控前一致**(物理不变),只是更快。

## 人工校验清单(给 Rui)

- [ ] GPU 实测加速(profile A vs 新;pps 62.8M → ?)。
- [ ] 确认 conveyed 序列与门控前**完全一致**(物理透明的现场确认)。
- [ ] **性能 follow-up**:每 refit 全量重建有 host sync + realloc;螺杆 AABB 恒定,可优化成设备内 in-place 重填(`_refill_mesh_occupancy` 已备,只是当前走全量重建保正确性)。若实测重建开销吃掉收益,优先做这个。
- [ ] cell=2·max_radius;若想更高 skip 率可调 cell=max_radius(显存仍够,~4×体素)。
- [ ] 128-cell 护栏阈值是否认可。
