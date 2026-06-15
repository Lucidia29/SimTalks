# Review Packet ⑪ — Mesh broad-phase occupancy gate (perf)

> 分支 `auto/11-mesh-gate`(off main)。**状态:正确性充分验证(CPU,bit-exact);加速幅度待 Rui 在 GPU 上用 `profile_screw.py` 实测。** 联合 Codex 审正确性(见下)。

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
| 全量回归 | 跑中(预期与 main 一致:gate 物理透明;非-mesh 案例 n_mesh=0 不受影响)|
| Codex 跨模型审正确性 | 跑中 |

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
