# 给 FEM-S 的话（D-line / F3 收尾 + D1）

## 0. 先 sync
把 feat/solid sync 到当前 main HEAD（含 **F3 hook** sim.py `6eecdc1`——你接 coupler 必需——
和 D-line 治理 `loop_dfem/`）。

## 1. 收尾 F3 coupler（先清，便宜）
A 的 sim.py hook 已交。你接 coupler 侧：
- `vv, voff = sim.vertex_velocity_buffer()`；bind 时 `off = int(voff.numpy()[mesh_index])` + `sim.mark_mesh_deformable(mesh_index)`。
- 每步镜像 `_fem_to_skin` 写**速度**：kernel `vert_vel[off+j] = fem_v[v2n[j]]`（device-only G-1）；`vv` 每步从 `vertex_velocity_buffer()` 取。
- **关键简化：速度无需加 origin**（质心系常平移，FEM 节点速度 ≡ 绝对系速度）。比 F2 写位置简单。
- V&V 锚：面以速度 v 上行撞静止颗粒，弹性极限颗粒得 ~2v（动量/能量）；对照 F2（面速度 0）证反馈生效。
- 完成 commit feat/solid，报 A merge。

## 2. 转 D1（可微 FEM-only）—— 读 `loop_dfem/CONTRACT.md` S1 + `spec/D1.md`
你的活（S1）：
- **参数叶子**：材料 (E, ν) 放进可标定 `wp.array`（`requires_grad` 可置），**别硬编码进 kernel**
  （否则 θ 进不了梯度），镜像 `two_phase.params`。
- **`run_to_rest`**：阻尼 central-difference 跑到准静态平衡 x*（位移残差<tol）；暴露 x* + 单步 `step()`（供 A 的伴随取 state-VJP）。
- **观测量 L**：标量 deflection（探针点位移或 max|u|，线性读出）。
- G 守则照旧（G-1/G-3/G-4）。**不碰** `simtalks/calibration.py`、`sim.py` 核心（A 的）。
- 对 S1 接口有异议先报 A（接缝改动要 A+对方同意）。
- D1 fem_forward **先落 main**（A merge），E 的伴随才 import 得到。

## 3. Codex 配你
Codex 写 D1 的独立 FD 金标准（双盲，不读你的 forward 内部）。
