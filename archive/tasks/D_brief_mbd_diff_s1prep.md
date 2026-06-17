# D 简报 — MBD terramechanics 可微 S1-prep（family #4 的前置）

> A 立 2026-06-13。这是可微标定第四域（MBD terramechanics）的 **S1-prep**——D 出**可微前向 +
> 参数叶子 + Codex 双盲 FD 金标准**，E 随后接伴随（family #4）。**镜像 B 的 `simtalks/dem_diff.py`
> 与 FEM-S 的 `simtalks/solid/fem_diff.py`**（两者都是 S1-prep 范式）。

## 为什么需要这步（现状）
feat/mbd 目前只有**前向 terramechanics 台架**（`scripts/showcase/wheel_rig.py` build_rig/run_rig +
case3_wheel），跑的是**生产 DemSim.step（in-place、fp32、不可微）**。E 接不了伴随——没有参数叶子、
没有 fp64 可微前向。所以 D 先补这一层（就像 B 给 DEM 接触补 dem_diff）。

## 交付（共享 S1-prep 契约，对齐 dem_diff / fem_diff）
1. **参数叶子**：地面/接触参数做成可标定 `wp.array`（`requires_grad` 可置、in-kernel 读，**别硬编码**）。
   候选：terrain 接触 `terrain_friction`（驱动 traction 的主轴）、`terrain_kn`（控 sinkage，仅 MODEL_LINEAR）、
   可选滚阻。**MODEL_LINEAR 先行**（隔离 Coulomb 锥 kink；Hertz 下 kn 轴退化为 e*/E*，勿暴露——见 D2 预研 §3）。
2. **fp64 可微前向**：一个 `DiffMbdForward`（或 mbd_diff 模块），**fp64**、读参数叶子，把 case3 单轮跑到
   **耗散窗内的准稳态**（**别穿 lug-bite/雪崩混沌相**——E-14/G-7）。observable：
   - `traction`（drawbar pull = ⟨f_ext[wheel].x⟩，run_rig 已有口径）vs 滑转率，或
   - `sinkage`（轮下沉 z）vs 载荷。
   暴露 step/收敛态供 E 接伴随（同 fem_diff 暴露 run_to_rest/x*）。
   **生产 fp32 DemSim 只用来产冻结接触载荷，不可微分**（E 的 #4 走 D2 given-contact-set + 冻结 common-mode）。
3. **Codex 双盲 FD 金标准**：中心 FD of observable w.r.t. 每个 terrain 参数，多步长 consistent，落 golden JSON。
   Codex 独立驱动你的前向，不读伴随。
4. **gate**：① 前向双跑确定（bitwise）② FD golden 落地 ③ **Bekker/Wong 符号 sanity**：
   d(traction)/d(terrain_friction) > 0（驱动区）、d(sinkage)/d(terrain_kn) < 0。符号是稳定不变量。

## 落位 + 接力
- 落 `simtalks/`（mbd_diff 前向 + 参数叶子）+ tests + golden。commit feat/mbd 报 A merge。
- A merge 后 → E 接 #4 伴随（`tasks/E_brief_family4_mbd_terramechanics.md`，D2 套路现成）→ A 挂 G-line family
  （observable `mbd_traction`/`mbd_sinkage` + 参数 target `terrain_*` + `TerrainScene`，零框架改动）。

## 风险（来自 #4 预研）
- 接触集/stick-slip 在滑转下比 D2 的准静态 FEM 载荷**churn 更厉害** → 前向取**最低滑转 + MODEL_LINEAR**
  的耗散窗稳态 x*，所有接触内部（远离 δ=0 与锥边）。traction 比 sinkage 更靠锥边,先做 sinkage 或低滑转 traction。
- fp32 路径纯度:生产 coupler/DemSim fp32 + 材料烘焙 float，**只产冻结载荷不可微**；可微前向必须 fp64 读叶子。
- 混沌窗污染:窗口别跨轮子冲击/lug-bite 雪崩(正 Lyapunov)。报前向 bitwise + loss 单调沉降证窗口干净。
