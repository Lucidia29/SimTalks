# Loop LEDGER — D-line 里程碑 / 验收 / 升级

> D-line 目标：可微 DEM-FEM（case4b 的 FEM 版）+ G-line 第二 observable family。三流协同（A+FEM-S+E+Codex）。

## D0 — 立线（治理 + 接口契约）　🟢 A 已铺，2026-06-13
- CHARTER.md（三流角色 + 阶梯 + 协调铁律）· CONTRACT.md（S1 FEM forward / S2 harness / S3 G-line / S4 golden + 落位矩阵）· STATE.md · spec/D1.md。
- 机制锁定：不动点伴随（复用 L2b），FEM K 对称 → CG。给 contact 不连续走 given-contact-set。
- 待 FEM-S/E 对契约反馈后锁定 v0.1。

## D0.5 — A 机制 spike（ρ via FD）：⚠️ 不确定，但有价值发现　2026-06-13
- **做了什么**：A 试在已 merge 的 FemSolid 上用 forward-FD power-iteration 测 run_to_rest 映射
  ρ(J)，判不动点伴随路线可行性（L2b spike_fixedpoint 的类比）。
- **结果：弃用,不可靠**。无阻尼控制本应 ρ=1.0,实测随 dt/eps 在 0.86~1.9 乱跳。
- **根因 = 真发现**：FemSolid 状态 **fp32**（case4b two_phase 是 fp64）→ FD 穿 fp32 显式求解器
  噪声主导（near-identity 映射 J≈I，dt 越小信噪比越差）+ leapfrog 半步约定。**FD 不是测 FEM 梯度/谱的工具。**
- **对 D-line 的影响（已写进 CONTRACT S2 精度铁律）**：
  ① ρ/可行性判定交 E 的 autodiff/解析 harness（fp 稳健），不靠 FD spike;
  ② FEM 梯度精度上限 ~fp32 rel 1e-3~1e-4,**D1 验收 tol = 1e-3 不是 1e-6**;要 1e-6 需 fp64 FEM（backlog）;
  ③ 阻尼 run_to_rest ρ<1 解析成立,证它用 harness 非 FD。
- **诚实**：spike 在报 Rui 前自查（无阻尼控制失败）即识别为 artifact,未当结论上报。已删 spike 文件。

## 待启
- D1 可微 FEM-only（dL/dE vs Codex FD **rel<1e-3，fp32 限**）· D2 梯度穿耦合 · D3 反解 demo + 挂 G-line。
