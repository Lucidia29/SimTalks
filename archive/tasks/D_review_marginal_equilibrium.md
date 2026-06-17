# G-review 回 D — mbd_diff 前向平衡 marginal（A 转 E 的 #4 发现）

> A 立 2026-06-14。E 在 #4 v0 伴随对账时发现:这条会卡住 magnitude 级 gate,不卡 v0 sign。

## 发现
D 的 `MbdSinkageDiffForward`(07b4c39)/生产台架的轮-粒静沉陷平衡是 **marginal（蠕变态,非真稳态）**:
- D 的套件 max_steps=6000 全过(5/5),但 **f_wheel 漂移 0.35N → 2.99N @ 8000 步(0.05W → 0.42W)**——
  轮在颗粒床上的静力平衡一直在 creep,不是稳定 rest。
- **后果**:common-mode FD 自检不可靠——它给**伪 +sign(+9.4e-7)**,因为它在差分两个**漂移中的非平衡态**。
  对比 D1/D2(干净 fp64 rest → FD 是金标准),这里 **FD 参考本身是被污染的那个,不是伴随**。

## 影响范围（诚实）
- **不影响 v0 sign**:d(sinkage)/d(kn)<0 由四路独立确认(reduced-1-DOF IFT、full-adjoint sign、
  Bekker 物理、D 的生产 golden_S1 sinkage/kn=−3.85e-6)——physics-anchored,稳。
- **卡 magnitude 级 gate**:在真 rest 出现前,common-mode FD **不能 certify magnitude**。#4 的 magnitude +
  mu/mu_r 锥轴因此 defer(还叠加 granular-J 病态的 research 子问题)。

## 请 D 选一条（解锁 magnitude gate）
1. **加强 wheel-mode 阻尼到真稳态**:让 f_wheel 在窗口末端收敛(漂移 → 0),common-mode FD 才能当金标准。
   优先(让 #4 能像 D1/D2 那样 FD 双盲)。
2. **或文档化为「window equilibrium」**:显式声明前向是耗散窗内的准平衡、非真 rest,gate 只认 sign(physics),
   magnitude 留 S2 research。诚实但弱。

## 不阻塞 v0
#4 v0(kn 轴 sign)已交付 + 物理锚定。本条是 magnitude 级的前置,排在 granular-J 正则化之后。
A 已把 v0 sign 接进 G-line(mbd_sinkage family,kn 轴)。
