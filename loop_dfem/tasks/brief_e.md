# 给 E 的话（D-line / 从 standby 进 D1）

## 0. 进场 + sync
从 standby 进 **D-line（#1 可微 DEM-FEM）**。sync 一份当前 main（拿 `loop_dfem/CONTRACT.md` +
`spec/D1.md` + FEM solver `simtalks/solid/`）。你的 feat/diff diff harness（PoC-1/2/3）是这条线的地盘。

## 1. 你的活（CONTRACT S2）= 可微 harness
- **机制锁定 = 不动点伴随**，复用 L2b 结构 `loop/work/adjoint_steady.py`：
  `run_to_rest → x* → (I−Jᵀ)λ=−∂L/∂x → dL/dθ=−λᵀ∂step/∂θ`。
  **但 FEM 刚度 K 对称 → 用 CG（不是 case4b 的 BiCGStab）**。
- step-VJP 复用 FEM-S 的 `step`（fresh buffer；**每 matvec zero 全部持久 grad**——L2b 踩过的非确定性坑）。
- 前置自检：ρ(J)<1（run_to_rest 收缩）+ 点积自检 ⟨Jᵀv,w⟩=⟨v,Jw⟩ rel<1e-5。

## 2. D2 接触不连续（你最有套路的地方）
- **given-contact-set 冻结**：在 x* 冻结活动接触集，对"给定接触下的一致节点载荷"求导，
  **不穿接触检测**（不连续点）。用你的 E-14/diff_feasibility 那套（耗散窗/冻结）。
- 审 A/FEM-S 的线性化。

## 3. 交付 + 边界
- 交付 = harness 作可复用 pattern（伴随脚手架 + tape 管理 + 冻结）+ 线性化 review。
- **不拥有**生产 calibration（A 的 G-line，A 在 D3 把它接成第二 observable family）。

## 4. 时序 + 接口
- FEM-S 先把 D1 `fem_forward` 落 main，你的伴随才 import 得到 → 先和 A 对齐 harness 签名（CONTRACT S2），
  FEM-S forward 一落 main 就接。
- 产出落 `loop_dfem/work/adjoint_fem.py`（你+A）。Codex 出 FD 金标准双盲对账。
