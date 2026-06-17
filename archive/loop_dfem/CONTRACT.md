# D-line 接口契约（A↔FEM-S↔E）— v0.1（A 提案，FEM-S/E 反馈后锁定）

> 目的：三流并行不撞车。每个接缝定清"谁给什么、什么签名、什么类型"。改接缝须 A + 对方同意。

## 总链路
```
参数 θ=(E,ν)  --FEM-S-->  fem_forward(scene,θ) → x*(收敛态), observable L(标量 deflection)
                --E+A-->   fixed-point adjoint: (I−Jᵀ)λ=−∂L/∂x [K 对称→CG] → dL/dθ=−λᵀ∂step/∂θ
                --A-->     G-line: simtalks/calibration.py 第二 family → compute_gradient/run_calibration
                --Codex--> 独立 FD 金标准双盲对账
```

## 接缝 S1 — FEM forward（FEM-S owns，落 simtalks/solid/ + coupling/particle_fem.py）
FEM-S 暴露一个**可微就绪**的前向 + 收敛态/step 钩子,镜像 two_phase 给 case4b 的方式：
- **参数叶子**：材料 (E, ν) 放进一个可标定 `wp.array`（`requires_grad` 可置位），镜像
  `two_phase.params` 块。**不要硬编码 E/ν 进 kernel**（否则 θ 进不了梯度支链）。
- **`run_to_rest(...) -> info`**：阻尼 central-difference 跑到准静态平衡 x*（位移残差 < tol）。
  暴露 x*（节点位移/速度）+ 单步 `step()`（供伴随复用,A 取 state-VJP）。
- **观测量 L**：标量 deflection（探针点位移或 max|u|），从 x* 线性读出（给 ∂L/∂x 用）。
- **G 守则**：G-1 零 host readback、G-3 读旧写新、G-4 力连续。FEM 线弹性天然满足;接触力支链同 #37。
- **不碰**：`simtalks/calibration.py`（A）、`simtalks/sim.py` 核心（A）。

## 接缝 S2 — 可微 harness（E owns + A 架构）
- **机制锁定 = 不动点伴随**（不展开迭代,复用 L2b/`loop/work/adjoint_steady.py` 结构）：
  run_to_rest→x* → `(I−Jᵀ)λ=−∂L/∂x`，**FEM K 对称 → CG**（非 case4b 的 BiCGStab）→ `dL/dθ=−λᵀ∂step/∂θ`。
  step-VJP = 完整 step 的 state-VJP（fresh buffer,L2a 教训：非 in-place、每 matvec zero 全持久 grad）。
- **D2 接触不连续**：在 x* 冻结活动接触集，对"给定接触下的一致节点载荷"求导;**不穿接触检测**。
  E 出 given-contact-set 冻结 + 线性化套路（E-14/diff_feasibility）+ 审 A/FEM-S 的实现。
- **E 交付物**：harness 作可复用 pattern（伴随脚手架 + tape 管理 + 冻结）+ 线性化 review。
- **不拥有**：生产 calibration（A 的 G-line）。
- ⚠️ **精度铁律（A spike 实测发现，2026-06-13）**：FemSolid 状态是 **fp32**（`self.x` 等，
  与 case4b 的 two_phase **fp64** 不同）。后果：
  1. **不要用 FD 穿 fp32 显式求解器测梯度/谱**——A 试过（loop_dfem 的 FD power-iteration spike）:
     无阻尼控制本应 ρ=1.0,实测随 dt/eps 在 0.86~1.9 乱跳（fp32 噪声 + leapfrog 半步约定）→ **不可靠,已弃**。
     ρ/可行性判定改由 **E 的 autodiff/解析 JVP harness**（fp 稳健）给,不靠 FD spike。
  2. **梯度精度上限 ~fp32**（rel ~1e-3~1e-4），**不是 L2b 的 1e-6**（那是 fp64）。D1 验收 tol 定 **1e-3**
     （已在验收门）,FD 金标准步长按 fp32 噪声地板调。要 1e-6 需 fp64 FEM 路径（backlog）。
  3. 阻尼 run_to_rest 收敛性（ρ<1）对阻尼线性系统解析上成立,但**证它要 E 的 harness**,非 FD 预判。

## 接缝 S3 — G-line 接入（A owns，落 simtalks/calibration.py）
- 注册表加：`OBSERVABLE_TYPES["fem_deflection"]`、`PARAM_TARGETS["youngs_modulus"]`/`["poisson_ratio"]`。
- 新声明式块 `SolidScene`（FluidbedScene 的类比：几何/材料/载荷/探针）。
- `compute_jacobian`/`run_calibration` 后端桥接到 FEM 不动点伴随（镜像现在桥到 `steady_adjoint_grad`）。
- 产出"声明式 SolidScene → 精确梯度 → 反解 E"的端到端,挂进现有 3 个 MCP 工具（零新工具,扩 family）。

## 接缝 S4 — 金标准（Codex）
- 独立中心 FD on `fem_forward` w.r.t. E（双盲,不读伴随）。每阶梯一份 golden JSON。

## 验收门（每阶梯）
| 阶梯 | 判据 |
|---|---|
| D1 | adjoint dL/dE vs Codex FD **rel < 1e-3**（FEM-only,K 对称 CG 收敛、点积自检 ⟨Jᵀv,w⟩=⟨v,Jw⟩） |
| D2 | adjoint vs FD with DEM load（given-contact-set）**rel < 1e-3** |
| D3 | GN 从错初值反解回真 E（abs_err 小）+ 经 MCP `run_calibration`(SolidScene) 跑通 |

## 落位/不撞车矩阵
| 谁 | 只动 | 禁动 |
|---|---|---|
| FEM-S | simtalks/solid/, simtalks/coupling/particle_fem.py | calibration.py, sim.py 核心 |
| E | harness pattern（feat/diff）, D-line work 的伴随脚手架 | 生产 calibration |
| A | simtalks/calibration.py, 伴随接口模块（loop_dfem/work→后续提 simtalks/solid/adjoint.py）, sim.py, merge | — |
| Codex | golden + review | 核心 kernel |
