# 任务编号: codex_Bdiff01_fd_golden

## 目标
为 DEM 接触参数标定 S1-prep 产出**双盲有限差分金标准**:对一个已实现的可微前向
`dem_forward`，用**中心有限差分**算每个待标定参数的灵敏度 d(observable)/d(theta)，
多步长一致性核对，落 `golden.json`。**你不读前向内部物理，只把它当黑盒函数调用。**
这个金标准日后用来校核 E 流接的 autodiff 伴随。

## 上下文
simtalks 是 Python + NVIDIA Warp 的 DEM 内核（工作目录 `C:\_Projects\SimTalks\particle`，
分支 feat/particle；全局 python，Warp CPU）。B 流已实现可微前向 `simtalks/dem_diff.py`
（**勿改**）：颗粒在重力下落料成堆，宏观观测量（休止角等）对接触参数 theta=(mu_s, mu_r, e)
的依赖。你只调它的公开入口。

### 黑盒接口（只调用，别看实现）
```python
from simtalks.dem_diff import dem_forward_ensemble
# theta = (mu_s, mu_r, e):滑动摩擦、滚动摩擦、恢复系数
# 返回 {"L": <float 标量观测量>, "samples": [...], "seeds": [...]}
r = dem_forward_ensemble((0.5, 0.4, 0.5), observable="repose",
                         seeds=(42, 7, 123, 2024))
L = r["L"]   # 标量观测量（休止角 [rad]，多 seed 系综平均）
```
**为什么系综**：单配置颗粒堆对 theta 是混沌的（微结构敏感依赖），单配置 FD 是噪声。
`dem_forward_ensemble` 对多个独立 seed 平均，消混沌 → FD 灵敏度符号稳定、物理。
**你必须用 `dem_forward_ensemble`（同一组 seeds）做 FD，不要用单配置 `dem_forward`。**

## 交付物
1. `loop_agent/work/bdiff_fd_golden.py`（新脚本）：
   - 基准点 `theta0 = (mu_s, mu_r, e) = (0.5, 0.4, 0.5)`，固定 `seeds=(42, 7, 123, 2024)`，
     `observable="repose"`。
   - 对每个参数 k∈{mu_s, mu_r, e}，**中心差分** g_k(h) = [L(theta0+h·e_k) − L(theta0−h·e_k)]/(2h)，
     步长 `h ∈ {0.02, 0.04, 0.08}`（各参数同一组 h）。
   - **多步长一致性**：报告每个 g_k 在三个 h 下的值 + 二阶 Richardson 外推
     g_k* ≈ (4·g_k(h/2) − g_k(h))/3（用相邻 h），以及相对离散度
     spread_k = (max−min)/|median|。
   - 落 `loop_agent/work/bdiff_fd_golden.json`：结构
     ```json
     {"observable":"repose","theta0":[0.5,0.4,0.5],"seeds":[42,7,123,2024],
      "L0":<float>,
      "grads":{"mu_s":{"h":{...},"richardson":<float>,"spread":<float>,"sign":"+"},
               "mu_r":{...},"e":{...}},
      "n_forward_calls":<int>,"wall_s":<float>}
     ```
   - 脚本可重跑（确定：同 seeds/theta 同结果）。打印摘要表。
2. `loop_agent/tests/test_bdiff_fd_golden.py`（新）：
   - 跑一遍（可缩短：seeds 取前 2、h 取 {0.04,0.08} 以控时），断言**符号物理**：
     mu_s>0、mu_r>0、e<0（休止角随摩擦/滚阻增陡、随恢复系数变平）；
   - 断言 golden.json 落地且 schema 完整（上述键齐全）。

## 红线
- **禁改** `simtalks/dem_diff.py`、`simtalks/sim.py`、`simtalks/calibration.py`、
  `simtalks/solid/`、`tests/test_dem_diff.py`、任何 `simtalks/` 物理。
- **黑盒纪律**：不读 dem_diff 内部公式，不复制其物理；只调 `dem_forward_ensemble`。
- 必须用**系综**接口做 FD（单配置 FD 是噪声，会得到不稳定符号——那是错的用法）。
- 数字只准出自实跑。不碰 `fluid*/thermal*/mbd*/coupling*`。

## 验收标准
- `python loop_agent/work/bdiff_fd_golden.py` 跑通，落 `bdiff_fd_golden.json`，
  三参数符号 = (+, +, −)，每参数 spread 报告（混沌残余，记录即可，不设硬阈）。
- `python -m pytest loop_agent/tests/test_bdiff_fd_golden.py -q` 全绿。
- `git diff --name-only` 只含 `loop_agent/work/bdiff_fd_golden.py`、
  `loop_agent/work/bdiff_fd_golden.json`、`loop_agent/tests/test_bdiff_fd_golden.py`。

## 完成动作
写完在本文件末尾追加一行：`<!-- codex_Bdiff01 done -->`
<!-- codex_Bdiff01 done -->
