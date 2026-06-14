# Showcase 案例 1 — 30 万颗粒螺旋输送：规模 + 位级确定性

> 给 Y. T. Feng（冯云田）教授。三护城河中本案例主打 **CPU/GPU 同源 kernel +
> 逐 bit 可复现**——后者是基于 GPU atomic 求和的 EDEM 等商业 DEM 做不到的。

## 一句话
工程规模（300k 颗粒）螺旋输送，同一份 Warp kernel 在 CPU/GPU 上跑，且
**同 case 双跑逐 bit 一致**——位级可复现，不是"快"，是"对得上"。

## 场景
- **300k 多分散球**：lognormal PSD（质量基，median 2.0 mm，sigma_g 1.25），真实物料级配
- 倾斜螺旋输送：EDEM benchmark 几何（螺旋 mesh 旋转驱动，|omega|=5.236 rad/s=300 deg/s），
  Hertz-Mindlin 接触（无滑移切向 + 标准滚阻）
- RTX 4090 单卡 **96-101M particle-steps/s**，dt=4e-6 s

## 三护城河体现
| 护城河 | 本案例如何体现 |
|---|---|
| **规模** | 300k 颗粒，96-101M pps（单卡 RTX 4090），dt=4e-6 |
| **CPU/GPU 同源** | 同一份 Warp kernel，device 仅是 flag；CPU 子集验证 + GPU 全规模出图/动画 |
| **位级确定** | 同 case 双跑 max\|Δx\|=max\|Δv\|=0，GPU 上逐 bit 一致（atomic-free 归约） |

## 结果

### 1. 双跑位级确定性（硬卖点）
两次相同初始条件的运行（300k 颗粒，3000 步），逐步积分后比对：

```
GPU (RTX 4090):  max|Δx| = 0.0e+00 m   max|Δv| = 0.0e+00 m/s   → BITWISE IDENTICAL
```

**GPU 上也逐 bit 一致**（RTX 4090 实测）。
simtalks 的接触归约 **无 atomic-add**（每线程只写自己的 slot，固定顺序求和），所以浮点
求和顺序在 GPU 上也确定 → 结果逐 bit 可复现。EDEM 等用 GPU atomic-add 累加接触力，
求和顺序随线程调度（warp scheduling）变化 → 同 case 两次结果末位 bit 不同，**这是商业
GPU DEM 的架构性短板，不是可调参数**。
**位级确定性是可复现科研、可调试、以及可微 DEM（案例 4 的前提）的地基。**
（见 `determinism.png`）

### 2. 输送率-转速曲线
扫描螺旋转速（x0.5/1.0/1.5/2.0 基准），出口质量通量随转速 **单调上升**（见 `rate_vs_rpm.png`）。

GPU 全规模（300k 颗粒，出口质量通量）：

| 转速 (rpm) | 25 | 50 | 75 | 100 |
| --- | --- | --- | --- | --- |
| 通量 (g/s) | 460 | 1318 | 2477 | 3138 |
| 性能 (M pps) | 101 | 97 | 97 | 96 |

### 3. 真实级配 PSD
lognormal 质量基 PSD：r^3 加权（质量）分布服从规格，采样经验 CDF 与解析 CDF 吻合
（见 `psd.png`）。PSD 采样本身也是**确定的**（同 seed 逐 bit 同），与求解器的位级
确定性一脉相承。

### 4. 动画
- **侧视图** (`screw_side.mp4`)：300k 颗粒沿螺旋上升全景，1s 物理时间，150 帧，
  rainbow 速度色图 + 螺旋/壳体 mesh overlay
- **截面视图** (`screw_cross.mp4`)：单螺距截面切片（~12k 颗粒），可见螺旋叶片旋转推动物料

## 对冯教授的价值
- **位级确定性**直接源于架构（atomic-free + CPU/GPU 同源 kernel），不是事后补丁；
- 它是 simtalks 可微护城河（案例 4：autodiff 反解参数）的必要前提——
  梯度要有意义，前向必须逐 bit 确定；
- 商业 DEM（EDEM/Rocky）的 GPU atomic 路径在架构上就放弃了这一点。

## 复现
```bash
# GPU 全规模（需 deck.npz 预打包）
python scripts/showcase/case1_screw.py --from-pack /root/deck.npz \
    --device cuda --mode all
# 动画（1s 物理时间，150 帧）
python scripts/showcase/case1_screw.py --from-pack /root/deck.npz \
    --device cuda --mode animate --n 0 --anim-steps 250000
# 快照（含 mesh overlay）
python scripts/showcase/case1_screw.py --from-pack /root/deck.npz \
    --device cuda --mode snapshot --n 0
```

## 文件
- 脚本：`scripts/showcase/case1_screw.py`（all/sweep/double/smoke/snapshot/render-only/animate）
  + `scripts/showcase/gpu_check.py`（GPU 环境 + 确定性探针）
- 图：`determinism.png`、`rate_vs_rpm.png`、`psd.png`、`screw_snapshot.png`
- 动画：`screw_side.mp4`（侧视）、`screw_cross.mp4`（截面）
- 数据：`result.json`（GPU 300k sweep + determinism）
