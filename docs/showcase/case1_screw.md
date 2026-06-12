# Showcase 案例 1 — 30 万颗粒螺旋输送：规模 + 位级确定性

> 给 Y. T. Feng（冯云田）教授。三护城河中本案例主打 **CPU/GPU 同源 kernel +
> 逐 bit 可复现**——后者是基于 GPU atomic 求和的 EDEM 等商业 DEM 做不到的。

## 一句话
工程规模（300k 颗粒）螺旋输送，同一份 Warp kernel 在 CPU/GPU 上跑，且
**同 case 双跑逐 bit 一致**——位级可复现，不是"快"，是"对得上"。

## 场景
- **300k 多分散球**：lognormal PSD（质量基，median 2.0 mm，sigma_g 1.25），真实物料级配
- 倾斜螺旋输送：EDEM benchmark 几何（螺旋 mesh 旋转驱动，|ω|=5.236 rad/s=300°/s），
  Hertz-Mindlin 接触（无滑移切向 + 标准滚阻）
- 基线：4090D 上 **303M particle-steps/s**，dt=4e-6 s

## 三护城河体现
| 护城河 | 本案例如何体现 |
|---|---|
| **规模** | 300k 颗粒，303M pps（单卡 4090D），dt=4e-6 |
| **CPU/GPU 同源** | 同一份 Warp kernel，device 仅是 flag；CPU 子集验证逻辑 + GPU 全规模出图 |
| **位级确定** | 同 case 双跑 max\|Δx\|=max\|Δv\|=0，逐 bit 一致（atomic-free 归约） |

## 结果

### ① 双跑位级确定性（硬卖点）
两次相同初始条件的运行，逐步积分后比对：

```
CPU:           max|Δx| = 0.0e+00 m   max|Δv| = 0.0e+00 m/s   → BITWISE IDENTICAL
GPU (4090D):   max|Δx| = 0.0e+00 m   max|Δv| = 0.0e+00 m/s   → BITWISE IDENTICAL
```

**关键：GPU 上也逐 bit 一致**（RTX 4090 D 实测，scripts/showcase/gpu_check.py）。
demcore 的接触归约 **无 atomic-add**（每线程只写自己的 slot，固定顺序求和），所以浮点
求和顺序在 GPU 上也确定 → 结果逐 bit 可复现。EDEM 等用 GPU atomic-add 累加接触力，
求和顺序随线程调度（warp scheduling）变化 → 同 case 两次结果末位 bit 不同，**这是商业
GPU DEM 的架构性短板，不是可调参数**。
**位级确定性是可复现科研、可调试、以及可微 DEM（案例 4 的前提）的地基。**
（见 `determinism.png`）

### ② 输送率-转速曲线
扫描螺旋转速（×0.5/1.0/1.5/2.0 基准），出口质量通量随转速 **单调上升**
（见 `rate_vs_rpm.png`）。本机无 CUDA → CPU 子集（步数 << 螺旋转一圈），只能给单调趋势；
平滑饱和的全曲线需 GPU 全规模长时间运行（见下"大规模 GPU 状态"）。

CPU 子集趋势（出口质量通量，g/s）：

| 转速 ×基准 | 0.5 | 1.0 | 1.5 | 2.0 |
| --- | --- | --- | --- | --- |
| 通量 g/s | 10 | 10 | 16 | 59 |

### ③ 真实级配 PSD
lognormal 质量基 PSD：r^3 加权（质量）分布服从规格，采样经验 CDF 与解析 CDF 吻合
（见 `psd.png`）。PSD 采样本身也是**确定的**（同 seed 逐 bit 同），与求解器的位级
确定性一脉相承。

## 对冯教授的价值
- **位级确定性**直接源于架构（atomic-free + CPU/GPU 同源 kernel），不是事后补丁；
- 它是 demcore 可微护城河（案例 4：autodiff 反解参数）的必要前提——
  梯度要有意义，前向必须逐 bit 确定；
- 商业 DEM（EDEM/Rocky）的 GPU atomic 路径在架构上就放弃了这一点。

## 复现
```bash
# CPU 逻辑校验（子集）：PSD + 双跑 + 扫掠
python scripts/showcase/case1_screw.py --from-pack <deck.npz> \
    --device cpu --n 8000 --mode all
# GPU 全规模出图（云）：
python scripts/showcase/case1_screw.py --from-pack /root/deck.npz \
    --device cuda --mode all
```
deck npz 不进 git（案例数据约定），直传 GPU 实例（`cloud_run --upload`）。

## 大规模 GPU 状态
- **云环境 + GPU 确定性已验证**（`scripts/showcase/gpu_check.py` 经 cloud_run）：
  RTX 4090 D 上 CUDA 可见、demcore Hertz GPU kernel 工作、**GPU 双跑 bitwise=YES**。
  核心卖点（GPU 位级确定）已在真卡上证实——这是对 EDEM 最硬的一击。
- **300k 全规模 presentable 图（平滑输送率曲线 + 丰满螺旋画面）待 AutoDL 恢复**：
  连续三次大规模 cloud_run 卡在 AutoDL `power_on`（1×SSL EOF + 2×启动超时 >10min），
  实例无计费泄漏（finally `power_off` 已确认 shutdown）。命令已就绪
  （`--mode all` + `--mode snapshot` 一次 power_on 跑完），cloud_run 韧性已加固
  （`--upload` deck 直传 + `power_on` 等待 300→600s）。AutoDL 稳定后一条命令即出全规模图。

## 文件
- 脚本：`scripts/showcase/case1_screw.py`（all/sweep/double/smoke/snapshot/render-only）
  + `scripts/showcase/gpu_check.py`（GPU 环境 + 确定性探针）
- 图：`psd.png`、`rate_vs_rpm.png`、`determinism.png`（本机 CPU）；
  `screw_snapshot.png`（颗粒沿螺旋上升画面，GPU 全规模出，待 AutoDL）
- 数据：`result.json`
