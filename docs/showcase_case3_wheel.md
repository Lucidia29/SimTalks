# Showcase 案例 3 — MBD+DEM terramechanics：单 grouser 轮压沙

**护城河**：多体动力学 ↔ DEM 双向力回馈是 simtalks 的一等公民（M0.3 上行 wrench gather，
atomic-free、位级确定）。正对 FDEM 颗粒-结构耦合方向。

## 模型

单 grouser 轮（带齿圆柱 mesh，程序化生成、闭合 2-流形）压入 RCP 密实沙床（radius-growth
packer + 重力沉降，实体壁沙箱）。MBD 试验台架完全复刻土槽（soil bin）协议——**纯装配，
零求解器改动**：

```
GROUND --prismatic(x)-- carriage --prismatic(y)-- slider --revolute(z)+driver-- wheel
        （速度源）          （沉陷自由度）            （angle driver 定转速）
```

- **定滑转协议**（V&V 扫掠）：carriage 取土槽量级质量（1e6 kg）+ 初速 v_x —— 土反力
  （~10 N）整跑只扰动它 ~1e-6 m/s，滑转率 i = 1 − v_x/(ωR) 锁定在指令值，而挂钩牵引力
  是**测出来**的（不是施加的）。
- **自由前进演示**：carriage 轻量化、静止起步——轮只靠回馈的颗粒推力加速前进。

**全部观测量都流经 M0.3 上行耦合链**（mw staging → 两段 gather → f_ext/t_ext →
mbd.step → 乘子）：

| 量 | 来源 |
|---|---|
| 挂钩牵引力 DP | ⟨f_ext[wheel]·x̂⟩（土对轮推力） |
| 垂直载荷闭合 | ⟨f_ext[wheel]·ŷ⟩ ≈ W（静载验证 <12%） |
| 驱动扭矩 T | angle driver Lagrange 乘子 |
| 沉陷 z | bed_top + R_lug − 轮心 y |

## 对标锚（Bekker / Wong terramechanics）

GPU campaign（RTX 4090D，11.3k 颗粒，R/r≈17）实测：

1. **牵引-滑转曲线**：DP/W 随滑转 i 单调上升 **−0.071 → +0.206**（i=0.10→0.75），
   **DP=0 自推进点 ≈ i=0.18**——低滑转 DP 为负（运动阻力 = 推土+压实 > 剪切推力，轮需被
   拖动），跨过后转正、趋饱和。这正是 Wong 牵引-滑转曲线的 towed→driving 过渡。

   | i | 0.10 | 0.20 | 0.35 | 0.50 | 0.65 | 0.75 |
   |---|---|---|---|---|---|---|
   | DP/W | −0.071 | +0.024 | +0.049 | +0.094 | +0.115 | +0.206 |
   | z (mm) | 9.0 | 9.8 | 12.6 | 15.9 | 22.4 | 30.0 |

2. **压力-沉陷幂律**（静载，载荷闭合 99.1–100.2%）：拟合 **z ∝ W^0.62**（W=9.8→93 N，
   z=6.6→25.9 mm），幂指数落 Bekker 砂土经验带 n≈0.6–1.1。
3. **扭矩-推力一致性**：T/R（4.3→11.2 N）全程 ≥ DP，差值即运动阻力——上行力矩回馈
   （driver 乘子）与挂钩力 自洽。
4. **滑转-沉陷**（动态）：沉陷随滑转 9.0→30.0 mm 单调升（高滑转挖掘加深），经典趋势。
5. **位级确定性**：同 case 双跑 f_ext/t_ext/body pose/颗粒态 bitwise 一致
   （tests/test_showcase_wheel.py，atomic-free gather，EDEM 做不到）。

**自由前进**（轻 carriage、静止起步）：轮纯靠回馈颗粒推力自推进，2.4 s 走 **0.287 m**，
稳态速度 0.190 m/s（ωR=0.232 → 自由滑转 ≈0.18，与上面 DP=0 点自洽）。

## 文件

- `scripts/showcase/wheel_rig.py` — 台架装配（轮 mesh 生成、沙床、MBD 链、采样）
- `scripts/showcase/case3_wheel.py` — 三相 CLI：statics / sweep / visual（+--quick）
- `tests/test_showcase_wheel.py` — mesh 闭合性 + 静载平衡 + 牵引方向 + bitwise 双跑
  （设备自适应：cuda-if-available，sim+MBD 同设备）
- 图：`docs/figs/case3/case3_wheel_curves.png`、`case3_wheel_panels.png`

## 运行规模与复现

CPU/GPU 同源 kernel，`device()` 运行时自动选 cuda（不可用回落 cpu）；sim 与 MBD 同设备
（跨设备 launch 在 CUDA 上硬 segfault，台架强制同设备）。三档配置：

| 配置 | 颗粒数 | R/r | 用途 |
|---|---|---|---|
| `--quick` | ~1.7k | 13 | 开发 smoke / 单元测试床 |
| 默认 (FULL) | ~3.3k | 13 | 本机 CPU 验证 |
| `--gpu` (FULL_GPU) | ~11k | 17 | GPU 交付（RTX 4090D，全 campaign ~40 min） |

```bash
# 全 campaign（分相子进程，避开同进程多台架累积坑）：
for ph in bed statics sweep visual plots; do
  python scripts/showcase/case3_wheel.py $ph --gpu
done
# 床缓存按配置签名落 out/，可断点续跑
```

**GPU gate（合并前必做，已在 RTX 4090D 完成）**：M0.3 耦合 `test_mbd_coupling.py` **4/4** +
台架 `test_showcase_wheel.py` **3/3**，真 CUDA 上**零 segfault**——设备自适应测试确实跑在
cuda、跨设备 launch 路径验证通过。

## 一句话

**MBD 机构与 DEM 颗粒在一个时间步里双向闭环——轮子转多快是电机定的，走多快是沙子
"算"出来的；整条链 atomic-free、双跑逐 bit 复现。**
