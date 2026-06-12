# Showcase 案例 3 — MBD+DEM terramechanics：单 grouser 轮压沙

**护城河**：多体动力学 ↔ DEM 双向力回馈是 demcore 的一等公民（M0.3 上行 wrench gather，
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

1. **牵引-滑转曲线**：DP/W vs i 单调上升、趋饱和（剪切推力极限）；低滑转处 DP 受运动
   阻力压低。<!-- TODO: 数字回填 -->
2. **压力-沉陷幂律**（静载）：z ∝ W^b，幂指数落 Bekker 经验带。<!-- TODO: b 回填 -->
3. **扭矩-推力一致性**：T/R ≥ DP（差值 = 运动阻力），上行力矩回馈直接给出。
4. **位级确定性**：同 case 双跑 f_ext/t_ext/body pose/颗粒态 bitwise 一致
   （tests/test_showcase_wheel.py，atomic-free gather，EDEM 做不到）。

## 文件

- `scripts/showcase/wheel_rig.py` — 台架装配（轮 mesh 生成、沙床、MBD 链、采样）
- `scripts/showcase/case3_wheel.py` — 三相 CLI：statics / sweep / visual（+--quick）
- `tests/test_showcase_wheel.py` — mesh 闭合性 + 静载平衡 + 牵引方向 + bitwise 双跑
  （设备自适应：cuda-if-available，sim+MBD 同设备）
- 图：`docs/figs/case3/case3_wheel_curves.png`、`case3_wheel_panels.png`

## 一句话

**MBD 机构与 DEM 颗粒在一个时间步里双向闭环——轮子转多快是电机定的，走多快是沙子
"算"出来的；整条链 atomic-free、双跑逐 bit 复现。**
