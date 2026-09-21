# Cartesian Q2/GLL 显式平面跌落：受限可选后端

入口是 `simtalks.solid.CartesianHex27PlaneDrop`。默认 `FemSolid` / Tet4 路径没有切换。

此后端把 S31 已验收的自主 Q2 计算核接入程序：正对角 GLL 集中质量、固定时间步中心差分、有限 Biot 弹性应变能、六个边界方向的参考面积平面罚接触。原生 Cauchy 应力从真实 Q2 梯度计算，没有平滑、滤波、阻尼、质量缩放或全局质量求逆。

## 可用范围

- 原点起始的轴对齐 Cartesian 长方体，`counts=(nx,ny,nz)` 为单元数，每单元 27 节点；节点按 `np.indices((2*nx+1,2*ny+1,2*nz+1)).reshape(3,-1).T` 排序。
- 均质各向同性材料，SI 单位；E>0、0≤ν<0.5、ρ>0。每个 GLL 点执行正 J、极分解和小弹性伸长区间守卫。
- y=0 无摩擦刚性平面；kappa 单位 N/m³，outer_order 默认 7。接触内方向按二次间隙根裁剪，外方向 Gauss 积分仍需各算例独立细化。
- 固定节点必须给零初始位移和速度。无重力、塑性、任意非结构网格、通用接触或自动网格转换。
- S31 的原始合成跌落收敛资格只适用于对应物理、网格和时间步组合；采用该单元不自动保证每个新算例达标。

## 最小使用示例

```python
from pathlib import Path
import numpy as np
from simtalks.solid import CartesianHex27PlaneDrop, iter_hex27_history

counts = (4, 4, 4)
lengths = np.array([.02, .01, .01])
nodes = np.indices((9, 9, 9)).reshape(3, -1).T * lengths / 8
velocity = np.array([0., -.2, 0.]) + np.cross([0., 0., 10.], nodes-lengths/2)

run = CartesianHex27PlaneDrop(
    counts, lengths=lengths, dt=1e-6, steps=100,
    stream_path=Path("q2_initial"), initial_velocity=velocity,
    probe_points=[[.00926, .00317, .00527]], probe_stride=2,
    chunk_rows=100, device="cuda:0",
)
run.advance(37)
run.save_checkpoint("q2_step37.npz")
resumed = CartesianHex27PlaneDrop.load_checkpoint(
    "q2_step37.npz", stream_path="q2_resumed",
)
resumed.run()

for chunk in iter_hex27_history("q2_resumed"):
    # 标量时刻：chunk["steps"] * resumed.dt
    # 应力时刻：chunk["probe_steps"] * resumed.dt
    scalar = chunk["scalars"]       # (rows, 7)
    stress = chunk["stress_pa"]     # (probe_rows, probes, 3, 3)
final_state = resumed.snapshot()
```

示例目录和检查点必须不存在；API 不覆盖已有结果。`run()` 计算剩余步数并完成输出，`advance(n)` 前进 n 步；`finish()` 只接受已到终点的运行。

## 重启和输出语义

位移属于整数时刻 nΔt，内部速度属于 (n−1/2)Δt。构造函数的 `initial_velocity` 是物理整数时刻速度，程序只在首次初始化做一次半步转换。`snapshot()["velocity"]` 则是整数时刻同步速度。

检查点保存精确位移、前半步速度、固定节点、材料/网格/接触、dt、接受步数、探针位置/采样间隔、已写历史前缀、源码和运行环境指纹。恢复直接装入半步速度并重建当前位移对应的应力、内力与接触缓存。要求同一源码、Python/NumPy/Warp、平台、驱动和设备；当前不支持跨设备迁移或旧版本迁移。

重启必须指定新输出目录，复制保存时的校验前缀；源运行可以继续。失败 trial、输出写入失败或校验损坏都不能发布完成状态，失败运行不能保存有效检查点。

标量列依次为 Px、Py、Pz、同步动能、弹性应变能、接触势能、y 向接触合力。初始行 step=0 必有；应力只在全局 probe_stride 整倍数采样。读取默认拒绝未完成历史；诊断部分输出须显式 `allow_partial=True`。此格式专供 Q2 的标量/原生探针历史，完整节点状态通过 snapshot/checkpoint 获取。

## 资源控制

`hex27_memory_plan` 在构造网格/GPU 数组前检查 int32 索引、模型与检查点暂存包络、输出预算及计划磁盘用量。默认模型综合包络 6 GiB、输出暂存 64 MiB、磁盘 2 GiB。输出容量由预算限制，不随总步数增加；每个图最多 100 步，缓存图数量有固定上限。写入每个 chunk 前还会复核磁盘预算。

`owned_device_bytes` 统计本实例自有数组；包络不含 Warp/CUDA 分配器缓存、运行时、图、驱动和其他进程。它不是系统总显存的硬上限。全程节点状态仍为 O(N+NE)，流式历史只能去除输出对总时长的内存增长。

原始 S31/S32 封存报告与数值门槛位于个人 InverseDyn 研究目录；本模块的通用网格/接触和真实产品跌落资格尚未建立。

Reader 的 memory_budget_bytes 默认 64 MiB，由调用者设置，文件元数据不能扩大该预算。scalars_only=True 仍检查全部数组头和整个文件 SHA，但只解压标量/步序，不检查未选取应力值的有限性。load_checkpoint 同样接受显式 model_budget_bytes/output_budget_bytes/disk_budget_bytes，保存文件里的预算只能进一步收紧调用者上限。

## S34 伸长保护修正

保护仍要求正 J、极分解残差不超过 1e-10，以及主伸长处于 [0.9,1.1]。数值判定采用向内 1e-10 的边界余量：先用 Gershgorin 快速确认；不能确认时，以两个移位对称矩阵的 LDL 正定检查继续确认，边界不确定时拒绝。修正避免合法斜向伸长被保守行界误拒绝，不改变应力、内力、质量或时间积分。

S34 工程外壳仅用于研究适配验证；它没有扩大本接口的 Cartesian 块体范围，也没有取得外壳应力/接触资格。源码指纹已变更，旧检查点仍需原源码和运行环境恢复，不支持跨版本迁移。
