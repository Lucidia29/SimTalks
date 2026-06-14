# simtalks 多物理 demo 脚本组

每个 demo 是一个**自包含、CPU 秒级、~30 行**的最小算例，演示一个物理场，
打印关键物理量（带解析对照）。目的：让你亲手跑、建立直觉，不必读测试代码。

配合 [docs/PLAYGROUND.md](../../docs/PLAYGROUND.md)（能力清单 + JSON 工作流）一起看。

## 跑法
仓库根 `C:\_Projects\SimTalks\main` 下：
```powershell
.venv\Scripts\python.exe scripts\demos\demo_01_dry_granular.py
```
首次跑某模块会触发 Warp kernel 编译（~6s），之后缓存秒级。

## 清单（MVP 多物理闭环，每个场一个）
| demo | 物理场 | 看什么 | 状态 |
|---|---|---|---|
| `demo_01_dry_granular.py` | 纯颗粒接触力学 | 能量耗散→静止，零穿墙 | ✅ |
| `demo_02_wall_stress.py` | 网格墙反作用力（应力探针） | 板反力 = 颗粒重量 mg | ✅ |
| `demo_03_thermal.py` | 接触热传导 | 双球温差指数衰减 vs 解析 τ | ✅ |
| `demo_04_cfd_drag.py` | CFD-DEM 曳力沉降 | 终端速度 vs Stokes 解析 | ✅ |
| `demo_05_mbd_mechanism.py` | 多体机构驱动颗粒 | 旋转筒搅动（MBD revolute 驱动墙） | 🔨 待补 |
| `demo_06_fluidized_bed.py` | 流化床 Umf | 压降 Ergun 线→平台 = 床重/面积 | 📐 等 C 两相瞬态 |
| `demo_07_calibration.py` | 可微参数标定 | 给目标行为→autodiff 反解材料参数 | 📐 等 E PoC 合并 |

每个 demo 顶部 docstring 写明"演示什么 + 看什么数字 + 对应的 V&V 测试"。
想深入某个场，去读对应的 `tests/test_*.py`（那是完整 V&V）。
