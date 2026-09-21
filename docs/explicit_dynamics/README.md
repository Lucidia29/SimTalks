# 显式动力学模块

M1 整合快照（2026-09-21）。代码位于 `simtalks/solid/`，包含 Tet4 主线、可选研究后端与验证工具。**定位是研究原型；原 Biot 工程跌落目标仍未通过。**

| 入口 | 用途 | 限制 |
| --- | --- | --- |
| `FemSolid` | 集中质量 Tet4，小应变及共旋转弹性；Jacobian、极分解与拒绝状态保护 | 共旋转不等于通用有限应变材料；新工况仍需验证 |
| `CartesianHex27PlaneDrop` | Q2/GLL 集中质量、有限 Biot 弹性、平面接触、分块输出与检查点 | 受限 Cartesian 块体；无塑性、任意网格、通用接触 |
| `ConsistentTetSolid` | Tet4/Tet10 一致质量研究参考 | 不替代集中质量主线；接触扩展暂停 |
| `resident_*`、`history_stream` | 驻留状态、接触观测、历史与恢复辅助 | 测试各有适用范围，不承诺任意长期轨迹稳定 |

**S62 的 log-J Neo-Hookean（NH）合成外壳研究核未移入生产 API。** Hex27 接口仍为有限 Biot 模型，不能把 NH 研究成果转述成模块已具备通用外壳求解能力。

## 导航

- [Hex27 接口说明](../hex27_explicit.md)
- [M1 进展与成果](m1/README.md)、[已知问题](m1/KNOWN_ISSUES.md)
- [汇报 PDF](m1/presentation/InverseDyn_M1_Stage_Report.pdf)、[可编辑 PPTX](m1/presentation/InverseDyn_M1_Stage_Report.pptx)、[讲解提纲](m1/presentation/Speaker_Guide.md)
- [集成验证](m1/VALIDATION.md)、[来源索引](m1/SOURCE_INDEX.json)

沿用现有代码路径；参考脚本位于 `scripts/`，回归位于 `tests/`。按仓库安装方式准备 NumPy、SciPy、Warp、pytest 及 pytest-json-report（pip install -e ".[dev]"），再运行 [CPU 检查入口](../../scripts/check_explicit_m1.py)。

完整 S62 复算的大型轨迹、冻结研究核与跨阶段依赖保留在本地证据库，这个精简发布包**不是完整 S62 复现发行包**。本次无新 GPU 实验，无 S63，自动续跑保持停止。


长时段调用 `FemSolid.step` 时，应复用预先分配、与求解器设备及 `mass_precision` 匹配的 `wp.array` 外力。传入主机数组是便捷入口，每步都会分配并拷贝；本次未证明其长时段性能。新增设备一致性防护只做了 CPU 回归，不表示验证了跨设备失败路径。
