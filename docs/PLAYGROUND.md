# simtalks 能力清单 + 手动跑算例工作流

> 面向 Rui 自己上手试算。最后更新 2026-06-11（main HEAD f0a71d6）。
> 区分**能跑的**（main 已合并）/ **在做的**（feat 分支，V&V 绿未合）/ **设计中**。

---

## A. 能力清单（当前物理引擎达到什么程度）

成熟度：✅ main 已合并可跑　🔨 feat 分支在做（未合 main）　📐 设计中
接入：**JSON** = 纯声明式 Scene JSON（最简单）　**Py** = 需 Python 脚本（plugin/coupler）

### 接触力学（核心 sim.py）
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 线性弹簧-阻尼接触 | ✅ | JSON |
| Hertz-Mindlin 法向接触（restitution→阻尼） | ✅ | JSON |
| Mindlin 切向历史弹簧 + 库仑摩擦锥回缩 | ✅ | JSON |
| EPSD 滚动阻力 | ✅ | JSON |
| 多材料 + 材料对组合规则（E*/G* 串联、摩擦取小） | ✅ | JSON |
| 自动稳定步长（Rayleigh 判据，safety 0.2） | ✅ | JSON |
| 全局粘性阻尼（准静态松弛） | ✅ | JSON |
| **完整 Mindlin-Deresiewicz 部分滑移**（修近法向 e_t） | 🔨 B | — |

### 边界
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 轴对齐盒壁（6 面独立：墙/开口/周期） | ✅ | JSON |
| 开口面出流删除（EDEM 风格，计数无静默） | ✅ | JSON |
| 周期边界 v1（位置回卷；**不跨界接触**） | ✅ | JSON |
| STL 三角网格边界（最近点接触） | ✅ | JSON |
| 网格刚体规定运动（平移 / 绕轴旋转） | ✅ | JSON |
| 网格反作用力/力矩探针（墙应力 σ=F/A） | ✅ | **Py** |

### 颗粒生成
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 显式位置（小场景/测试） | ✅ | JSON |
| 体积填充（半径生长至 jamming，target_phi） | ✅ | JSON |
| 盘面注入器工厂（rate / mass_rate / 调度窗 / 出域回收） | ✅ | JSON |
| 多分散填充（指定半径分布，绝对半径语义） | ✅ | JSON |
| 粒径分布：fixed / uniform / normal / lognormal | ✅ | JSON |
| PSD 基：number / mass / volume | ✅ | JSON |

### 多球团簇（非球形颗粒）
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 模板库：dumbbell / linear / triangle / tetrahedron / explicit | ✅ | JSON |
| 四元数姿态盖章（identity / explicit / random） | ✅ | JSON |
| 团簇刚体动力学（体坐标 Euler 方程 + 陀螺项） | ✅ | JSON |

### 键合 / 内聚
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 平行键 BPM（轴/剪/扭/弯 + 最大应力断裂） | ✅ | JSON |
| 简化 Willett 液桥毛细力（pendular，湿颗粒） | ✅ | JSON |

### 多物理场耦合
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 接触热传导（Batchelor-O'Brien 缩窄导热） | ✅ | **Py** |
| CFD-DEM 单向曳力 + 浮力（Stokes / Schiller-Naumann） | ✅ | **Py** |
| 固定床压降 vs Ergun（准1D 双向 back-reaction） | ✅ | **Py** |
| 单相 CFD 求解器（MAC 2D + GMG 压力泊松，方腔 vs Ghia） | ✅ | **Py** |
| **3D CFD（GMG 3D + MAC 3D）** | 🔨 C | — |
| **流化床两相瞬态 → Umf** | 📐 C | — |

### 多体动力学 MBD（机构 / 驱动边界）
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 最大坐标系刚体 + 关节（spherical/revolute/prismatic）+ 驱动 | ✅ | **Py** |
| Baumgarte 稳定化 + Schur 补求解 | ✅ | **Py** |
| MBD 体驱动网格边界（下行：机构→DEM 墙） | ✅ | **Py** |
| **DEM 接触反力回馈 MBD（上行：双向闭环）** | 🔨 D | — |

### 可微（autodiff 标定）
| 能力 | 成熟度 | 接入 |
|---|---|---|
| 摩擦/滚阻参数标定 PoC（tape 反传 + tBPTT） | 🔨 E | 实验 |
| CFD-DEM 曳力系数闭合反解 PoC | 🔨 E | 实验 |

### 工程底座
| 能力 | 成熟度 |
|---|---|
| CPU/GPU 同源 kernel（同一代码，device 切换） | ✅ |
| 位级确定性（零原子接触核，双跑 bitwise 一致） | ✅ |
| Checkpoint 存档/续算（接触历史持久化） | ✅ |
| 输出：VTP（ParaView）/ HDF5 / report.json | ✅ |
| PNG 快照（pyvista 离屏渲染） | ✅ |
| EDEM 工程文件导入（deck/几何/快照） | ✅ |
| MCP server（agent 通过工具调用跑仿真） | ✅ |
| 吞吐：~3 亿 颗粒·步/秒（4090D，百万颗粒级） | ✅ |

**一句话总结**：单相颗粒力学（接触/边界/生成/团簇/键合/湿颗粒）是**完整可生产**的，
纯 JSON 即可跑工业算例；多物理（热/CFD/MBD）核心已通、V&V 绿，但目前走 Python API，
JSON 接线和 3D/双向闭环还在本 sprint 收口。

---

## B. 手动跑算例工作流（已验证）

### 0. 环境（一次性，已建好）
仓库根 `C:\_Projects\SimTalks` 下已有 `.venv`。所有命令用 `.venv\Scripts\python.exe`。
本机无 CUDA → 自动跑 CPU；几百到几千颗粒的算例 CPU 秒级到分钟级够用。

### 1. 三步闭环（JSON 路径，最简单）

**① 写一个 Scene JSON**（或拿 `examples/scenes/` 里现成的改）。

**② 跑：**
```powershell
.venv\Scripts\python.exe -c "from simtalks.forward import run_json; import json; r = run_json(open('examples/scenes/01_settle_box.json', encoding='utf-8').read()); print(json.dumps(r['final'], indent=2)); print('out:', r['output_dir'])"
```
返回的 dict 关键字段：`n_particles` / `steps` / `dt` / `final`（ke、max_speed、finite）/
`removed`（出流计数）/ `slot_overflow`（接触槽溢出，应为 0）/ `energy_history` / `output_dir`。

**③ 看结果：**
- **ParaView**（最可靠）：打开 `out/<dir>/frame_0000.vtp`，点渲染或 Glyph，检查落位/无飞散/无 NaN。
- **PNG 快照**（可选，免开 ParaView）：
  ```powershell
  .venv\Scripts\python.exe -c "from simtalks.io.viz import snapshot; snapshot('out/01_settle/frame_0009.vtp', 'out/01_settle/last.png')"
  ```
- **机器可读**：`out/<dir>/report.json`（同 run_json 返回值）。

### 2. 现成示例地图（examples/scenes/，改这些最快上手）
| 文件 | 展示的物理 | 规模/耗时 |
|---|---|---|
| `01_settle_box.json` | 显式两球落盒（hello world） | 秒级 |
| `02_pour_heap.json` | 注入器堆积成锥 | 快 |
| `03_packed_bed_h5.json` | 体积填充床 + HDF5 输出 | 快 |
| `04_bonded_beam.json` | BPM 键合梁（断裂） | 快 |
| `05_hopper_discharge.json` | **STL 料斗 + 注入器出料** | 中（1200 粒，2s） |
| `06_psd_pour.json` | 粒径分布注入 | 快 |
| `07_wet_bridge_pairs.json` | 液桥毛细力（湿颗粒） | 秒级 |
| `08_clump_settle_box.json` | 哑铃团簇落盒（非球形） | 快 |
| `09_mass_basis_psd_pour.json` | 质量基 PSD 注入 | 快 |

### 3. 改着玩的关键开关（Scene JSON 字段）
```jsonc
// 接触模型：linear（给 kn）或 hertz（给 young + restitution）
"contact_model": {"type": "hertz"},
"materials": [{"name":"glass","density":2500,"young":6e10,"poisson":0.22,
               "restitution":0.8,"friction":0.4,"rolling_friction":0.05}],

// 边界：6 面独立。false=墙，true=出流删除；periodic 轴不能同时 open
"domain": {"lo":[0,0,0],"hi":[0.2,0.4,0.2],"wall_material":"glass",
           "open_faces":[false,false,false,true,false,false],  // 仅 y-hi 开口
           "periodic":[false,false,false]},

// STL 网格边界（assets/meshes/ 有 hopper/chute/drum/inclined_plate/flat_plate/box_open）
"mesh_boundaries":[{"stl_path":"assets/meshes/chute.stl","material":"glass",
                    "translate":[0.1,0.2,0.1],
                    "omega":[0,0,5.0],"pivot":[0.1,0.2,0.1]}],  // 旋转网格

// 生成：注入器（连续）/ packed_bed（填充）/ explicit / clump
"particles":[{"kind":"injector","material":"glass","size":{"type":"lognormal",
              "median":0.004,"sigma_g":1.3,"basis":"mass"},
              "count":2000,"center":[0.1,0.35,0.1],"disk_radius":0.05,
              "rate":3000,"speed":0.5,"seed":1}],

// 键合 / 液桥（可选，加在 Scene 顶层）
"bonds":{"kn":1e8,"sigma_c":1e6,"tau_c":1e6,"gap_factor":0.05},
"liquid_bridge":{"surface_tension":0.072,"volume":1e-12,"contact_angle":0.0},

// 求解器
"solver":{"duration":1.0,"dt":"auto","gravity":[0,-9.81,0],"global_damping":0.0,
          "device":null}   // null=自动；本机=cpu
```
改完存成新 `.json`，重复三步闭环。schema 校验会精确报错（字段级），照着改即可。

### 4. 进阶：Python 路径（多物理，JSON 暂不暴露）
热/CFD/MBD/墙应力探针目前要直接用 `DEMSolver` + plugin/coupler。最小骨架：
```python
from simtalks.particle import DEMSolver
from simtalks.core.couplers import MeshReactionProbe   # 墙应力
# from simtalks.fields.thermal import ThermalField     # 接触热传导
# from simtalks.coupling.particle_fluid import UniformFlowDrag  # 单向曳力

sim = DEMSolver(n=..., radius=..., mass=..., box_lo=..., box_hi=...,
             model="hertz", e_star=..., meshes=[...])
probe = MeshReactionProbe(); sim.register_coupler(probe)   # 或 sim.attach_plugin(ThermalField(...))
for _ in range(nsteps):
    sim.step(dt)
fx, fy, fz = probe.force(0)        # 板 0 受的反力
```
各模块的 V&V 测试（`tests/test_*.py`）本身就是最好的用法示例：
`test_coupling_drag.py`（曳力）、`test_t0_thermal.py`（热）、`test_mbd_*.py`（机构）、
`test_couplers.py`（墙应力探针）。

---

## C. 注意 / 限制（诚实记录）
- **多物理走 Python**：热/CFD/MBD/探针的 JSON 接线还没做（在路线上），目前 Python API。
- **周期边界不跨界接触**（v1 仅位置回卷）——密排横跨周期面会静默丢接触，密相加载用网格墙不用 periodic。
- **近法向斜碰撞 e_t 偏高**（θ<9°，已知，B 正在修完整 Mindlin-Deresiewicz）。
- **3D CFD / 流化床 / MBD 双向闭环**在 feat 分支，未合 main（本 sprint 收口）。
- **大算例上云**：本机 CPU 跑 ~万级颗粒舒适；十万~百万级用云 GPU（4090D，~3 亿 颗粒·步/秒）。
