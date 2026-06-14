# simtalks 结果文件格式规范 v0.1（设计草案）

> 状态：设计阶段（D3 起草，D7 实现）。本规范为**全新独立设计**，不沿用任何既有
> 软件的字节布局/字段命名/层级结构（clean-room 纪律）。
> 容器：HDF5。理由：自描述、分块压缩、并行 I/O、生态成熟（ParaView/h5py/Julia 直读）。

## 设计原则

1. **自描述**：任何读者无需外部文档即可解析（单位、含义随数据存元属性）。
2. **版本化**：根属性 `format_version`，破坏性变更必须升主版本 + 提供迁移器。
3. **帧/时间分离**：定义（不随时间变）与逐帧状态（随时间变）分组，避免重复存储。
4. **可选粒度**：颗粒级默认输出；接触级、bond 级独立开关与独立间隔（接触数据量可
   比颗粒大 1-2 个数量级）。
5. **Agent 可读**：结构稳定、命名语义化，便于 LLM 直接解析与生成查询。
6. **可重启**：包含恢复计算所需的全部隐藏状态（接触历史、时间步状态、RNG）。

## 顶层结构

```
result.h5
├─ /                          (根，全局属性)
│    format_version : "0.1"
│    created_unix   : int64   (创建时间戳，由调用方传入)
│    engine         : "simtalks"
│    engine_version : str
│    unit_system    : "SI"    (m, kg, s, N, K, rad)
│    description    : str
│    model          : "linear"|"hertz"
│    gravity        : float64[3]
│    domain_lo      : float64[3]
│    domain_hi      : float64[3]
│
├─ /materials                 (定义组，不随时间变)
│    names          : str[M]
│    table_<prop>   : float64[M,M]   每个接触属性的 M×M 对表
│                                    (kn,cn,kt,ct,e_star,g_star,beta,mu_s,mu_r)
│    wall_material  : int32          壁面材料索引
│
├─ /topology                  (定义组)
│    n_particles    : int64
│    radius         : float64[N]     (静态;若注入则见 /frames 的 active 掩码)
│    mass           : float64[N]
│    material       : int32[N]
│    particle_id    : int64[N]       稳定全局 id(注入/删除后仍可追踪)
│
├─ /frames                    (逐帧状态组)
│    times          : float64[F]     每帧物理时间
│    steps          : int64[F]       每帧步号
│    /frames/0001/
│        position       : float32[N,3]   (大数据用 float32 + gzip 分块)
│        velocity       : float32[N,3]
│        angular_vel    : float32[N,3]
│        orientation    : float32[N,4]   (四元数;球可省略)
│        force          : float32[N,3]   (可选)
│        torque         : float32[N,3]   (可选)
│        active         : uint8[N]        (注入/删除工况;全活时可省略)
│        scalar_<name>  : float32[N]      (温度等可扩展物理场)
│    /frames/0002/ ...
│
├─ /contacts                  (可选组,独立间隔)
│    /contacts/0005/          (帧号,稀疏于 /frames)
│        pair_i        : int64[C]    (颗粒 id 或负数表示壁面 face)
│        pair_j        : int64[C]
│        point         : float32[C,3]
│        normal        : float32[C,3]
│        overlap       : float32[C]
│        force_normal  : float32[C,3]
│        force_tangent : float32[C,3]
│        type          : uint8[C]    (pp / pw / bond)
│
├─ /bonds                     (可选组,有 bond 模型时)
│    /bonds/0005/
│        pair_i, pair_j : int64[B]
│        force, moment  : float32[B,3]
│        broken         : uint8[B]
│        damage         : float32[B]
│
├─ /history                   (系统级时间序列,每输出帧一行)
│    time, ke, rot_ke, pe_contact, pe_gravity, total_energy : float64[F]
│    n_active, n_contacts     : int64[F]
│    packing_fraction         : float64[F]   (可选)
│
└─ /restart                   (最近一次 checkpoint,可单独写)
     dynamic state + contact-history (ids/xi_t/th_r) + timestep + rng state
     注：当前 simtalks.sim.DemSim.save() 用轻量 npz;D7 将其并入本组。
```

## 数据类型与压缩约定

- 坐标/速度等大数组：`float32` + gzip(level 4) + chunk=(min(N,65536), 3)。
- 定义类小数组：`float64`，不压缩。
- 字符串：HDF5 variable-length UTF-8。
- 每个数据集带 `units` 与 `long_name` 属性。

## 版本与迁移

- `format_version` 语义化（major.minor）。minor 仅追加可选组/数据集（向后兼容读）。
- major 升级提供 `scripts/migrate_<from>_<to>.py`。
- 读取器遇到未知更高 minor 应忽略未知组并告警，不报错。

## 与 V&V/Agent 的接口

- 后处理工具（休止角、流率、能量曲线）只依赖 `/frames` 与 `/history`。
- MCP `query_state` 工具映射到按帧读取 `/frames/<f>`。
- 确定性回放依赖 `/restart` 组完整性（T0-16 已验证 npz 路径位级一致）。

## 待定（D7 实现前确认）

1. 注入工况下 N 变化：方案 A 预分配最大 N + active 掩码（当前倾向）；方案 B 每帧独立 N。
2. 多球团簇/多面体几何的存储（冲刺范围外，预留 `/topology/shapes` 扩展位）。
3. 并行写（多 GPU）时的分块协调（冲刺范围外）。
