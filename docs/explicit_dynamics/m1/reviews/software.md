### 软件集成验证报告（Level A 独立审阅）

- **Run ID**: `loop-12c58fac235e497895675b5939c4aba8`
- **审阅角色与模式**: 独立只读验证人（Read-only Verifier），无外部系统/工具交互，仅基于提供之内嵌凭证审查。
- **基线分支与集成范围**: Base `main a24f01b8160095fea55e28f7d7fbd19274fbd116`；将个人合成显式动力学研究代码合入 `simtalks` 模块范围。

---

### 一、 审阅范围与核心边界声明

1. **明确非详尽审阅声明**：
   **本审阅明确并非对每一个历史数值内核（historical kernels）的逐行物理/数学穷尽审阅**。本次软件集成未修改底层数值算法（56 个个人源代码及测试文件均保持源哈希复制，仅针对 1 处通用产品名字符串做了泛化）；集成边界仅涵盖导出符号、元数据补全、CPU 运行器及文档接入。
2. **免责与资格范围**：
   GPU 及数值物理重新认证（re-qualification）明确不属于本集成范围。**CPU 测试集通过绝不代表证明了 GPU 硬件上的运行等价性或材料物理真值**。外部数据仅包含自主代码与合成算例，严禁推断超出 Level A 软件集成之外的物理保证。

---

### 二、 验收准则核验结论

| 准则项 | 预期要求 | 凭据核验结果 | 判定 |
| :--- | :--- | :--- | :--- |
| **依赖闭包 (Dependency Closure)** | 导出符号所需第三方库与运行器依赖完整声明 | `pyproject.toml` 已包含 `scipy`（供 `ConsistentTetSolid` 的 `scipy.linalg.eigh`）与 `pytest-json-report`（`dev` 可选依赖），AST 模块闭包与收集通过。 | **满足** |
| **公共 API 兼容性** | 维持 `FemSolid` 基线调用签名与默认行为 | `__init__` 维持原有参数顺序，新增 `kinematics="small_strain"` 与 `mass_precision="float32"` 均设为默认值；`step(dt, f_ext=None)` 保留同步 kick-drift 签名。 | **满足** |
| **默认设定保全** | Tet4 lumped / small_strain 保持默认 | `kinematics` 默认 `small_strain`；可选一致质量 `ConsistentTetSolid` 作为独立类导出，未替换默认 `FemSolid`。 | **满足** |
| **CPU 筛选合规性** | 测试筛选不可掩盖 CPU 本身缺陷 | `scripts/check_explicit_m1.py` 仅跳过显式 `cuda` 参数用例及 2 个纯 GPU 专用测试，未放松断言阈值。454 pass / 261 skip / 0 fail。 | **满足** |
| **产物与数据安全** | 无专有/客户数据，无大二进制残留 | 82 个暂存文件（~3.27MB），已清理 17 个草稿/缓存（38.5MB），100 个封存控制哈希一致，无 GPU/S63 专有数据。 | **满足** |

---

### 三、 具体发现项（P0 / P1 / P2）

本次集成未发现阻断集成的 P0（致命/阻断）与 P1（功能严重降级）缺陷，发现 3 处 P2（健壮性/防御性）改进项：

#### 1. [P2] `simtalks/solid/fem_explicit.py:1722-1728` (`_resolve_f_ext`) 对 Warp 数组输入缺乏防御性校验
- **优先级**: P2
- **位置**: `simtalks/solid/fem_explicit.py:1722-1728`
- **复现与现象**:
  ```python
  if isinstance(f_ext, wp.array):
      if (self.mass_precision == "float64"
              and f_ext.dtype != wp.vec3d):
          raise TypeError(...)
      return f_ext
  ```
  当 `self.mass_precision == "float32"`（默认设置）时，若调用方传入 `dtype=wp.vec3d` 的 `wp.array`，该判断分支直接穿透返回；此外，当 `f_ext` 为 `wp.array` 时完全未校验其形状（对比 `np.ndarray` 分支则有 `arr.shape != (self.n_node, 3)` 校验）。若传入长度不匹配或类型不匹配的 Warp 数组，错误将在底层 `_integrate` 内核 launch 时引发底层 Warp 异常或越界访问，而非在 Python API 入口抛出语义明确的 `TypeError`/`ValueError`。
- **违反应规/期望行为**: 公共 API 输入参数校验应对 `wp.array` 与 `np.ndarray` 提供对称的数据类型与维度防御检查。
- **收敛修复方向**:
  ```python
  if isinstance(f_ext, wp.array):
      expected_dtype = wp.vec3d if self.mass_precision == "float64" else wp.vec3
      if f_ext.dtype != expected_dtype:
          raise TypeError(f"f_ext dtype must be {expected_dtype}, got {f_ext.dtype}")
      if f_ext.shape[0] != self.n_node:
          raise ValueError(f"f_ext length must match n_node ({self.n_node}), got {f_ext.shape[0]}")
      return f_ext
  ```

#### 2. [P2] `scripts/check_explicit_m1.py:30` 对 `item.originalname` 的无保护访问
- **优先级**: P2
- **位置**: `scripts/check_explicit_m1.py:30`
- **复现与现象**:
  ```python
  if gpu_parameter or item.originalname in GPU_ONLY:
  ```
  代码假定所有经过 `pytest_collection_modifyitems` 的 `item` 均具备 `originalname` 属性。在不同版本的 pytest 或自定义测试集合器（Collector/Non-Function Item）下，非参数化对象可能未设置 `originalname` 或为 `None`，存在引发 `AttributeError` 的风险。
- **违反应规/期望行为**: 测试钩子应对 pytest 内部属性访问保持防御性。
- **收敛修复方向**:
  改为 `getattr(item, "originalname", getattr(item, "name", None)) in GPU_ONLY`。

#### 3. [P2] CPU 测试跳过机制依赖特定运行器脚本而非测试本身标记
- **优先级**: P2
- **位置**: `scripts/check_explicit_m1.py` 与 `tests/` 测试集
- **复现与现象**:
  为了严格封存历史测试文件哈希与严格断言，测试文件内部未添加 `@pytest.mark.skipif(not wp.is_cuda_available(), ...)`，跳过逻辑由 `check_explicit_m1.py` 的 `CpuOnly` 插件外挂注入。若外部开发者或未配置的 CI 直接在 CPU 环境执行原生 `pytest tests/`，将出现 65 个 device-required 失败。
- **违反应规/期望行为**: 开发与 CI 操作说明必须明确运行契约，避免非预期报错引发混淆。
- **收敛修复方向**: 在 PR 说明与 CI 配置文件中明确必须使用 `python scripts/check_explicit_m1.py` 作为集成验收门禁，或在顶层受控增加环境感知配置。

---

### 四、 未证明风险与剩余不确定性 (Remaining Uncertainty)

1. **GPU 执行正确性未背书**：当前 454 个通过的测试均运行于 CPU 模式（`CUDA_VISIBLE_DEVICES = "-1"`, `wp.config.enable_cuda = False`）。CUDA 内核的执行路径、原子操作、规约行为以及跨架构舍入误差尚未在硬件上确认。
2. **大尺寸形变与物理真实性未证明**：本次集成代码属于受限研究快照（synthetic explicit-dynamics research），所有测试均为合成几何和基准工况，不能直接推断为符合真实物理工况的工程级交付物。
3. **Windows 命令行长度限制遗留**：此前出现的 `WinError 206` 说明 Windows 环境对大 patch 参数极为敏感。后续合并与打包流程中应持续防范命令行超长问题。

---

Gate: PASS_WITH_NOTES
