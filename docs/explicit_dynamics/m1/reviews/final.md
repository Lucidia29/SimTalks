### 最终独立验证与修复复核报告（Level A 独立审阅）

- **Run ID**: `loop-18692730d59f4acb898e6ec84cf6a025`
- **审阅角色与原则**: 独立只读验证人（Read-only Verifier）。不调用任何外部工具，不修改任何文件系统或源码，仅基于提供之内嵌凭证独立核验。模型一致性不构成数值证明；本次审阅明确不对全部历史数值内核开展逐行穷尽审计，不提供 GPU 硬件认证，不改变既定物理断言阈值。

---

### 一、 审阅范围与基线核验

本次复核针对软件集成审阅（`loop-12c58fac235e497895675b5939c4aba8`）与声称审阅（`loop-6b8e08e0309543c98e02acf048f23f54`）所揭示缺陷的整改闭环情况。

1. **凭据完备性与确定性指标**：
   - CPU 最终回归测试套件：725 项测试被收集，**464 项通过、261 项跳过、0 项失败**，耗时 48.13 s。测试集未降低原有时空收敛断言与物理判定阈值。
   - 代码变更收敛性：全文件 AST 对比证明，除 `FemSolid._resolve_f_ext` 单一方法的入参防御修复外，其余部分与原始研究源码逐 AST 严格一致；原始数据集与计算内核文件未被修改。
   - 封存与来源凭证：15 个工件源哈希已归档，100 个历史封存控制文件哈希保持不变；明确记录一处产品名泛化及修改前后哈希声明。

---

### 二、 历史缺陷修复闭环核验（逐项对照）

#### 1. 软件 [P2]：`FemSolid._resolve_f_ext` 缺乏 Warp 数组输入防御性校验
- **原问题**: `mass_precision == "float32"` 时不校验 `wp.vec3d`；Warp 数组未校验维度 `(n_node,)` 及运行设备，导致异常推迟至底层内核崩溃。
- **核验结论**: **已完全修复**。
  - 修复代码在内核执行前对 `wp.array` 进行了 `dtype`（严格要求与 `mass_precision` 对应为 `wp.vec3` 或 `wp.vec3d`）、`shape`（严格匹配 `(self.n_node,)`）及 `device`（严格匹配 `self.device`）三重校验；
  - 辅助测试 `tests/test_fem_force_inputs.py` 覆盖了 `float32`/`float64` 下的非法类型、长度过短、长度过长、多维 rank 等异常分支，并断言异常抛出前后求解器内部状态（位移、坐标、速度、已有外力）保持严格不变；同时验证了合法 Warp 数组与主机数组单步推进一步的结果逐位等价性。

#### 2. 软件 [P2]：`scripts/check_explicit_m1.py` 对 `item.originalname` 的无保护访问
- **原问题**: pytest item 可能不存在 `originalname` 属性，存在潜在 `AttributeError`。
- **核验结论**: **已完全修复**。代码已改为 `getattr(item, "originalname", getattr(item, "name", None))`，具备标准防御性回退。

#### 3. 软件 [P2]：CPU 跳过机制依赖特定运行器脚本的运行契约声明
- **原问题**: 测试用例未打 `@pytest.mark.skipif`，直接原生运行 `pytest` 会出现 65 个设备不可用报错。
- **核验结论**: **已完全闭环**。`VALIDATION.md` 中以专节“运行约定”声明必须使用 `python scripts/check_explicit_m1.py` 作为集成验收门禁，并明确“261 个跳过项不是 GPU 通过”，合理解释了历史封存测试用例哈希保持不变的工程考量。

#### 4. 声称 [P1]：`Speaker_Guide.md` 第 12 页证据链接目标与文件名错位（阻断项）
- **原问题**: 存在伪装重定向（如 `[S62_STOPPED.json](../README.md)` 等文本与实际链接目标严重矛盾）。
- **核验结论**: **已完全修复，阻断解除**。
  - 第 12 页链接已逐一修正为自解释名称并精准对齐目标文件：`[README.md](../README.md)`、`[来源索引](../SOURCE_INDEX.json)`、`[集成验证与审查](../VALIDATION.md)`、`[S62_STOPPED.json](../evidence/S62_STOPPED.json)`；
  - 补充了实体证据文件 `docs/explicit_dynamics/m1/evidence/S62_STOPPED.json`，包含了停机声明、哈希指纹、历史审阅 Run ID、自动化任务删除回执及 `original_Biot: FAIL_RETAINED`、`real_material: NOT_ESTABLISHED` 关键边界声明，无悬空或虚假重定向链接。

#### 5. 声称 [P2]：`m1/README.md` 第 5 项时空筛查表述易引发“时空联合通过”误解
- **原问题**: 并列列出成对时间/空间筛查，易使读者误判为时空联合收敛。
- **核验结论**: **已完全修复**。已明确标注“分别完成 S61 成对时间筛查与 S62 成对空间筛查（两阶段网格不同，资格未组合）”。

#### 6. 声称 [P2]：`Speaker_Guide.md` 第 7 页存在相同图片的冗余引用
- **核验结论**: **已完全修复**。合并为单一条目并注明原 NPZ 保留于本地。

#### 7. 声称 [P2]：`Speaker_Guide.md` 第 4 页归档阶段文件名泛化混淆
- **核验结论**: **已完全修复**。链接文本已全面更新为具象阶段名（`S18_gate.json`、`S32_gate.json`、`S45_report.md`、`S62_report.md`）。

#### 8. 声称 [P2]：`VALIDATION.md` 审核状态生命周期闭环微差
- **核验结论**: **已完全修复**。`VALIDATION.md` 与 `REVIEW_ADJUDICATION.md` 完整记录了前序审查 Run ID、裁决矩阵及本轮最终独立复核的前置说明，时序与交付状态完全吻合。

---

### 三、 增量修复引入性检查与新发现项（P0 / P1 / P2）

本次审查未发现新增阻断性缺陷（P0 = 0，P1 = 0）。针对新修改的代码路径提出 1 处微小防御性/性能边界建议（P2）：

#### 1. [P2] `simtalks/solid/fem_explicit.py:1731-1736` 主机端外力每次步进均触发设备内存重新分配
- **优先级**: P2
- **位置**: `simtalks/solid/fem_explicit.py:1731-1736`（`_resolve_f_ext` 主机数组分支）
- **复现与现象**:
  ```python
  arr = np.ascontiguousarray(f_ext, dtype=host_dtype)
  if arr.shape != (self.n_node, 3):
      raise ValueError("f_ext must be (n_node, 3)")
  return wp.array(arr, dtype=device_dtype, device=self.device)
  ```
  当调用方在显式积分高频时间步循环（如数十万至数百万步）中传入主机端数组（`np.ndarray` 或嵌套列表）时，该分支将在每个步长内通过 `wp.array(...)` 触发一次显存分配与 Host-to-Device 数据搬运。对于 CPU 模式这会导致不必要的临时数组分配，对于 GPU 模式可能引发显著的内存碎片与极高的时间开销。
- **违反应规/期望行为**: 高性能数值接口应对高频时间步内的数据转移与重复分配保持防御，或在文档与类型标注中明确说明设备数组优先约定。
- **收敛修复方向**:
  在 `_resolve_f_ext` 的方法文档（docstring）或 API 说明中显式标注：主机数组传入仅作为低频/单步测试的便捷入口；对于长时段显式动力学模拟，强烈要求调用方预先分配设备端 `wp.array` 并直接传入，避免高频循环内的分配开销。

---

### 四、 综合裁决

1. **核心阻断已完全消除**：此前由声称审查发现的 P1 级链接错位与虚假目标已被彻底修正，相关停机凭证与索引文件均已实际入包且哈希可查。
2. **软件接口稳固可信**：新增的输入防护在求解器状态变更前完成了所有维度的防御性检查，且具备完备的回归用例支撑；历史数值算法代码保持封存状态，未发生非授权改动。
3. **发布边界清晰严守**：原 Biot 失败（`FAIL_RETAINED`）、材料模型未经验证（`NOT_ESTABLISHED`）、时空资格不得拼接、无 GPU 硬件资质背书等边界在文档、提纲及停机 JSON 中均保持高度一致。

Gate: PASS_WITH_NOTES
