Run ID: loop-6b8e08e0309543c98e02acf048f23f54

# 独立审查报告 Packet 2：声称、来源与发布边界审计

本审查由独立只读核查员执行，针对 SimTalks 显式动力学模块 M1 阶段个人合成研究快照 PR 进行文本、声称、来源溯源与发布边界审计。本审计不构成工程认证，未引入任何新 GPU 运行或 S63 实验，未进行真实材料标定，亦未改动任何源码或历史封存控制文件。

---

## 总体审计评估

1. **误导性宣称核查（Misleading Claims）**：
   - **通过**。模块各级入口（`docs/explicit_dynamics/README.md`、`m1/README.md`）均在显著位置声明本成果为“个人研究原型”，且反复强调“原 Biot 工程跌落目标仍未通过”。
   - 明确声明 S62 的 log-J Neo-Hookean（NH）合成外壳研究核**未移入生产 API**，生产 Hex27 接口仍为有限 Biot 模型，未将 NH 合成算例成功夸大为生产模块具备通用外壳求解能力。
   - 明确指出两离散网格解之差为“相对差”而非“真值误差”，COM/保存状态核查不等于连续时空接触完备，GPU 耗时非加速比宣称。

2. **历史失败保留核查（Hidden Old Failures）**：
   - **通过**。所有历史负面结论均被完整保留（`FAIL_RETAINED`）：
     - S43 原有限 Biot 伸长越界（约 87.1 μs 拒绝，网格加密与步长减半未消除失败）如实保留在 `S43_report.md`、`KNOWN_ISSUES.md` 与门禁记录中。
     - S50、S57、S58 历史失败保留在 `S62_gate.json`、`S61_gate.json` 和 `KNOWN_ISSUES.md` 中，未被后续成功追溯改写。
     - S62 中 50 μs 与 100 μs 早期诊断窗超限（12.21% 与 6.74%）如实作为失败保留，未因后六个验收窗通过而被掩盖。
     - 集成阶段在无 CUDA 环境下的 65 项设备失败在 `VALIDATION.md` 中完整记录并保留在本地证据中。

3. **模型/时间/空间资质一致性与拼接防范（Qualification & Boundary Splice）**：
   - **通过**。严格遵守资质隔离原则：
     - S61 仅评定为“合成细网格成对时间筛查”（角部 0.0625 mm，背景 2 mm）；
     - S62 仅评定为“合成全时段背景网格成对空间筛查”（角部 0.125 mm，背景 1 mm）；
     - `KNOWN_ISSUES.md` 与 `Speaker_Guide.md` 明确声明二者证据各自独立，严禁将 S61 时间证据移植为 S62 网格全程时间资格，严禁拼接为“同时最细且已验证的组合模型”；`convergence_order`、`restart`、`real_material` 均明确标为 `NOT_ESTABLISHED`，二次接触标为 `RIGHT_CENSORED_AT_2MS`。

4. **导航与可复现性边界（Navigation & Reproducibility Limits）**：
   - **基本合格，存在局部链接缺陷（见具体问题 P1/P2）**。文档清晰说明当前发布包为精简发布包，并非包含完整数十 GB 轨迹的重算发行包；本地清理 17 个草稿/缓存文件（约 38.5 MB），100 个历史封存控制文件哈希复核无变化。但演示提纲最后一页存在证据链接错位与伪装目标问题。

5. **来源溯源与停机边界（Provenance & Stoppage）**：
   - **通过**。主分支隔离基线 `a24f01b8160095fea55e28f7d7fbd19274fbd116` 明确，历史评审 Run ID（`loop-ec23f2adae1f4f4a9df6f0ec6309cbf4`、`loop-285610e22f95491496e14c99ad267317` 等）可追溯；严格落实用户指令在 S62 后停止研发与自动续跑，无私自派生 S63。

---

## 审查发现的具体问题（Findings）

### 问题 1 [P1]：`Speaker_Guide.md` 第 12 页证据链接目标与文件名严重错位

- **优先级**：P1
- **精确位置**：`docs/explicit_dynamics/m1/presentation/Speaker_Guide.md` 第 12 节末尾证据列表
- **证据与复现**：
  ```markdown
  - 证据: [README.md](../README.md)
  - 证据: [REVIEW_GUIDE.md](../SOURCE_INDEX.json)
  - 证据: [review.md](../VALIDATION.md)
  - 证据: [S62_STOPPED.json](../README.md)
  ```
  该处出现多处链接文字与实际跳转目标冲突：
  1. `[S62_STOPPED.json](../README.md)`：显示文本为停机证据 `S62_STOPPED.json`，但 Markdown 目标却是指向 `../README.md`，形成了伪装重定向。
  2. `[REVIEW_GUIDE.md](../SOURCE_INDEX.json)`：显示文本为评审指南文档，目标却指向 JSON 格式来源索引。
  3. `[review.md](../VALIDATION.md)`：显示文本为 `review.md`，目标指向 `VALIDATION.md`。
- **违反应有准则**：文档导航真实性准则与来源可核查性准则。严禁将未包含在精简包中的外部停机证据通过假链接形式指向无关概览文件。
- **最小修复方案**：
  修正链接显示文本以严格匹配目标文件：
  ```markdown
  - 证据: [M1 进展说明](../README.md)
  - 证据: [来源索引](../SOURCE_INDEX.json)
  - 证据: [集成验证](../VALIDATION.md)
  - 证据: [S62 停机记录（保留于本地仓库 research/S62_STOPPED.json）](research/S62_STOPPED.json) <!-- 若该文件未入包，则改为纯文本说明，避免虚假重定向至 README.md -->
  ```
- **客观验收标准**：第 12 页所有超链接文本与实际指向文件内容完全对应，不存在指向目标与显示名称相互矛盾的超链接。

---

### 问题 2 [P2]：`m1/README.md` 第 5 条条目表述易引发“时空联合通过”误解

- **优先级**：P2
- **精确位置**：`docs/explicit_dynamics/m1/README.md` 第 12 行（“已解决的具体问题”第 5 项）
- **证据与复现**：
  条目原文：“5. 合成 NH 外壳完成 2 ms 长时段、成对时间/空间筛查、CPU 保存状态核查及真实 Gemini 审查。”
  在后文表格与 `Speaker_Guide.md` 第 9 页中，明确强调 S61（时间筛查）与 S62（空间筛查）基于不同网格，“时间与空间证据分别成立，资格不能拼接”。此处概括性统称将“成对时间/空间筛查”并列写在同一句中，容易使快查读者误认为同一个算例建立了时空联合资质。
- **违反应有准则**：声称严谨性与资格防拼接准则。
- **最小修复方案**：
  将第 5 项修改为严格区分的表述：
  “5. 合成 NH 外壳完成 2 ms 长时段计算，分别完成 S61 成对时间筛查与 S62 成对空间筛查（两阶段网格不同，资格未组合），完成 CPU 保存状态核查及真实 Gemini 审查。”
- **客观验收标准**：条目明确指出时间与空间筛查为分立阶段完成，避免使用可能产生时空联合收敛误读的连词。

---

### 问题 3 [P2]：`Speaker_Guide.md` 第 7 页存在相同图片的冗余重复引用

- **优先级**：P2
- **精确位置**：`docs/explicit_dynamics/m1/presentation/Speaker_Guide.md` 第 7 节（应力历程空间对照）证据列表
- **证据与复现**：
  ```markdown
  - 证据: [exported plot; raw NPZ retained locally](../evidence/S62_spatial_comparison.png)
  - 证据: [spatial_comparison.png](../evidence/S62_spatial_comparison.png)
  ```
  连续两行使用不同锚文本指向同一个图片文件 `S62_spatial_comparison.png`，属于编辑遗留冗余。
- **违反应有准则**：交付文档精炼与证据清晰性准则。
- **最小修复方案**：
  删除第二行，或合并为单一条目：
  `- 证据: [网格空间应力对照图](../evidence/S62_spatial_comparison.png)`。
- **客观验收标准**：第 7 节证据列表无重复指向相同文件的冗余条目。

---

### 问题 4 [P2]：`Speaker_Guide.md` 第 4 页链接文本沿用阶段内通用名而非归档文件名

- **优先级**：P2
- **精确位置**：`docs/explicit_dynamics/m1/presentation/Speaker_Guide.md` 第 4 节证据列表
- **证据与复现**：
  ```markdown
  - 证据: [FINAL_GATE.json](../evidence/S18_gate.json)
  - 证据: [FINAL_GATE.json](../evidence/S32_gate.json)
  - 证据: [REPORT.md](../evidence/S45_report.md)
  - 证据: [REPORT.md](../evidence/S62_report.md)
  ```
  锚文本使用了归档前的阶段内部泛化名称（`FINAL_GATE.json`、`REPORT.md`），出现重复同名标签，未能体现 `S18`、`S32`、`S45`、`S62` 的阶段区分。
- **违反应有准则**：证据指引可读性与区分度准则。
- **最小修复方案**：
  将锚文本直接改为对应的归档阶段名称：
  ```markdown
  - 证据: [S18 门禁](../evidence/S18_gate.json)
  - 证据: [S32 门禁](../evidence/S32_gate.json)
  - 证据: [S45 报告](../evidence/S45_report.md)
  - 证据: [S62 报告](../evidence/S62_report.md)
  ```
- **客观验收标准**：各链接文字能直观识别所属阶段与文件类型。

---

### 问题 5 [P2]：`VALIDATION.md` 与 `m1/README.md` 针对独立审查状态的时序闭环微差

- **优先级**：P2
- **精确位置**：`docs/explicit_dynamics/m1/VALIDATION.md` 第 27–28 行与 `docs/explicit_dynamics/m1/README.md` 本轮交付段落
- **证据与复现**：
  `m1/README.md` 述及“[集成验证](VALIDATION.md)记录本轮 CPU 回归和真实 Gemini 审查”，采用已记录语气；而 `VALIDATION.md` 中则写为“真实 Gemini 审核正在进行... 审查结论和 Codex 独立裁决完成后补入本目录”。
- **违反应有准则**：交付文档状态生命周期闭环准则。
- **最小修复方案**：
  在本次独立审计完成后，将本报告结果与 Run ID（`loop-6b8e08e0309543c98e02acf048f23f54`）及裁决结论正式回填入 `VALIDATION.md`，将“正在进行”更新为最终状态记录。
- **客观验收标准**：`VALIDATION.md` 包含本次审查的 Run ID 与最终状态，与 `m1/README.md` 保持完全一致的时序状态。

---

## 综合裁决依据

1. **核心合规性完备**：该快照严格恪守“个人研究原型”定位，原 Biot 跌落失败、早期应力空间差超限等均明确标为 `FAIL_RETAINED`；NH 合成核严格限定在研究范畴，未进入生产 API；时间与空间资格严格分离，无资质拼接违规。
2. **零阻断性错误（P0 = 0）**：未发现任何数据伪造、虚假宣称或破坏工程事实的问题。
3. **发现问题范围明确（P1 = 1, P2 = 4）**：仅涉及汇报提纲中的导航链接错位及个别文档措辞微调，通过轻量文本修复即可达成完全闭环，不影响底层成果的真实性与合规性。

Gate: PASS_WITH_NOTES
