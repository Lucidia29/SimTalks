# 任务编号: codex_D02_mbd_adversarial_review

## 目标
对 MBD 模块做**对抗性代码审查**，产出 findings 报告。你是第二双眼睛，目标是把
另一个 agent 写的多刚体动力学内核挑出毛病——数学错误、索引错误、数值隐患。
**只写报告，不改任何代码。**

## 上下文
审查对象（全部在本仓库）：
- `simtalks/mbd/kernels.py` — Warp kernels：约束装配（spherical/dot-1/dot-2 基元
  组装 revolute/prismatic/角度驱动）、Schur 补 S=JM⁻¹Jᵀ、单线程稠密 LU、半隐式
  Euler 积分。公式声称按 Nikravesh《Computer-Aided Analysis of Mechanical
  Systems》1988 与 Haug 1989 推导，Baumgarte 1972 稳定化。
- `simtalks/mbd/system.py` — host 层：装配（世界系关节定义→体局部系三元组）、
  初始约束常数测量、步进调度、诊断。
- `simtalks/coupling/particle_mbd.py` — FieldPlugin 耦合：MBD 体姿态驱动网格皮肤
  顶点 + 表面速度数组（fp64→fp32 边界）。
- 设计文档 `docs/mbd_m0_design.md`（含公式定义与符号约定）。
- 已通过的测试：`tests/test_mbd_*.py`（摆周期 1.2e-6、驱动力矩 RMS 2.1e-4、
  曲柄滑块 1.5e-6、双摆跨公式对照、滚筒等价顶点 1.1e-8）。测试绿不代表没有
  潜伏 bug——很多错误在对称工况下不显形，这正是要你来的原因。

## 审查重点（按优先级）
1. **γ（加速度右端项）公式**：对照 dot-1/dot-2/spherical 的标准二阶导推导逐项
   核对符号与系数，特别是 dot-2 的 2(ω×a)·ḣ 交叉项与 b 侧 ω×(ω×d) 项的符号。
2. **Jacobian 块符号约定**：Φ̇ = Jva·va + Jwa·ωa + Jvb·vb + Jwb·ωb 的一致性；
   skew 矩阵行向量方向（cross(d,e) vs cross(e,d)）。
3. **非对称工况盲区**：现有测试关节都在原点附近、轴都是 z、三元组对齐。构造
   思想实验：偏置铰点、斜轴、初始姿态非单位四元数时公式是否仍对？（например
   j_rc 常数测量与 kernel 内重算的一致性）
4. **单线程 LU**：部分主元选择、行交换是否完整（含 rhs）、回代索引、正则化加法
   是否破坏对称性假设；m=1 边界。
5. **四元数约定**：scalar-last (x,y,z,w)；dq = (ω,0)⊗q 世界系 ω 约定与
   quat_rotate/quat_to_matrix 的一致性；归一化时机。
6. **驱动解绕**：j_theta_last 跨步连续化逻辑，ω·dt 接近 π 时的失效模式是否
   该有显式 guard 或文档警告。
7. **Schur 装配索引**：row_a/row_b 与四块的配对枚举是否漏配（ai==bj 等四种
   组合）；固定体（inv_m=0）行的处理。
8. **耦合数学**：bind() 里 `(pts - x) @ rot` 的行向量形式是否等于 Rᵀ(p-x)；
   表面速度用 COM 做 pivot 的正确性（接触 kernel 用 v + ω×(cp - pivot)）。
9. **数值类型**：fp64 kernel 里是否有隐式 fp32 污染；fp64→fp32 边界截断是否
   只发生在皮肤写出。

## 交付物
`docs/review_mbd_m0_findings.md`，格式：
```
# MBD M0 对抗审查 findings (codex_D02)
| # | 严重度(CRITICAL/HIGH/MEDIUM/LOW/INFO) | 位置(file:line) | 问题 | 论证/推导 | 建议修复 |
```
每条 finding 必须给出数学论证或可复现的思想实验，不接受"感觉不对"。
检查过没问题的方面也要列一节"已核对无误项"（防止漏查）。
诚实报告：如果整体没有实质问题，就如实说，不要硬凑 findings。

## 红线
- **禁止修改任何 .py 文件**——只写上述一个 .md 报告。
- 不需要跑长测试；可以跑小型 python 片段验证你的推导（用 .\.venv\Scripts\python.exe）。

## 验收标准
- 报告存在且每条 finding 有论证；
- `git status` 显示除 docs/review_mbd_m0_findings.md 外无新改动。

## 完成动作
报告末尾追加一行: `<!-- codex_D02 done -->`
