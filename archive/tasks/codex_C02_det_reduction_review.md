# 任务编号: codex_C02_det_reduction_review

## 目标
对 `simtalks/fluid/poisson_gmg.py` 中新落地的**确定性定序归约**（替换原 float-atomic 归约）做**独立对抗性审查**：自己推导并验证它（1）正确（求和值与朴素参考一致），（2）确定性（同设备双跑必逐位一致），（3）无任何 atomic / 数据竞争 / 顺序不定。你**不要**预设它是对的——主动找它能错或漂移的地方。

## 上下文（自包含）
C 流的 CFD-DEM 用几何多重网格（GMG）解变系数压力泊松 ∇·(c∇p)=b。原实现用 `wp.atomic_add` 把整个数组求和进一个标量（残差范数 `_l2` + 规范化均值 `_mean`）。GPU 上 atomic-add 的累加顺序由硬件定，fp64 非结合律 → 末位漂移；实测 n=16 时使外层迭代次数在 GPU vs CPU 不一致（平台报告 §7 的 GPU gap）。

本次改为**定序树形归约**（同 DEM 接触归约的 atomic-free 风格）：
- 3D：`_redk_sum_3d/_redk_sq_3d`（每线程 (i,j) 固定升序求和 over k → (n,n)）→ `_redj_sum_2d`（每线程 i 求和 over j → (n,)）→ `_redi_1d`（单线程固定序求和 over i → 标量）。
- 2D：`_redj_sum_2d/_redj_sq_2d` → `_redi_1d`。
- 三个类 `PoissonGMG2D / PoissonGMG3D / PoissonGMGVar3D` 的 `_det_sum/_mean/_l2` 用它；每 level 预分配 `_red2[sz]`(sz,sz)、`_red1[sz]`(sz,) 暂存。

相关测试：`tests/test_fluid_gpu_determinism.py`（双跑 bitwise + CPU/GPU parity，后者需 CUDA 自动 skip）、`tests/test_fluid_poisson{,3d,_var3d}.py`（MMS 二阶）。

## 交付物
`tasks/codex_C02_findings.md`：你的独立审查结论，含：
1. **正确性**：写一个独立脚本（放 /tmp 或临时，不入库），对随机 fp64 (n,n,n) 数组，用你自己的朴素 `float(arr.sum())` 参考核对 `_det_sum`（sum 与 sumsq）在 CPU 上的返回值；报告相对误差。
2. **确定性**：论证（静态分析）为何同设备双跑逐位一致——逐 kernel 检查是否真无 atomic、是否每个输出元素的求和顺序在两次启动间固定、`_redi_1d` 单线程是否真串行固定序。**主动找反例**：有没有哪个 level/边界/n=2 最粗层会破坏它？
3. **对抗**：列出任何你能想到的会让它在 GPU 上仍漂移的路径（如某处残留 atomic、float32 中间量、并行写同一 cell、Warp 对 `for k in range(nk)` 的潜在重排）。若找不到，明确说"未发现"。
4. 跑 `python -m pytest tests/test_fluid_gpu_determinism.py tests/test_fluid_poisson_var3d.py -q` 确认绿（CPU），贴尾部。

## 红线
- 只读 `simtalks/fluid/poisson_gmg.py` 与测试；**不改任何库代码**（你是审查者，发现问题写进 findings，由 C 流修）。
- 临时验证脚本不入库（放系统临时目录）。
- 沙箱无 GPU/无网络——确定性的 GPU 部分靠**代码静态推理**，不要尝试跑 CUDA。

## 验收标准
findings 文件含上述 1-4 四节，正确性给出数值、确定性给出逐 kernel 论证 + 反例搜索、对抗给出显式清单或"未发现"。

## 完成动作
findings 写完后末尾追加一行：`<!-- codex_C02 done -->`
