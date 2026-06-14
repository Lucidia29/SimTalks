# codex_C02 deterministic reduction review findings

结论：未发现 `simtalks/fluid/poisson_gmg.py` 中 deterministic fixed-order reduction 的正确性或同设备确定性缺陷；未发现残留 `wp.atomic*`、并行写同一 reduction cell、或 float32 中间量。GPU 部分本机无 CUDA driver，不能实测，只能按 brief 做静态推理。

## 1. 正确性

临时校核脚本：`C:\tmp\codex_C02_det_sum_check.py`，未入库。脚本用随机 `fp64` `(n,n,n)` 数组在 CPU 上调用 `PoissonGMG3D._det_sum` 和 `PoissonGMGVar3D._det_sum`，同时额外 spot-check 了 `PoissonGMG2D`。参考值按 brief 使用 `float(arr.sum())` / `float((arr * arr).sum())`；脚本还写了独立的固定 `i,j,k` 顺序 reference，用于确认实现的实际求和序。

结果摘要：

```text
PoissonGMG3D / PoissonGMGVar3D, n = 2,4,8,16,32:
  max relative error vs float(arr.sum())      = 1.035e-14
  max relative error vs float((arr*arr).sum()) = 2.564e-16
  max abs diff vs independent fixed-order sum = 0.000e+00
  max abs diff vs independent fixed-order sumsq = 0.000e+00

PoissonGMG2D spot-check, n = 2,4,8,16,32:
  max relative error vs float(arr.sum())      = 1.310e-14
  max relative error vs float((arr*arr).sum()) = 3.837e-16
  max abs diff vs independent fixed-order sum = 0.000e+00
  max abs diff vs independent fixed-order sumsq = 0.000e+00
```

判断：与 NumPy 朴素参考的 `1e-14` 级差异来自浮点加法结合顺序不同，不是漏项或重复项；与独立复现的 deterministic tree order 完全一致。

## 2. 确定性

逐 kernel 检查：

- `_redk_sum_3d` / `_redk_sq_3d`：launch `dim=(n,n)`，每个 thread 由唯一 `(i,j)` 负责一个 `out[i,j]`。局部 `s` 从 `0.0` 开始，`for k in range(nk)` 固定升序累加；输入只读，输出每 cell 只写一次，无 atomic、无数据竞争。
- `_redj_sum_2d` / `_redj_sq_2d`：launch `dim=n`，每个 thread 由唯一 `i` 负责一个 `out[i]`。`for j in range(nj)` 固定升序；输入只读，输出每 element 只写一次。3D 的 sumsq 路径第二级正确使用 `_redj_sum_2d`，因为平方已在 `_redk_sq_3d` 完成。
- `_redi_1d`：所有 `_det_sum` 调用均以 `dim=1` launch，单线程执行 `for m in range(ni)`，固定升序串行写 `out[0]`。这是最终标量唯一写入点。
- `PoissonGMG2D._det_sum`：`_redj_{sum,sq}_2d -> _redi_1d`，scratch `_red1[n]` 覆盖完整 `n` 个元素，`_acc` 每次由 `_redi_1d` 覆写，不依赖旧值。
- `PoissonGMG3D._det_sum` / `PoissonGMGVar3D._det_sum`：`_redk_{sum,sq}_3d -> _redj_sum_2d -> _redi_1d`，scratch `_red2[n]` 和 `_red1[n]` 均按对应 launch 维度全量覆盖。
- `_mean` / `_l2` 只消费 deterministic `_det_sum` 的标量结果；`_acc.numpy()` 会做 device-to-host 同步，因此 host 读取发生在三个 reduction kernel 完成之后。

反例搜索：

- `n=2` 最粗层：构造函数要求 `n` 为 power-of-two 且 `>=2`。`n=2` 时 3D reduction 是 `(2,2) -> 2 -> 1`，2D 是 `2 -> 1`，没有空 loop、越界或未覆盖 scratch。
- level scratch：`_red1/_red2` 按 `self.sizes` 为每个 level 的 `sz` 预分配；当前 `_zero_mean/_l2` 传入的 `n` 都来自对应 level 的 `L["n"]`，未发现 size mismatch 路径。
- boundary / `top_open`：reduction 不读邻居，边界条件不会改变遍历集合；`top_open=True` 只跳过 gauge `_zero_mean`，但 `_l2` 仍走同一 deterministic sumsq 路径。

判断：在单个 solver 实例单 host 线程的正常调用模型下，同设备双跑应逐位一致。源码层面唯一不能完全证明的是 Warp/NVRTC 编译器是否会启用 unsafe floating-point reassociation；但 loop-carried `s = s + ...` 依赖在源码中是串行固定的，未发现代码层面的不定序入口。

## 3. 对抗性风险清单

- 残留 atomic：`rg "wp\\.atomic|atomic_add|atomic_" simtalks/fluid/poisson_gmg.py tests/test_fluid_gpu_determinism.py tests/test_fluid_poisson_var3d.py` 只命中注释里的 `atomic_add`，未发现实际 `wp.atomic*` 调用。
- float32 中间量：reduction 输入、scratch、局部 `s/v`、`_acc` 均为 `wp.float64`；未发现 reduction 内 `float32` 中间量。
- parallel write same cell：reduction 三阶段的输出索引分别由唯一 `(i,j)`、唯一 `i`、唯一单线程负责，未发现同一输出 cell 多线程写。
- stale scratch：每个 `_det_sum` 会完整覆盖当前 size 的 `_red2/_red1` 和 `_acc[0]`，未发现 stale partial 参与求和。
- GPU 上仍可能漂移的理论路径：如果同一个 solver 实例被多个 host 线程并发调用 `_det_sum/solve`，共享 `_red1/_red2/_acc` 会形成 host-level race；当前代码和测试没有这种调用模型。若 Warp/CUDA 编译配置启用 unsafe FP reassociation，也可能改变单线程 loop 的加法树；这不是当前源码中的显式问题，本机也无法用 CUDA 验证。

除上述非当前路径的理论风险外，未发现会让该 deterministic reduction 在 GPU 上继续漂移的代码路径。

## 4. Pytest

执行命令：

```powershell
python -m pytest tests/test_fluid_gpu_determinism.py tests/test_fluid_poisson_var3d.py -q
```

尾部输出：

```text
.s.s.....                                                                [100%]
============================== warnings summary ===============================
..\..\..\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475
  C:\Users\Rui\AppData\Local\Python\pythoncore-3.14-64\Lib\site-packages\_pytest\cacheprovider.py:475: PytestCacheWarning: could not create cache path C:\_Projects\SimTalks\flow\.pytest_cache\v\cache\nodeids: [WinError 183] 当文件已存在时，无法创建该文件。: 'C:\\_Projects\\SimTalks\\flow\\.pytest_cache\\v\\cache'
    config.cache.set("cache/nodeids", sorted(self.cached_nodeids))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
7 passed, 2 skipped, 1 warning in 10.13s
```

两个 skipped 是无 CUDA driver 下的 CPU/GPU parity gate；CPU 路径和同设备双跑测试均通过。

<!-- codex_C02 done -->
