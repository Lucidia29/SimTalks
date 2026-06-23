# 大规模沉降 — GPU 验证(SimTalks ↔ Rocky)

在有 CUDA GPU 的台式机上跑**大规模沉降**,对比自研 **SimTalks** 与 **Rocky**(经 `RockyDEM`
外部适配器,框架正向驱动)。约定鲁棒(μ_r=0,法向接触主导),度量**床高 / 堆积率**(正确性)
+ **p-steps/s / wall-clock**(吞吐)。这是 Phase B 在笔记本(CPU,N≈3.9k,差 0.8%)之上的 GPU 放大版。

## 前置

- SimTalks 仓库 + Warp,**CUDA 可用**:
  `python -c "import warp as wp; wp.init(); print(wp.get_cuda_device_count())"` 应 > 0。
- Rocky(ANSYS,GPU license)。若 `Rocky.exe` 不在 `C:\Program Files\ANSYS Inc\v251\rocky\bin\`,
  记下路径,第 2 步用 `--rocky-exe` 指定。
- 共享几何 STL 已随包:`validation/angle_of_repose/geometry/`。
- **安装(若用打包文件)**:解压后保持 `simtalks/` 与 `validation/` **同级目录**;装依赖
  `pip install warp-lang numpy pydantic`(GPU 版 Warp 自带 CUDA),或 `pip install -e .`。
  脚本会自动把根目录加入 `sys.path`,无需 `pip install -e .`。**所有命令从解压根目录执行。**

## 规模(用 `--radius` 调,两码用同一个 packing)

| r | ~N | 说明 |
|---|---:|---|
| 6 mm | ~3.9k | dev(笔记本,已验,差 0.8%) |
| 1.5 mm | ~400k | 稳妥大规模 |
| 1 mm | ~1M | full(SPEC 全规模);packing.csv ~80 MB |

显存不够就从 1 mm 退到 1.5 mm。

## 步骤(仓库根目录执行;下例 r = 1 mm)

**0. 生成共享打包(两码同一个文件)**
```
python validation/angle_of_repose/rocky/gen_packing.py --radius 0.001 \
  --out validation/angle_of_repose/results/gpu/packing.csv
```

**1. SimTalks GPU 沉降**
```
python validation/angle_of_repose/run_simtalks.py --settle-only --radius 0.001 --device cuda \
  --packing validation/angle_of_repose/results/gpu/packing.csv \
  --out validation/angle_of_repose/results/gpu/simtalks
```
(SimTalks 自动算 dt 并写进 meta;下一步 Rocky 会**自动用同一个 dt**,不用你抄。)

**2. Rocky GPU 沉降 + 跨码对比(框架经适配器自动驱动 Rocky = forward demo)**
```
python validation/angle_of_repose/run_settle_compare.py --radius 0.001 --device gpu \
  --packing validation/angle_of_repose/results/gpu/packing.csv \
  --simtalks-dir validation/angle_of_repose/results/gpu/simtalks \
  --rocky-dir   validation/angle_of_repose/results/gpu/rocky
  # 台式机 Rocky 在默认路径 C:\Program Files\ANSYS Inc\v251\rocky\bin,无需 --rocky-exe
```
**这一条命令就把 Rocky 跑了**——框架经 `RockyDEM` 适配器无头驱动 Rocky(build →
`--simulate --use-gpu` → export),再做对比。**你不用单独开 Rocky**。dt 默认取 SimTalks 那一步的值。
输出形如:
```
code               N  H_bed mm     phi   p-steps/s  sim wall s
simtalks     1000000     ...      0.54    x.xe+07      ...
rocky        1000000     ...      0.54    x.xe+07      ...
cross-code correctness: dH_bed=..mm (~1%), dphi=.. (~1%)
throughput (gpu): rocky/simtalks = ..x
```

## 看什么

- **正确性**:床高 / φ 跨码应 **~1% 一致**(CPU dev 是 0.8%)。这是约定鲁棒的核心验证——证明自研法向接触在大规模堆积载荷下与 Rocky 吻合。
- **吞吐(重点)**:GPU 才是真效率场。SimTalks(Warp,数千 GPU 线程)应比它自己的 CPU 单线程快**很多**;和 Rocky-GPU 比 p-steps/s——**这才是该拿出去的效率数**(笔记本上 Rocky 5.7× 不算数,Warp-CPU 是单线程,对我们不利)。

## 坑 / 备注

- **Rocky `--use-gpu` 取值**:适配器现用 `--use-gpu 1`(本机无 GPU,未实测)。若 Rocky 报参数错,
  确认你这台的 Rocky GPU 无头语法(可能要 `--gpu-num 0`),改 `simtalks/external/rocky.py` 里的 `dev` 列表即可。
- **dt**:Rocky 用 `--dt` 显式给(= SimTalks 打印值)以对齐;太大不稳,太小变慢。SimTalks 自动算 dt。
- **首次 GPU 编译**:Warp 首跑会编译 kernel(几十秒),正常。
- **结果数据**(`results/gpu/**`)走 `.gitignore`,不入库;只把代码/SPEC 提交。
- 物理配置:e(PP 0.1/PW 0.2)、μ(0.545/0.5)、μ_r=0、Hertz 法向+Tsuji 阻尼、Mindlin 切向——两码严格同配置(SimTalks `hertz_md` == Rocky `mindlin_deresiewicz`)。
```
