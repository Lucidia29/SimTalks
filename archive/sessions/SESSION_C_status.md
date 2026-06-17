# Session C Status — 多物理场 (热传导 → CFD-DEM)
updated: 2026-06-13

## 当前任务
**纯 GPU 确定性流体已交付（commit 90fe803 + push，全门禁 388 passed/2 skipped）**——closes 报告 §7 GPU gap。变系数 GMG 的 float-atomic 归约 → atomic-free 定序树形归约。**待 A 在 GPU 机跑两道 CUDA-only gate**（GMG/两相双跑 bitwise + CPU/GPU parity rel<1e-12）实测闭合。已同步 main（ff 到 d2939be）

## GPU 确定性归约（2026-06-13）
- **根因（报告 §7/案例4b）**：变系数 GMG 的 `_l2`/`_mean` 用 `wp.atomic_add` 求和 → GPU 累加序不定 + fp64 非结合 → 末位漂移；实测 n=16 使外层 BiCGStab 迭代数 GPU(16) vs CPU(7) 不一致，dp rel ~1e-6
- **修**：atomic-free **固定升序树形归约** (n,n,n)→redk→(n,n)→redj→(n,)→redi→标量（同 DEM 接触归约风格，每输出元素单线程定序求和、零 atomic）。最长依赖链 ~n/级（非 n³）→ CPU/GPU FMA 差 <1e-12，同设备双跑逐位一致。三个类（GMG2D/3D/Var3D）经共享 `_det_sum`，每 level 预分配 `_red2/_red1` 暂存
- **gate**（tests/test_fluid_gpu_determinism.py）：GMG 双跑 bitwise（含 cycle 数）+ 两相 n=16 双跑 bitwise + CPU/GPU parity rel<1e-12（CUDA-only，A 的 GPU 机跑）；MMS 二阶不退化（test_fluid_poisson{,3d,_var3d}，3D MMS 改 device-adaptive → GPU gate 实跑 GMG GPU 路径，补 §6.1 纯流体覆盖盲点）
- **CPU 实测**：GMG var 双跑 maxdiff 0.0（n=8/16/32），收敛 10-12 cycle ~1e-13；MMS 11/11 绿
- **Codex C02 双盲对抗审：干净通过**——独立校核 `_det_sum` vs 朴素参考差 1e-14（纯 FP 重结合无漏/重项）、vs 独立定序参考 **abs diff 0.0**（逐位）；逐 kernel 确认零 atomic/零竞争/无 float32 中间量/边界·n=2·top_open 无破绽。标记 2 个理论风险（非本次引入）：①同实例多 host 线程并发 race 共享 scratch（已补"不可重入"注记，与既有 level buffer 同性质）②编译器 unsafe FP 重结合（Warp 默认 IEEE-strict，A 的 GPU 双跑 gate 实测证伪）
- provenance #25 补注；commit 90fe803（全门禁 388/2skip）
- **为纯 GPU case4b 伴随铺路**（稳态 adjoint-at-convergence 本身已在案例4b 实现）

## 给 A 流（GPU 验收 + 合并）
- commit 90fe803 已 push origin/feat/fields，cloud_run `git archive HEAD` 就绪
- **两道 CUDA-only gate 待 A 在 GPU 机跑**（本机无 CUDA 自动 skip）：`pytest tests/test_fluid_gpu_determinism.py -v`——`test_gmg_var_cpu_gpu_parity` + `test_two_phase_cpu_gpu_parity`（rel<1e-12）；双跑 bitwise 两测试 device-adaptive，GPU 上即实测 §7 闭合
- 顺带：3D MMS（poisson3d/var3d）已 device-adaptive，GPU gate 会实跑 GMG GPU 路径（补 §6.1 纯流体覆盖盲点）。cavity3d/twophase_bed 仍 hardcode cpu（稳态 march 在小网格 GPU 上 launch-bound，是否也 adaptive 留 A 权衡）

## ✅ Showcase 案例2 已并入 main（A merge 6e8bbb1）+ presentable 图已出（assets/case2_*.png）

## Showcase 案例2 本地层（commit 35b84e3）

## Showcase 案例2 本地层（2026-06-12，commit 35b84e3，门禁 279/279 绿）
- **scripts/showcase/case2_fluidbed.py**：暖启动 u_s 扫描 → 时均入口超额压降；Umf 拐点检测；Ergun/Umf/平台解析；两态导出（速度着色 .vtp + .npz）+ Δp-u_s 曲线 PNG（叠 Ergun 线/Umf/平台）。规模预设带分辨率规则 **row=2n（~8球/cell）+ 床≥4胞深**——可流化的下限（更浅的床会沉降不流化，n=4/2胞深严重欠估 drag，是踩坑学到的）
- **红线 open_faces=WALLS_ALL**：颗粒床必须封壁，否则 EDEM outflow 静默漏光（D 提的通用坑）；测试有行为级验证（封闭床重力下零泄漏）
- **tests/test_showcase_case2.py（门禁）**：快测（Ergun/Umf 解析、合成曲线 Umf 拐点、导出、row=2n 分辨率不变量）+ WALLS_ALL 无泄漏 + **双跑位级一致（atomic-free P2G→T0-16，CPU）** + 集成（medium=2048球 T0-17 尺度，暖启动3点 ~4min）：sub-Umf 在 Ergun 线且近静、super-Umf 压降饱和到床浮重（**实测 0.1% 平台闭合**）、床膨胀上升、钳位响亮有界(<2%)、Umf 拐点在 Ergun 预测的因子内
- **E-INFO-1/2 叶子前置（E 等它启案例4b 曳力反解）**：①流体侧 _beta_gidaspow 读与 G2P 同一 params 块（FluidDEMCoupling 共享 fluid.params，TwoPhaseFluid3D 持有），标定叶子两相一致不静默失同步；②Wen-Yu 预消去式 18μ/d²(1+0.15Re^0.687)ε^-2.65（消 24/Re·speed 的 fp32 伴随相消）——fluid_dem/two_phase/porous_drag 三处。**代数等价，T0-13/14/15/17 回归绿**
- docs/showcase/case2_fluidbed.md（一页）；provenance #28-30 注记

## 给 A 流（案例2 云层 presentable 交接）
- **① 已提交+push 到 feat/fields**（case2_fluidbed.py + 测试 + docs + E-INFO），cloud_run 用 `git archive HEAD` 部署已提交状态，就绪
- **presentable 命令**（在 nmb1 上）：`python scripts/cloud_run.py --host <nmb1-host> --port <nmb1-port> --cmd "python scripts/showcase/case2_fluidbed.py --scale big --device cuda --out out/case2_big" --fetch out/case2_big`（big=n16/~12k球）。**建议先 `--scale medium --device cuda` 快验 GPU 路径**（medium 已 CPU 证流化，GPU kernel 是 T0-17 已验证的同一批），过了再 big 出版图
- **⚠️ 我够不到 nmb1，需 A 跑或给我详情**：(1) AutoDL 账户只有 pro-7810da586e4d（4090D，非 nmb1）；(2) **`--host` 模式在 main 的 cloud_run，不在 feat/fields**；(3) 没有 nmb1 的 SSH host:port + key 授权。→ **A 用 main 的 --host cloud_run 跑**（A 有 nmb1 详情），或给我 nmb1 host:port 我从 main worktree 跑
- **出图**：dp_vs_us.png（固定床线性段→Umf 拐点→流化平台 + Ergun 解析叠线）+ state_sub/super.{vtp,npz}（两态，速度着色，ParaView 渲染动画/并排）
- **GPU 确定性注意（A 已确认不阻塞）**：全耦合 GPU 双跑可能末位不一致（变系数 GMG 残差 float 原子归约非定序）——**不影响出图**；门禁双跑断言已钉 CPU；GPU 端到端位级 = follow-up（GMG 树形归约）

## GPU-gate 设备自适应修复（2026-06-12，A 报）
- 根因：守卫对、kernel 对（CPU 322 绿）；test_coupling_fluid_dem.py setup 没设备自适应——GPU 机 DemSim(device=None)→cuda:0，我的 TwoPhaseFluid3D 默认 cpu→register_fields 守卫正确 raise，于是 P2G/G2P/两相 kernel 的 GPU 路径根本没跑到
- 修：加 `_device()`（cuda if is_cuda_available else cpu，照 D 的 test_mbd_coupling 同款），三个 T0-17 测试+sub-Umf 对照组的 DemSim/TwoPhaseFluid3D 全用它建——GPU gate 现在真跑到 GPU kernel。CPU 行为不变（本机 _device()=cpu，快两级+床全绿）
- **只改测试**（尊重 A 诊断：守卫/kernel 不动）；**已 push（commit 281246d，origin/feat/fields 与本地 0/0 同步），A 可重跑 GPU gate**
- **覆盖盲点诚实记录（给 A）**：纯流体测试（test_fluid_poisson3d/cavity3d/poisson_var3d/twophase_bed）仍 hardcode device="cpu"，GPU gate 上跑 CPU。T0-17 设备自适应后会**透传**验证 two_phase+变系数 GMG 的全部 GPU kernel；但 standalone GMG3D 常系数核/MAC2D/MAC3D 的 GPU 路径仍未被 gate 直接覆盖。是否也设备自适应=A 定（权衡：小网格 16³-64³ 的 GPU launch 开销可能拖慢 gate，cavity3d 稳态 march 尤甚）

## rung#4 双向闭环（2026-06-12，commit e3dff31，门禁 272/272）
- **demcore/coupling/fluid_dem.py**（FluidDEMCoupling FieldPlugin）：P2G **CIC/trilinear 体积分割 gather 形式**（复用 sim 本步 hash grid、定序遍历 → fp 全 atomic-free 位级可复现（红线2）；钳位计数为唯一 int 原子；clamp-折回保壁旁体积守恒）→ 子循环 CFD（fluid.dt 钉死 n_sub·dt_DEM，漂移响亮 raise）→ G2P trilinear 采样（ε/interstitial u/解析梯度 ∇p）每 DEM 步注入 F=βF·V_p·(u_f−v_i)−V_p∇p（浮力经 set-II 压力梯度力）
- **G-6 红线（首次真双向实测）**：βF=β/(1-ε) 两支**解析约去 (1-ε)** 的乘法形式——力链上无 voidage 分母（porous_drag.py 同步重构同恒等式，T0-14 回归绿）；G-2 params 块/G-4 speed floor/G-1 零 readback 全继承
- **two_phase.py 扩 v_p**：Patankar 全式 (u\*+dtK·v_p)/(1+dtK) + slip-β；零场默认位级等价（T0-15 回归绿）
- **V&V 又逼出一个真问题（本 sprint 第三课，存档 commit msg）**：PCM 质心映射下晶格整层同步跨胞 → ε 阶跃 → −667 Pa 压力冲击。**CIC 位置连续权重对移动颗粒不是 refinement 是正确性要求**——恰是派单"超越 PCM"项
- **T0-17 三级**（零外部数据）：①P2G 晶格逐胞精确（fp32 累加级）+ 双独立构建位级一致；②稀极限单球悬浮（Wen-Yu ε→1 解析退化 T0-13 已验证的 SN 单球曳力 + ∇p=静水浮力）：u_s=v_t 悬浮 0.3s 漂移<3d、残速<5%v_t、Re ±10%；③**2048 球床 2×Umf 真流化**：床顶 7.88→8.30mm 膨胀（位移场底~0 顶~570μm=均匀膨胀）、v_bed 平滑过零=到达悬浮平衡（正确稳态）、**入口面超额压降扛起全部床浮重 55.46 vs 55.91 Pa（0.8%）**、0 钳位；**sub-Umf 对照组**：固定床不动、床顶不升、压降≪床重——流化转变两侧钉死
- 测量口径备忘：入口面二阶外推（首胞心在床内半胞，漏 7.7 Pa）；无摩擦颗粒（μ=0.3 时实测 ~35% 床重经 Janssen 走壁——16d 窄盒的真实物理，但污染动量审计）
- provenance #30。**MVP 叙事达成：颗粒真被流体流化看得见**（床抬升、膨胀、悬浮、平衡，Umf 两侧行为正确）

## 给 A 流（rung#4 合并入口）
- 合并物 = e3dff31 一个 commit（fluid_dem.py + two_phase v_p 扩展 + porous_drag G-6 重构 + T0-17 + provenance #30）；与 ①-③ 五个物理 commit 串行成完整 sprint-3 链
- E G-review 入口：G-6 主战场在 fluid_dem.py `_g2p_drag` + porous_drag `_porous_drag`（乘法等价）+ two_phase `_beta_gidaspow`（β 自带 (1-ε) 因子，K=β/(ρε) 的 ε 分母有 eps_min 物理下界）；G-2 叶子 = FluidDEMCoupling.params + porous_drag params + two_phase 闭合常数（后者仍 kernel 字面量——v1 流体侧非标定路径，PoC-3 只反解颗粒侧叶子；若 E 判需要可 ~10 行改 params 块）
- GPU 回归注意：T0-17 床测试 ~4.3min CPU/约数十秒 GPU；P2G gather 的 hash_grid query 在 GPU 上同源（Warp 保证）；位级双跑断言在 GPU 上同样成立（gather 定序）——可直接进云回归清单
- 下一步候选（窗口后/排期）：R-Z 床膨胀指数扫描（GPU）、共享交换场的严格离散动量守恒、CFD-DEM 工业案例（F 流接力）

## Sprint-3 ①-③（已交付，A 合并队列中）
①GMG 3D ✅(d67ab3e) ②MAC 3D ✅(ca6e73f) ③a 变系数 GMG ✅(6b9c681) ③b 两相瞬态+Umf ✅(6775921)，门禁 269/269

## Sprint-3 进展（2026-06-11）
- **第①级 GMG 3D**（commit d67ab3e）：PoissonGMG3D——7点拉氏红黑GS（(i+j+k) 奇偶）、8胞 full-weighting 限制、三线性 (27,9,3,1)/64 延拓、纯-Neumann 零空间同 2D 处理；2D 类未动（mac2d/方腔零回归面）。**MMS（p=cosπx·cosπy·cosπz）：10-11 V-cycle h-无关（16³→128³=210万胞），误差比 4.01/4.00/4.00 干净二阶，残差 ~1e-11**。3 新测试，全门禁 258/258 绿。provenance #25 扩 2D+3D
- **第②级 MAC 3D**（commit ca6e73f，全门禁 260/260 绿）：mac3d.py——u/v/w 三向面心错列+p胞心，FTCS 预测子+GMG3D 投影+暖启动；3D 粘性稳定界 h²/(6ν)；spanwise 壁可选 no-slip/free-slip。**V&V 双层**：(a) **z-不变交叉验证（硬门，零外部数据）**——free-slip 下 2D 方腔解是 3D 精确解，32³ Re=100 实测 w<1e-9、各 z 平面 vs 已验证 mac2d <2e-4、层间散布 <1e-9（离散同一性级验证，强于查表）；(b) no-slip 立方腔物理检验——z=1/2 镜像对称 <1e-6（方程精确性质）+ 次级流存在（max|w|>1e-3）+ 中平面环流邻近 2D（<5%）。**测试设计教训诚实记录**：初版断言"3D 端壁制动必弱于 2D"挂掉——Re=100 端壁效应仅 ~1.5% 且方向非安全门（实测 3D 略强），改邻近窗口；文献数字锚（Ku 1987/Albensoeder）留 Codex APPROX-验证通道
- 全程本地 CPU（遵守 cloud_run 禁令窗口）；fluid/ 子包独立未碰 sim.py；G 守则保持（静态位置分支、零主机往返）

### 第③级实施（本轮，代码全部落地）
- **rung-3a 变系数 GMG**（5 测试绿，门禁 264/264）：PoissonGMGVar3D 解 ∇·(c∇p)=b——**面系数=调和平均，壁面 c_f=0 即零通量（kernel 零位置分支，比常系数版更干净）**；粗层 8 胞均值重离散（光滑场适用；强间断需算子诱导粗化，已文档化）；**top_open 出口 p=0 Dirichlet 变体零 kernel 改动**（出口面系数=2c 经"邻居缺失→对角保留"结构天然实现；非奇异跳 gauge/相容步）。V&V：c=1 与常系数解一致<1e-9；c=1+0.3cosπx MMS 干净二阶；c∈[0.1,1.9]（19:1）h-无关收敛；top_open Dirichlet MMS **绝对值**二阶
- **rung-3b 两相瞬态**（commit 6775921，T0-15 四测试绿，64s）：fluid/two_phase.py——Model A 局部平均 N-S（ε 步内冻结 v1）；**增量压力分裂** FTCS 预测（含重力+旧∇p）→ **Patankar 点隐式曳力** u\*\*=u\*/(1+dtK)（dt/τ_drag≈1.4e4 实证断言>10，显式源项一步都活不了）→ **变系数投影系数 ε/(1+dtK)**（top_open p=0 出口）→ 校正 ×1/(1+dtK)；流化床柱 BC（入口 v=u_s 钉死/出口散度一致校正/四侧 free-slip→准1D 精确解=V&V 锚）
  - **两个分裂格式病理被 V&V 逼出并修复（硬知识，入 commit msg 存档）**：①非增量分裂+点隐式曳力 → 稳态平衡里 ∇p 带 (1+dtK)≈7000 伪因子，实测残差卡 12.3 不收敛 20000 步；②曳力除子不进压力算子 → 散度信号被 (1+dtK) 衰减、压力每步爬 1/7000。双修后 **150 步收敛 5.6e-10**
  - **T0-15 结果**：准1D 精确（max|u|,|w|≈2e-15=fp64 地板；εv=q 全柱守恒 <1e-7·u_s）；全柱压力剖面 vs 解析积分 <2%；**超额压降 vs 离散一致力平衡参考 <0.3%（机制钉死）**；**Umf 拟合 6.69 vs 独立积分二分参考 6.44 mm/s（3.9%，bar 6% 为 n=16 tanh 边缘分辨率限，非求解器精度）**；量级吻合 500μm 玻璃珠/水
- v1 范围（文档化）：ε/v_p 为外部给定场（P2G 喂入或冻结）；移动颗粒全双向闭环=下一级；3D 体积分割 P2G 超 PCM 同属下一级
- provenance：#25 扩 3D+变系数+top_open；#29 新登 two_phase。**终门禁 269/269 绿**，工作树干净，全程本地 CPU

## 本轮收工（2026-06-11，最新）
- **拉最新 main**（merge fe994a3）：吸收 D MBD M0 核+particle_mbd（228f1b9）、B 团簇模板+液桥+槽溢可见性（fd2af39）。冲突解决：provenance 又撞号（main 占 #19-23 给液桥/MBD/Baumgarte/Schur/MBD-ref）→ C 条目顺延 **#24-28**（thermal/GMG/MAC/drag/porous），代码内引用号同步（MAC 条目内交叉引用 GMG 也改 #25）；coupling/__init__ add/add → 留 C 版 export + 文档化 particle_mbd 不 import（守 D 边界）；SESSION_B modify/delete 保留删除。sim.py/mbd/particle_mbd 取 main 未改。**合并后全门禁 254/254 绿**
- **thermal 完整三段化**（阶段一彻底收口，commit f0a6cd7）：上轮 daadaae 只做了 register_fields+post_integrate（导热全塞 post_integrate）；本轮拆成标准三段——**post_force 算热率**（用 sim 本步构建的 grid，位置未积分→grid/位置一致）/ **post_integrate 积分温度**。比上轮更正确（移动颗粒下 grid 与位置不再错配）。standalone step() 保持等价；T0-11/12 未动仍绿；新增三段化隔离测试（post_force 后温度未变、热率反对称；post_integrate 后才更新）。**全门禁 255/255 绿**
- **Sprint-2 收口纪要** docs/cfd_dem_sprint2.md（一页跨流收口：5 模块×V&V×判据×commit×provenance 表 + 关键设计决策 + 范围限制）(commit 663a567)
- 备份分支 backup/feat-fields-premerge2（本轮 merge 前）；feat/fields 领先 origin（push 按 Rui 不强求，暂不动）

## 已完成
- 阶段一 接触热传导：fields_thermal.py（独立模块，未碰 sim.py），Batchelor-O'Brien 1977 缩窄导热 + Gershgorin stable_dt + fp64 能量审计；T0-11 双球 + T0-12 链稳态 全绿；全门禁 110/110 (commit 457108f)
- worktree 清理：CRLF 噪声 STL 还原、egg-info 清除
- tasks/ 清理：对照 mbd/tasks 模式，删 11 个无关文件（其他流 SESSION_B/D/E/F brief + 已完成 bootstrap codex_001-007），仅留 BRIEF_TEMPLATE + CODEX_DOCTRINE + SESSION_C (commit 934dbd1)
- docs/+scripts/ 清理：删 54 个 granular-DEM 历史/V&V/F流文件（report_d1-7、report_screw、report_t1_*、validation_data 非kharaz、bench_packed/screw/demo/t1_* 脚本等）；按门禁依赖保留 kharaz_oblique.py+kharaz csv（test_t0_4 依赖）和 bench.py（gate_gpu 依赖）；删除前后全量 pytest 110/110 绿 (commit abf9cd0)
- **阶段二 CFD 起步：GMG 压力泊松核** demcore/fluid/poisson_gmg.py（独立子包，不碰 FieldPlugin/sim.py）。cell-centred FV 纯-Neumann，红黑GS+full-weighting+双线性(9,3,3,1)延拓，奇异零空间显式处理（RHS零均值/每层再投影/最粗平滑代奇异直解/解去均值）。fp64，kernel 零主机往返、仅静态位置分支（E流可微友好）。MMS验证(p=cosπx·cosπy)：**9 V-cycle h-无关收敛残差~1e-11，RMS误差比4.00=干净二阶**(n=32→256)。3个新测试，全门禁 113/113 绿。provenance #17 (commit ec386bf)
- Ghia 方腔参考数据（Codex codex_C01，C流已验收）：Ghia 1982 Table I/II Re=100/400/1000 中心线 u/v，逐列对照已发表锚点5位小数吻合 → docs/validation_data/ghia_1982_cavity.{csv,md}
- **MAC 投影 NS 求解器** demcore/fluid/mac2d.py（GMG 核首个消费者，仍独立不碰 sim.py）：u/v 面心错列+p胞心，FTCS中心预测子+分步投影+暖启动，壁面静态ghost（E流可微友好）。**lid-driven cavity vs Ghia Re=100：中心线内点 <1.2%U，极值锚点 u_min/v_max/v_min 值与位置 ~1-3% 吻合**。3新测试(64²)，深度自收敛研究 scripts/cavity_ghia.py(32/64/128)。全门禁 116/116 绿。provenance #18 (commit e8ed0b3)
  - 诚实记录：系统偏差~1-3%（sim环流略强）不随加密趋Ghia → 方腔角点奇异性致码间散布（Ghia 129²非精确真值），正确收敛判据=自收敛非"趋Ghia"。**Rui 已拍板：接受现状为 milestone#1 绿，进第②级**
- **merge main → feat/fields** (commit c548d96)：拿到 FieldPlugin(core/plugins.py)+sim.py 钩子+PSD+Factory+open-domain+coupling接口设计doc。冲突解决：provenance 我的条目重编 #19/#20/#21（main 占了16/17/18）+ fields_thermal.py 引用号同步；COORDINATION 取 main 权威版；14 个 modify/delete（其他流brief+granular脚本）保留删除（worktree维持清洁，A合并时不传播）。**合并后全门禁 164/164 绿**，无回归。备份分支 backup/feat-fields-premerge
- **Codex 用法记录**：派单命令经多层 shell 转义会被啃字符+中文乱码；可靠做法=ASCII batch 包装(prompt 用英文，中文留简报文件里 codex 直接读)，`cmd /c <batch.cmd>` 后台跑。简报放 tasks/codex_C01_*.md

## 阻塞项
- 无（方腔是纯 CFD，不需 FieldPlugin/rebase；rebase 推迟到耦合步骤②单球沉降时再做）

- **rung#2 单向曳力耦合** demcore/coupling/particle_fluid.py（FieldPlugin 首个耦合消费者，coupling/ 子包按 A 架构 first-class）：UniformFlowDrag——post_force 注入 F=3πμd·u_rel·φ(Re)+浮力(-ρf·V·g)；Stokes / Schiller-Naumann(1+0.15Re^0.687) 双律；per-particle Re 诊断场。**V&V T0-13 五测试全绿**：Stokes 终端速度 vs 解析 <0.5%(Re_t≈0.1)；SN vs 独立二分法解力平衡 <1%(Re_t≈4.6，修正量43%，断言修正生效)；中性浮力静止；背景流指数弛豫；场注册。**全门禁 169/169 绿**。provenance #22 (commit a37539d)
- **E-review G-2/G-4 两 fix 已落**（A 落锤"一个 commit，rung#3 前"，已执行）：G-2 可标定叶子（SN 系数 0.15/0.687、μf、ρf、v_fluid）打包进 wp.array 参数块 self.params，PoC-3 有梯度叶子可挂；G-4 SPEED_FLOOR=1e-9 截断 pow 在 |u|=0 的 inf 伴随（E-13 同型）。T0-13 全绿，前向不变 (commit 33a3e3b)。**E 流注意：PoC-3 的标定叶子接口已就位**
- **rung#3 准1D 固定床 vs Ergun** demcore/coupling/porous_drag.py（按 Rui 拍板：准1D 先验，过了再升 3D）：第一条真双向数据通路——PCM P2G 孔隙率(slab) → Gidaspow 闭合（ε<0.8 Ergun 支/ε≥0.8 Wen-Yu 支，F_i=β·V_p/(1-ε)·u_rel）→ 动量汇 back-reaction（原子累加）→ ε∇p=-S 积分压力剖面；ε 钳位响亮计数（I-3 纪律）；**G-2/G-4 出生即合规**（闭合系数 150/1.75/0.15/0.687/2.65/0.44+流体参数全在 wp.array 块——正是 PoC-3 曳力闭合反解的标定叶子；speed 进 length/pow 全程 floor 保护；轴向用单位向量点积，零动态分量索引）。**V&V T0-14 四测试全绿**：SC 晶格床（ε 解析精确）压降 vs Ergun 解析 <0.5%；抖动床 slab-wise Ergun 和一致 <0.5% + Jensen 凸性效应（涨落抬高压降~7%）符号正确；稀疏床 Wen-Yu 支 vs 独立 float64 <0.5%；配置校验。**全门禁 173/173 绿**。provenance #23 (commit ff7ef27)

- **阶段一收口：ThermalField 迁移 FieldPlugin**（钩子设计时的预定首消费者归位）：继承 FieldPlugin，attach 后随 sim.step 在 post_integrate 推进（复用本步 hash grid，与原"step 后 rebuild_grid=False"语义等同）；register_fields 暴露 sim.temperature 规范别名（I/O/viz 层用）；standalone 驱动保持不变（T0-11/12 未动仍绿）；dt 纪律文档化（力学 Rayleigh dt 远低于导热界，setup 时查 stable_dt，不做每步 host 检查守 G-1）。新增 attached 模式测试（冻结双球经 sim.step 驱动复现 T0-11 衰减，力学真跑）。**全门禁 174/174 绿** (commit daadaae)

## Sprint-2 记分（6/22 deadline，6/11 完成）
| C 流硬核 | 状态 |
|---|---|
| ①单相方腔 FVM+投影+GMG vs Ghia | ✅ 绿（Rui 已验收 milestone#1）|
| ②单球沉降终端速度（单向曳力）| ✅ 绿（T0-13）|
| ③固定床压降 vs Ergun | ✅ 绿（T0-14，准1D 路线按 Rui 拍板）|

## 下一步（候选，等 Rui/A 定优先级）
1. **3D 升级**：3D P2G（cell 体积分割超越 PCM）+ MAC 3D + 床的真两相瞬态（曳力源项 Patankar 半隐式入 MAC）——通往流化床 Umf（窗口后项，但地基可现在打）
2. **支援 E 流 PoC-3**：曳力闭合反解的标定叶子已就位（两个 params 块），可配合 E 做穿透验证
3. ~~热-CFD 合流~~ ✅ 已完成（daadaae）
4. GPU 回归（等 D 的 GPU 窗口结束，遵守两天禁 cloud_run）

## 给 A 流
- feat/fields 领先 origin 9 commits；push 可选（Rui：不强求），暂不 push，A 合并走本地 worktree
- 合并注意（重申）：cleanup 删除勿传播 main；建议只取物理 commit
- **G-3 接口预警回应**（E 提的多 plugin f 累加溯源问题）：同意"文档化 post_force 合法写模式 = own-index RMW"是低成本方案；若 A 决定加 f_plugin 累加器，coupling/ 两个 kernel 改动各一行，C 流随时配合

---

## A 流派单（Rui 2026-06-11 定，**Fable 5 任务**）：3D 升级（3D P2G + MAC 3D + 两相瞬态）

**任务**：CFD-DEM 从 2D/准1D 升真 3D，通往流化床最小流化速度 Umf。
sprint-3 旗舰。物理/数值路线你自选，A 只给边界 + 对标 + 红线。

### 为什么这个、为什么现在
- sprint-2 三硬核（方腔 2D / 沉降 / Ergun 准1D）证明了物理正确，但工业 CFD-DEM 是 3D。
- **流化床 Umf 是 CFD-DEM 标志性验证案例**——算对 Umf = "多场耦合是真的"硬背书，
  是多场耦合护城河的旗舰展示项（对投资人/客户都是强叙事）。
- 现在做：你 sprint-2 已提前 11 天交卷，Fable 5 窗口攻 3D 地基最划算。

### 升级三块 + 对标锚
1. **3D P2G**：cell 体积分割超越当前 PCM slab（准1D）→ 真 3D 孔隙率场。
2. **MAC 3D**：`mac2d.py → mac3d.py`，GMG 核（`poisson_gmg.py`）扩 3D。
   对标：3D 方腔 或 Taylor-Green 涡自收敛（MMS/解析，你选）。
3. **床的真两相瞬态**：曳力源项 Patankar 半隐式入 MAC 动量方程。
   **顶点对标 = 流化床 Umf**（Ergun + 重力-浮力-曳力平衡解析）；
   或先 3D 固定床压降 vs Ergun（3D 几何，比准1D 更硬的中间锚）。
- 路线判断你自选；建议阶梯：GMG 核扩 3D（MMS 验证）→ MAC 3D（自收敛）→
  两相瞬态 → Umf。每级独立 V&V 绿再进下一级（你 sprint-2 的螺旋范式）。

### 架构红线（强制，A 把关）
1. **G-1/G-2/G-4/G-6 强制 review**（新 fluid + coupling kernel）：你 sprint-2 已养成
   E 守则意识（porous_drag 出生即合规），3D 新 kernel 保持。提交两相瞬态 kernel 时
   E 流做 G-review（E 触发监听表已列）。
2. **coupling/ 双向通路**：两相瞬态是第二条双向数据通路（继 Ergun 床）。**G-6 别在
   backward 链拿 voidage (1-φ) 作除数**（E 已预警 v2 双向耦合，密相 φ→1 时趋 0）。
3. **fluid/ 子包独立**：3D 升级在 `fluid/` + `coupling/` 内，不碰 sim.py。若需新
   FieldPlugin 钩子，走 COORDINATION「sim.py 写窗口」登记，A 错峰。
4. **Clean-room + provenance**：3D MAC / Gidaspow 两相 / Patankar 半隐式，登记溯源。

### 模型 & 协同
- **Fable 5**（新 3D kernel、sprint-3 大头）。
- **E PoC-3 协同**：你 rung#3 已完成 → E 的 PoC-3 触发条件满足。3D 升级期间若 E 启
  PoC-3 穿透验证，你的标定叶子（两个 params 块）已就位，配合即可（不阻塞你主线）。
- 合并：fluid/coupling 物理 commit，每级 V&V 绿 → A 合并；3D kernel 上 GPU 前查
  COORDINATION GPU 仲裁（与 D 错峰，遵守长跑脱挂+完成即关机）。

---

## A 转发：E 流 G-1~G-8 review 输出（C 曳力 kernel @ a37539d，2026-06-11）

**结论 2 过 / 2 不过 / 1 N.A.**。两个不过都不阻塞当前 rung#2 V&V，但 PoC-3 启动前必修。
E 建议两 fix 合一个 commit，约 15 行；A 同意此意见。

### G-1 主循环零 host readback — **过**
`_uniform_drag` 纯 device；`reynolds(sim)` 用 `.numpy()` 但独立于 step()，是诊断接口，不在 tape 路径。

### G-2 可标定参数存 wp.array — **不过**
`mu_f`/`rho_f`/`v_fluid` 以 Python float / wp.vec3 字面量传 kernel（line 139-140）；
Schiller-Naumann 系数 `0.15` / `0.687` 直接烤进 kernel 字面量（line 86）。

**后果**：PoC-3（曳力闭合反解，章程预设）当前跑不了——要标定的核心叶子就是这几个系数，autodiff 无叶子可挂。

**整改**（~10 行，参 sim.py:753-795 `_pair_tables` 模式）：
```python
self._params = wp.array([0.15, 0.687, mu_f, rho_f], dtype=float, requires_grad=False)
# kernel 形参收 wp.array(dtype=float) 而非裸 float
```
现在改无前向开销且仅一处；PoC-3 启动时改要回头改 v2/双向路径接口，成本翻倍。

### G-3 读旧写新 — **过 + 接口预警（给 A）**
`re_p[i]=re` 单写、`f[i]=f[i]+fd` 是 own-index RMW（Warp tape 合法）。

**预警给 A**：多 plugin 链下，每个都 `f[i] += fd_i`，反向时 `f.grad` 被多个伴随源累加，调试溯源困难。
建议未来 FieldPlugin 接口规范化：要么 sim 暴露 `f_plugin[i]` 临时累加器，要么文档化 "post_force
合法写模式只有 own-index RMW"。当前 v1 单 plugin 不构成问题，但接口现在加成本低。

### G-4 力对状态连续 — **不过（reverse-mode NaN 陷阱）**
C 注释 "|u|^0.687·u 在 u=0 处 C¹"——物理函数本身正确。但 reverse-mode autodiff **逐项链式**算：

```
phi = 1 + 0.15 * pow(speed, 0.687)
fd  = (3πμd · phi) * urel
d(phi)/d(speed) = 0.15·0.687·speed^(-0.313)   # speed=0 处 → +∞
```

伴随中间值 `inf * 0 = NaN` 不会消去。**PoC-3 标定环对 settling 末态（urel→0）求梯度立即爆 NaN**；
T0-13 全前向无暴露面。同型病灶审计表 E-13（√δ 起止尖峰）已在 PoC-2 踩过。

**整改**（一行，参 PoC-2 DELTA_FLOOR 模式）：
```python
SPEED_FLOOR = 1.0e-9    # m/s, 远小于 Stokes/SN 物理量级
phi = 1.0 + 0.15 * wp.pow(wp.max(speed, SPEED_FLOOR), 0.687)
```
Stokes 项 `urel` 自身线性，不需正则化。

### G-6 耦合反作用力别走除法重构 — **N.A.（v1 单向）**
**给未来 v2 预警**：双向耦合时 G2P 反力会涉及 voidage `(1-φ)` 等分母（密相 φ→1 时趋 0），
别在 backward 链上拿这种状态相关量作除数。参审计表 E-12（弹簧除法重构伴随病理）。

### 给 C 的执行建议（A 落锤）
两 fix 合一个 commit（~15 行），rung#3 前完成即可；**不阻塞当前 rung#2**。

**[C 回执 06-11]** 已执行：33a3e3b（G-2 参数块 + G-4 SPEED_FLOOR，一个 commit，rung#3 提交之前）；
rung#3 的 porous_drag.py 出生即应用同两模式（其闭合系数正是 PoC-3 要标定的叶子）。
（尾部三条早期问题已解决删除：rebase→已走 merge c548d96；FieldPlugin API→已读源+投产；合并注意→并入上方"给 A 流"段）

---

## E 流 G-review 输出：C 两相流化 kernel @ e3dff31 (2026-06-12)

被审：`coupling/fluid_dem.py`(`_p2g_gather`/`_g2p_drag`) + `fluid/two_phase.py`(`_beta_gidaspow`/Patankar/`refresh_porosity`) + `porous_drag.py` G-6 重构。结论 **G-1/G-3/G-4/G-6 全过，0 blocker**；4 条 INFO，其中 **INFO-1（标定即两相闭合失同步）是 PoC-3 级标定的前置**。

### G-6 betaf=β/(1-ε) 乘法约去 — **过（独立确认，E 预警闭环）**

逐支验算（Gidaspow 标准式 ÷(1-ε)）：
- 密支：β=150(1-ε)²μ/(εd²)+1.75(1-ε)ρs/d → betaf=**150(1-ε)μ/(εd²)+1.75ρs/d** = 代码 `params[0]*(1-e)*mu_f/(e*d*d)+params[1]*rho_f*speed/d` ✓ 精确
- Wen-Yu 支：β=0.75·Cd·ε(1-ε)ρs/d·ε^-2.65 → betaf=**0.75·Cd·ε·ρs/d·ε^-2.65** = 代码 ✓ 精确

(1-ε) 在两支**解析消去，商从未存在**。diff 对比确认 porous_drag 旧式 `β·vol/max(1-e,1e-9)`（floored 除法——正向 ok、伴随在稀释尾 0/0 垃圾，正是我 06-11 N.A. 预警的 v2 场景）→ 新式预消去。**C 的 docstring 自己讲对了为什么 floored division 伴随是垃圾——E-12/§2.1 已内化，这是三轮 review 里见过的最好的 G-6 落地。** 稀释极限红利：ε→1 时 betaf→单球 SN 曳力（物理正确回退）。

力路径残余状态除法盘点（全部良性）：`1/(e·d²)` 密支 ε∈[eps_min=0.35,0.8) 远离 0 ✓；`pow(e,-2.65)` ε≥0.35 有界（**注意此结论依赖 eps_min≥~0.3**，若调小需复核）✓；Patankar `1/(1+dt·K)` 分母≥1，**构造性良态** ✓；流体侧 `β/(ρ·ε_face)` ε_face≥eps_min ✓。

### G-4 — **过**（floor 齐 + ε=0.8 切换量化）
- `_g2p_drag`/`_porous_drag`：`speed=max(length(urel),SPEED_FLOOR)` ✓；流体侧 fp64 `+1e-12` 与 `re_s=max(re,1e-12)` ✓。speed 经 `length()`（warp 零守卫，PoC-3 实测）→ floor 为纵深防御，与 §2.1 一致。
- **Gidaspow ε=0.8 切换 = 力对 ε 的值跳变**（非导数跳变）：Stokes 极限验算 dense(0.8⁻)=37.5μ/d² vs Wen-Yu(0.8⁺)=32.5μ/d²，**跳变约 −13%**（随 re 变化，文献最大可至 ~2×）。鼓泡床 ε 常态穿越 0.8 → 标定穿越此切换时是 PoC-1 case-B 类阶梯源。C 在 rung#3 已预披露 + Lu/Huilin-Gidaspow 平滑 stitch 文献在案 → **前向过（行业标准模型）；diff 模式整改路径已备案**（同 PoC-2 soft clamp 模式：diff 变体平滑，前向不动）。

### G-1 — **过**
`post_force` 纯 launch；`_count % n_sub` 是 host 端 plugin 计数（控制流非 readback）✓；`refresh_porosity`/`step()` 全 launch，`.numpy()` 仅在 `run_to_steady`/诊断接口 ✓。注：`poisson.solve(tol=…)` 的收敛判停若按 cycle 读残差标量 = step 路径内 host 同步（控制流非物理值，同 PoC-2 pair-table rebuild 的备案类别）；且投影/GMG 是隐式解——**端到端 diff 需 adjoint-at-convergence**（同 D MBD 备注），G2P/P2G 是可微外壳、流体核走隐式伴随，架构上正确分层。

### G-3 — **过**
P2G gather：cell 线程独占写自有 (i,j,k)，fp 全程零原子，hash-grid 固定遍历序（T0-16 范式），唯一原子是 int 钳位计数（序无关、响亮）✓。G2P：own-index `f[i]+=fd`（与 v1 drag 同合法模式）✓。CIC 权重对位置 C0（C 自标 E-friendly，确认——比 PCM 的 cell-jump 阶梯对 diff 也更好）。

### INFO（按优先级）
1. **标定即闭合失同步（PoC-3 前置，最重要）**：G2P 有 params 块（叶子 ✓），但流体侧 `_beta_gidaspow` 的 150/1.75/0.15/0.687/2.65/0.44 是 fp64 字面量。C 自报"v1 非标定"诚实，但有一层没说破：docstring 声称"fluid sees the SAME closure"**仅在默认常数下成立**——一旦 PoC-3 式标定把 G2P params 调离 (150,1.75,…)，两相将感受**不同闭合**，动量交换静默失一致。整改（~5 行）：`_beta_gidaspow` 改读同一 params 块（fp32→fp64 kernel 内 cast 或耦合层同步 fp64 镜像）。**时点：任何两相标定/床观测量(Δp/Umf)反演之前必做**；纯前向 V&V 不阻塞。
2. **24/re 的 1/x·x 伴随相消对（fp32 G2P 独有，LOW）**：Wen-Yu 支 `cd=24/re·(1+0.15re^0.687)` 乘回 `e·ρ·s/d` 时 1/speed×speed 解析相消，但 fp32 伴随逐项算：深 Stokes（slip 略高于 floor）两路 ~1e14 量级近似相消，SNR 降至 ~20-40。**预消去等价式可整支免除**：`betaf = 18·μ/d²·(1+0.15·re^0.687)·ε^(−2.65)`（re<1000 支，连 24/re 除法都消失；re≥1000 支保持原式）。一行改写，正向逐位更优、伴随免相消；流体侧 fp64（ulp 2e-16）不需要。建议随 INFO-1 顺手做。
3. **`mx/solid` 体积加权平均的伴随（未来 diff 路径）**：值有界（|v̄|≤max|v_p|）但 d(v̄)/d(solid)~−v̄/solid 在 solid→0⁺ 无界（E-12 邻类：分子分母同趋 0 的比值）。v_p 经 Patankar 进流体源项 → 将来两相端到端 diff 时低固相 cell 注入大伴随。整改候选：`mx/max(solid, vol_floor)` 或低固相权混到流体速度。隐式核未 diff 前不构成实际路径，备案。
4. **杂项**：(a) 域外粒子超出边界 cell 中心 √3·h 的，hash 查询够不着 → 体积**静默消失**（钳位计数只数 ε 钳位，不数域外粒子）；"DEM box ⊆ fluid domain" 文档约束无运行时守卫，open-faces/Factory 回收场景可能触发——建议加廉价计数（I-3 纪律，C 域内自决）。(b) two_phase.py:311 注释 "v1: v_p = 0" 已过时（代码实际喂 P2G 的 v_p），改一行。

### 总评
两相 MVP 的可微卫生是三轮 review 最佳：G-6 预警→C 不仅修了还把"为什么"写进 docstring；P2G 选 CIC 而非 PCM 时明确引用 E-friendly 论据。0 blocker，合并无障碍。**E 侧动作**：INFO-1/2 落地后，PoC-3 升级版（两相床 Δp/Umf 观测量反解闭合系数）即具备叶子一致性条件——这是"可微×多物理"交点的旗舰场景，列入 E 触发表。
