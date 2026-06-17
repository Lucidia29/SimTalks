# Session D Status — MBD → FEM-DEM

updated: 2026-06-13 (第 12 次)

## 最新：fp64 autodiff-ready 沉陷前向已交付（07b4c39，feat/mbd）——报 E：S2 可开工

按 E 精确规格（`main/tasks/E_to_D_mbd_sinkage_diff_forward_spec.md`）补齐 S1 缺口：FD-able
前向不够,伴随需要 fp64 叶读、given-contact-set、可 tape 的前向(镜像 B DiffDemForward）。

**`demcore/mbd_diff/diff_forward.py` — `MbdSinkageDiffForward`**（E 直接 import）：
- 状态=grains(n,3)+1-DOF 轮 y_w(静沉陷构型,非 6-DOF rig）。
- 叶 `params=[kn,mu,mu_r]` fp64 requires_grad **in-kernel 读**(kt=kt_ratio·kn 核内）。
- **`assemble_contact_forces(x,y_w,params)`** = taped functional：v=0 + frozen 集/面/弹簧,
  per-grain atomic-free,fresh 输出。E 可 `wp.Tape` 拿 K-VJP(∂f/∂x)+θ-VJP(∂f/∂params）。
- **`observable_sinkage()` 写 device wp.array**;`run_to_rest` 到真力平衡 f_wheel→0、sinkage 对生产 <1%。
- `build_sinkage_forward(p,bed,r_p,bed_top,CAL,requires_grad=True)` 一键建。
- diff 卫生 copy dem_diff(LINEAR kn·δ、soft cap q=8、乘法弹簧）；fp64 atomic-free bitwise。
  **坑：struct-return @wp.func 静默清零 warp 伴随**——已验,力一律返 vec3d。

**关键裁定(请 E 知悉)**：grouser 齿轮在可处理小床**无稳定静沉陷平衡**(齿静载隧穿,是牵引
特征,spec §1 deferred)→ 沉陷前向用**光滑圆柱**(物理正合 Bekker 光滑 bevameter)；~7 接触、真平衡。
**v0=kn 干净轴**：`d(f_wheel)/d(kn)≠0`,IFT 合成 **d(sinkage)/d(kn) 符号=NEG**(Bekker ✓)。
**mu/mu_r=0 leak**(滚动是力矩；切向弹簧 frozen 小值)——D2_preresearch §2 锥轴漏 + spec §4
triple-freeze 待补,E S2 先 gate kn。

**E 的 S2**（spec §7）：`loop_agent/work/adjoint_mbd.py`,D2 式 frozen K-VJP 不动点伴随,tape
`assemble_contact_forces`,BiCGStab(摩擦→K 可能非对称),common-mode gate vs 本前向自身 FD(先 kn）。
接口对 E 即插即用,端到端 E 视角已验。验收 test_mbd_diff_forward.py **5/5**,全门禁 **333/1**。

## terramechanics 可微标定 S1-prep（bdfe793，feat/mbd）

**报 A：S1 前向 + FD 金标准落地，伴随留 E（S2，复用 D-line D2 预研）。**

新线 `demcore/mbd_diff/`（平行 loop_dfem 的 MBD 标定线）：
- **可标定叶子** `GroundParams`：kn/mu/mu_r（kt 系于 kn）+ bounds + as_sand()。
- **前向** `observe()`：固定床 IC（baseline 一次性沉降复用，pack/settle 出 FD 循环）→
  `traction`=DP/W@参考滑转（Wong）+ `sinkage_mm`=静沉陷（Bekker）。bitwise 确定（T0-16）。
- **FD 金标准** `fd.py` + `golden_S1.json`：中心 FD 雅可比 + 多步长 consistency。E 伴随 +
  Codex 双盲要对账的参考。
- **rig 提升**：case-3 rig 从 scripts/showcase/wheel_rig.py 搬进 demcore（包不能 import
  scripts），参数化 `sand`；wheel_rig 改薄 re-export，**showcase 不变**（test_showcase 仍绿）。
- Codex 双盲简报 `docs/mbd_diff/codex_S1_fd.md`（common-mode：同 observe+床 IC，独立差分）。

**Gate**（test_mbd_diff.py 设备自适应）：双跑前向 bitwise + Bekker 静沉陷三符号全负
（d(sinkage)/d{kn,mu,mu_r}<0，更强/更硬土→更少沉陷）跨步长不翻 + 干净锚 sinkage/mu rtol 0.082。
全门禁 **328 passed / 1 skip**。

**诚实 S1→S2 边界（交 E）**：Wong traction 动态梯度 tiny 尺度噪声主导→**报数不 gate**;稳健化
=S2 冻结 given-contact-set 伴随在 settled x* 求导（复用 D2_preresearch）或 showcase 尺度
（case3_wheel --gpu）。mu 是 set-changing 轴：FD 是总导数（正确 ground truth）,冻结伴随锥边漏项=S2 关切。
线规约 `docs/mbd_diff/S1.md`。是否独立成 loop（CHARTER/CONTRACT）由 A/Rui 定。

## 历史任务
**showcase 案例 3（terramechanics 单 grouser 轮，给冯云田教授）已交付，两笔已推 origin/feat/mbd。**
台架+测试（56484dc）→ FULL_GPU 配置（4fb2483）→ GPU campaign 结果+图（7d6371e）。

### GPU campaign 已完成（RTX 4090D，AutoDL）
Rui 给了实例，我自主完成云上全流程。**GPU gate（合并前必做）已在真 4090D 过**：
M0.3 耦合 test_mbd_coupling **4/4** + test_showcase_wheel **3/3**，**零 segfault**，
设备自适应测试确实跑 cuda。FULL_GPU campaign（11.3k 颗粒 / R/r≈17 / ~36 min）：
- 牵引-滑转 DP/W −0.071→+0.206，DP=0 自推进点 i≈0.18（Wong towed→driving）
- 压力-沉陷 z∝W^0.62（Bekker 砂土带 0.6-1.1）、静载闭合 99.1-100.2%
- T/R≥DP 全程（运动阻力自洽）、滑转-沉陷 9→30mm、自由前进 0.287m@滑转0.18 自洽
- 图：docs/figs/case3/{curves,panels}.png（panels 改渲染：灰床底 + 接触颗粒彩显）

### 云上工程坑（登 BACKLOG，其他流上 AutoDL 注意）
- 这台 AutoDL **SFTP 子系统被禁 + bare exec 被拒（强制登录 shell）**：传码走
  base64 heredoc 进 `bash -l`。helper 在 out/remote_run.py（gitignored，密码只走
  环境变量 AUTODL_PASS 不落盘）。
- conda 需 `source /root/miniconda3/etc/profile.d/conda.sh` 再 activate（非交互
  shell 不自动 init）。dem 环境缺 matplotlib，pip 装。
- **规模右调教训**：grouser mesh 的 BVH 查询是 per-step 瓶颈（纯颗粒沉降 ~50M pps，
  挂 mesh+耦合掉到 ~5-7M pps）。35k/R20.8 起跑 sweep 要 2.8h，杀掉重标定到 11k/R17
  ~36min。颗粒数不是瓶颈，mesh 是。

### 旧（第9次施工时）
台架装配纯 MBD 零核心改动；定滑转=土槽速度源（1e6kg carriage）；全观测量走 M0.3
上行链。施工坑：箱面默认全开放需 open_faces=WALLS_ALL；pack_box 小箱 jam 在 target
半径下须用返回实际半径；同进程多台架静默死（规避=分相子进程）。

前置已闭：M0.3 已合 main（A review GO 0 blocker；T0-M6 判据按 A MEDIUM 收紧
5%→1e-3，977f23e）。MBD M0 全闭环（铰接+驱动+双向耦合）。

### 案例 3 设计（零核心改动，纯装配级）
- **台架** = 土槽（soil-bin）协议复刻：
  `GROUND -prismatic(x)- carriage -prismatic(y)- slider -revolute(z)+driver- wheel`
- **定滑转扫掠**：carriage 给土槽量级质量（1e6 kg）+ 初速 v_x = 速度源——土反力
  （~10 N）整跑只扰它 ~1e-6 m/s，滑转率锁死指令值；挂钩牵引力是**测出来**的不是
  施加的。quick 验证：实测滑转 = 指令值（小数点后 3 位）。
- **全观测量走 M0.3 上行链**（这就是 showcase 卖点）：DP=⟨f_ext·x̂⟩、载荷闭合
  =⟨f_ext·ŷ⟩、驱动扭矩=driver 乘子、沉陷=slider y。
- **自由前进 visual**：轻 carriage 静止起步，轮纯靠回馈颗粒推力自推进（动画帧
  颜色 = 每颗粒轮接触力，直接读 mw staging）。
- grouser 轮 mesh 程序化生成（闭合 2-流形，Euler 特征数测试钉死）；沙床 = pack_box
  RCP + 重力沉降，实体壁沙箱。

### quick 规模已验物理（1.7k 颗粒）
- **载荷闭合**：静载 96.7-100%（W=5.9/11.8/26.5 N 三档）；动载 ⟨fy⟩=11.9/11.8/11.6
  vs 11.8 N
- **静压沉陷幂律**：z ∝ W^0.74（Bekker 带内）、单调
- **牵引-滑转**：DP/W = 0.061/0.081/0.120 @ i=0.15/0.40/0.65 单调升；T/R > DP 全点
  成立（差值=运动阻力，物理一致性锚）；滑转-沉陷 9.5→20.2 mm 经典趋势
- **测试 4 项**（tests/test_showcase_wheel.py，设备自适应 cuda-if-available，
  sim+mbd 同设备——吸取 C 流 GPU gate 教训）：mesh 流形性 / 静载平衡 <12% /
  50% 滑转牵引符号 / **耦合双跑 bitwise**（showcase 统一确定性断言）

### 施工中踩的坑（已登 BACKLOG，其他 showcase 流注意）
1. **DemSim 箱面默认全开放**（OPEN_ALL，EDEM outflow 语义出域即删）：需要容器必须
   显式 `open_faces=WALLS_ALL`，否则床静默漏光、零接触零报错。
2. **pack_box 小箱 jam 在 target_radius 之下**：下游 sim 必须用返回的实际半径建，
   用名义半径会注入重叠 → 爆炸。
3. **同进程串建多台架一次静默死亡**（statics 3 台架后 sweep 中途无声退出，无
   traceback；单相重跑干净）：未根因（疑 warp CPU 跨实例累积），规避 = campaign
   分相子进程隔离。其他流撞到请升优先级。
4. 本机 warp CPU 单线程 ~0.42M particle-steps/s：全尺寸从 9.8k 颗粒重标定到 3.3k
   控制在 ~1.8h。

## 已完成（feat/mbd）
- **56484dc** 案例 3 步骤①：wheel_rig.py（台架）+ case3_wheel.py（三相 CLI）+
  4 测试 + 一页说明骨架。门禁 313/1。
- **977f23e** T0-M6 判据收紧 5%→1e-3（A review MEDIUM，实测 2e-7 余量 >1000x）
- **14c6123 / 58183fc / 8a1aea4** M0.3 三笔（下行迁移 / 上行 gather+T0-M6 / bitwise
  回归）——**已合 main**
- 更早（M0.1/M0.2/review 硬化/GPU segfault 修复）见 git log，不再重复

## 阻塞项
- 无。案例 3 单轮交付闭环。

## 下一步
1. **AutoDL 实例 Rui 用完请关**（空闲计费；远端 /root/d_case3 是我的临时工作区，可删）。
2. （验证后扩展，按 showcase 计划红线）双轮小车 = 车体 body + 2 轮 revolute——台架
   already 支持多 binding，纯装配增量；可复用同一 GPU 流程。
3. 案例 3 等 A/Rui review；F 流可接沙床/文献定量对标增强（make_bed 返回
   (positions, actual_radius)）。
4. FEM（M1+）等 Fable 5 窗口（按既定优先级）

## 给 A 流
- 无待答问题。案例 3 自主推进中（Rui 已确认不需 A 介入）。
- F 流若做沙床/对标增强：wheel_rig.make_bed 返回 (positions, actual_radius)，
  对标锚现为 Bekker 幂律 + T/R>DP 一致性 + 滑转-沉陷趋势；文献定量对标
  （Wong 实验曲线形状参数）欢迎补。
