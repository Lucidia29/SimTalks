# CURRENT_PLAN.md

## profile

`numerical`（跨码体量度量 + 能量/堆积不变量;约定鲁棒。见 loop-plan/references/profiles.md）。worker=Claude，verifier=Codex。

## 当前目标

**Phase B — 沉降 forward demo + 算力对比。** 用框架把**同一沉降案例**(盒/筒中重力沉降成床,**无提筒**)同时跑在自研 `DEMSolver` 和 `RockyDEM` 外部适配器上。① forward demo:一行 Python 驱动外部商业求解器跑正向。② 正确性(跨码,约定鲁棒):床高/堆积率/能量耗散应一致(A 已证两边法向都对)。③ 算力:p-steps/s、wall-clock,小 N→大 N。**坦白:真·大规模是 GPU 的事(Warp-CPU 单线程已查明),笔记本上做 demo+正确性+中等 N 吞吐,百万级留 GPU。**

复用洞察:**沉降 = 休止角案例去掉提筒**。复用共享几何(cylinder+plate STL)、共享打包、Rocky build 脚本、RockyDEM 适配器——只加"settle-only"模式 + 沉降度量。

## 当前步骤

- `B1` — run_simtalks.py 加 `--settle-only`(沉降后不提筒);加沉降度量(床高 H_bed、堆积率 φ、能量耗散)。跑小 N。状态:pending
- `B2` — Rocky build 脚本加 `REPOSE_NO_LIFT`(跳过提筒 motion);经 RockyDEM 适配器跑沉降。状态:pending
- `B3` — 跨码比对(床高/φ/能量 + 吞吐),小 N forward demo。状态:pending
- `B4` — 放大 N(吞吐表,GPU 注脚)。状态:pending

## worker / verifier 分工

- worker:Claude(本主循环)。
- verifier:Codex(`codex exec --sandbox read-only`)——审 settling setup 两边同容器/同 init/同参数;能量守恒不变量(沉降:初始 PE = 耗散 + 末 PE,末 KE≈0);跨码体量度量 reconcile。不执行 Warp/Rocky。

## 授权

预授权(项目内非破坏):读、写、构建、测试、运行项目可执行文件、读 git 历史。
需用户明确授权:联网、安装依赖、push、merge、历史重写、删除无关文件、写出工作区。

## 验收标准与 Gate

| ID | 验收标准 | Gate 命令 / rubric 项 | 状态 |
| --- | --- | --- | --- |
| AC-B1 | SimTalks 沉降跑通,床高/φ 合理 | run_simtalks --settle-only | gate_green(H_bed 208mm φ0.539,末 vmax<0.02) |
| AC-B2 | RockyDEM 适配器沉降跑通,导出末态 | 适配器 run() 返回 bed positions | gate_green(RockyDEM.run() 经 env REPOSE_NO_LIFT 驱动 Rocky 沉降) |
| AC-B3 | 跨码床高/φ 容差内一致 + forward demo 成立 | 比对 + Codex reconcile | gate_green(**dH_bed 0.79% / dφ 0.80%**;Codex B-gate 4/4 PASS) |
| AC-B4 | 吞吐表(CPU;GPU 注脚) | p-steps/s 表 | gate_green(@N=3892 Rocky 5.7× CPU;真大规模=GPU,延后) |

**Phase B 完成(2026-06-21,gate 全绿,Codex B-gate Overall PASS)**:沉降 forward demo(框架经 RockyDEM 适配器驱动 Rocky 正向)+ 跨码正确性 **SimTalks 207.9mm/0.539 vs Rocky 206.2mm/0.544(差 0.8%)**——约定鲁棒(μ_r=0 法向主导),两边都从 φ0.31 松散网格压实到 φ0.54(非平凡 replay)。Codex 独立复算证实。诚实 caveat:batch forward(非交互 co-sim);同物理配置但 SimTalks 按 vmax<0.02 提前停(0.637s)、Rocky 固定 1.0s;CPU 吞吐(GPU 才是真效率场)。已修 export_rocky meta provenance(Codex catch)。

## 最终 Gate

```text
1) 沉降在 DEMSolver 与 RockyDEM 两侧都跑通(forward demo)。
2) 床高/堆积率跨码容差内一致;能量平衡不变量过(Codex reconcile)。
3) 吞吐表覆盖小→中 N(笔记本),GPU 大规模注脚。
```

## 失败处理

- 同类 gate 失败 ≤2 轮 repair,第 3 次停请用户决策。
- 若跨码床高/φ 显著不一致:这是新发现(法向接触在堆积载荷下的差异),停报告 Rui。
