# Session A Status — 总编排 / 架构
updated: 2026-06-11 (Fable 5 工作段)

## 当前任务
sim.py §6 写窗口已实现 + 13 项 V&V 绿，等最终全量门禁 → 提交 push → D 开 M0.3。

## 已完成（本轮，Fable 5）
- **sim.py §6 写窗口全量落地**（coupling_mesh_feedback.md §6 + D 5 问答复零偏差）：
  - compute_forces +3 参（couple_on/mw_force/mw_point）+ mesh 分支 staging 2 写
    （-spatial_bottom(ft) + cp，自有 cell 零原子）+ 槽满反作用丢失计数（I-3 纪律）
  - prune_slots 活槽清零（冷核；分离/退化命中当步归零，无陈旧聚合）
  - register_coupler：范围/重复 driven/规定运动冲突三重响亮校验 + mw 惰性分配
  - driven-mask：_advance_meshes 主循环 + pivot 块双守卫；set_mesh_motion 反向守卫；
    _sync_mesh_arrays 重建时保留 driven 行活值（堵住 D 设备速度表被覆盖的洞）
  - step()：couple_on 传参（零耦合零开销）+ coupler.update 钩点
    （post_integrate 后、_advance_meshes 前）
- **core/couplers.py 新建**：Coupler ABC（设备护栏入 base，025f63f 教训）+
  MeshReactionProbe 参考消费者（定序 gather，每 mesh 单线程升序 i,k，位级确定）
- **tests/test_couplers.py 13 项**：静载反力 = -mg rel 5e-5 / 力矩 = (cp-piv)×F rel 5e-5 /
  分离清零 / 位级确定性双跑 / 全部守卫响亮（含 set_mesh_motion 反向守卫 +
  _sync 保 driven 行两个后补洞的钉死测试）
- **G-7/G-8 编号修正**（c1e6545，E 流审计；diff_feasibility.md 定为编号真相源）
- **C sprint-2 合并**（739653e，255/1）+ **B 质量基 PSD 合并**（9c1e75a，268/1），均已 push
- **D 5 问答复**（SESSION_D_status.md，全按 D 倾向落锤）
- **F T1-9 派单**（SESSION_F_status.md：PBC v1 不可用→mesh 板三轴室；
  MeshReactionProbe 用法 + σ=F/A 路线 + 执行顺序）

## 阻塞项
- 无

## 下一步
1. 全量门禁绿 → 提交 + push origin/main → D 拉取开 M0.3 机械实现
2. D M0.3 提交后：触发 E 的 G-review（按 E 触发监听表）+ A review + 云 GPU 回归 + 合并
3. C sprint-3（3D 升级）设计讨论；B Mindlin-Deresiewicz 切向（下一个 Fable 5 候选）
4. F T1-9 交付后验收

## 给 Rui 的话
写窗口比设计文档多堵了两个洞（都有测试钉死）：
- set_mesh_motion 可在注册后给 driven mesh 设规定运动，绕过 register 守卫 → 已堵
- set_mesh_motion 任意 mesh 触发全表重建，会把 D 的 coupler 维护的设备速度表行清零 → 已堵（重建时保留 driven 行）
