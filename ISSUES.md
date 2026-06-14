# 问题登记板(案例验证流 → 归属流)

格式:`[编号] [严重度] [发现案例] 现象 / 复现方式 / 疑似根因 / 归属流 / 状态`

| # | 严重度 | 来源案例 | 现象与复现 | 疑似根因 | 归属 | 状态 |
|---|--------|---------|-----------|---------|------|------|
| I-1 | MEDIUM | 螺旋输送(EDEM) | 第二轮云上运行 80 步/s vs 剖析 900 步/s,同码同机未复现 | 疑似被杀进程残留 CUDA 上下文;已有防复发机制(密集遥测+脱挂运行) | B 观察 | 监控中 |
| I-2 | LOW | 螺旋输送(EDEM) | EDEM deck 截图 Motion -600°/s vs 数据记录 300°/s,差一倍 | deck 保存后 GUI 又改过?以数据为准跑 | 等 Rui 确认 | 待确认 |
| I-3 | MEDIUM | 螺旋输送(EDEM) | 云端 VTP 帧静默丢失(20 帧只得 2 帧) | 云环境无 pyvista,dump 异常被 `except:pass` 吞掉——违反"无静默截断"原则 | 已修复:viz 纯 numpy VTP 兜底写出 + 帧失败显式打印;可视化补跑进行中 | 已修复 |
| I-4 | HIGH | Factory 合并对抗 review | 料工厂供料充足却少投 1/36 颗,report 无 warning 静默丢失(端到端复现);幅度按需求线性放大(~400/10000) | runner.py 缺料判据 `residual/demanded>0.05` 相对门吞掉 <5% 缺料——**同 I-3 同类,违反"无静默截断"** | A 合并把关 | 已修复:merge 16da34a 去相对门,`_is_shortfall()` 任意≥1 可投单位即告警,mass 模式取最轻颗粒(min);test_factory 钉死(变异测试) |
| I-5 | LOW | T1-12 旋转筒分选 (drum segregation) | 线性接触模型单一 cn 参数无法在不同质量颗粒间维持一致恢复系数:size ratio 3:1 时 small-small COR≈0.07 (过阻尼),large-large COR≈0.6 (欠阻尼);分选指数 \|S\|=0.07 信号显著但方向反相 (large-to-core),与 Liao&Hsiau 2008 低 Fr 反向分选一致,但也可能是阻尼不对称的人工产物 | 单一 cn 不随 m_eff 缩放;切到 Hertz model 配 beta (质量无关的恢复系数阻尼) 可区分 | B (sim.py 接触模型) | 待复核;不阻塞 T1-12 GREEN |
| I-6 | MEDIUM | T1-9 FCC 三轴 (Phase 2 壁面应力) | A 派单称 MeshReactionProbe/§6 力回馈"✅已交付 main 可用,test_couplers 11 绿";git 实况为**未提交**:main worktree 中 `simtalks/sim.py` 为 modified-未提交、`simtalks/core/couplers.py`+`tests/test_couplers.py` 为 untracked(`??`),origin/main 与 HEAD(9c1e75a)树内均无此接口。F 流独立 worktree 无法 merge 取用 | 代码在 A 的 main 工作区磁盘上但未 `git add`/commit/push;worktree 间不共享未提交改动 → 对 F 流"等于不存在"(违反 COORDINATION"共享介质=git 文件") | A (提交+push §6 链路到 main) | 待 A 提交;Phase 1 (几何 φ=0.7405+接触检测 Z=12) 已 GREEN 不阻塞,Phase 2 (K vs Hertz-FCC) 阻塞 |
