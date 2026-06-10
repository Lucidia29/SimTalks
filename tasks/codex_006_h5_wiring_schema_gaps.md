# 任务编号: codex_006_h5_wiring_schema_gaps

## 目标
两个 SPRINT 级修复（来自 docs/review_d6_findings.json）：
A. runner 接线 HDF5 输出（h5io 已落地）；B. schema/runner 校验缺口补全。

## 上下文
仓库 `C:\_Projects\Mac\demcore`（venv `.venv`）。`demcore/h5io.py` 提供
H5Writer(path, sim, description)/write_frame(sim)，`demcore/runner.py` 的 run()
目前只写 vtp 帧；`demcore/schema.py` 是 pydantic Scene。

## 交付物
A. `demcore/runner.py`：
   - Output.formats 含 "h5" 时：run() 开始处创建
     `H5Writer(os.path.join(out_dir, "result.h5"), sim, scene.description)`，
     每个输出帧调 write_frame(sim)，结束后正常关闭（若 H5Writer 需要 close/flush
     则补；h5py 文件对象注意 with/close）
   - frame_interval > 0 但换算后 frame_every == 0（间隔小于 dt）→ raise ValueError
     （明确报文：frame_interval 必须 ≥ dt）
   - steps == 0（duration < dt/2）→ raise ValueError
B. `demcore/schema.py` 校验补全（pydantic validator）：
   - PackedBed：region_hi > region_lo 每轴
   - ExplicitParticles：velocities 非 None 时长度必须等于 positions
   - PourInjector：disk_radius ≥ 2.5 * radius（否则点阵容量为零）
   - Scene 级：所有 PackedBed region 必须落在 domain 内（含半径余量可忽略）
C. `tests/test_codex_006.py`：每条规则一个负例（pytest.raises）+ h5 输出端到端
   正例（小场景 2-3 帧 → H5Reader 读回帧数与 times 一致；参考 tests/test_h5io.py
   与 tests/test_schema_runner.py 的写法）。

## 红线
- 不修改 `demcore/sim.py`、`demcore/h5io.py`（若 H5Writer 缺 close 方法，可以在
  h5io.py 仅追加 close/上下文管理器方法，不改既有行为）。
- 不引用 `C:\_Projects\Mac\solver`。

## 验收标准
`.venv\Scripts\python -m pytest tests -q` 全量绿（含新增）。

## 完成动作
`tests/test_codex_006.py` 模块 docstring 末尾加 `codex_006 done`。
