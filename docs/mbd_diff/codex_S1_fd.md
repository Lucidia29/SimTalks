# Codex 简报 — S1 双盲 FD 金标准（terramechanics 接触参数梯度）

## 角色
双盲金标准。**不读** `simtalks/mbd_diff/fd.py` 的差分实现（你独立写 FD 循环）。
但**必须用同一份前向 + 同一个床 IC**——否则颗粒噪声不共模相消，对不齐。

## 关键：common-mode 前向 + 固定床 IC
S1 = 在**同一个 settled 床**（baseline 参数一次性沉降）上，对接触叶子（kn, mu, mu_r）
求观测量的 d/dθ。前向是 `simtalks.mbd_diff.observe.observe(params, bed, r_p, bed_top)`
（bitwise 确定）。你与我**必须吃同一份床 IC + 同一个 observe()**，被检验的只是 FD 差分逻辑。

## 任务
1. 取共模前向：`from simtalks.mbd_diff import GroundParams, settle_bed, observe, CAL, LEAVES`。
   `p=GroundParams(); bed,r_p,bed_top = settle_bed(p, CAL)`（这步昂贵，只做一次）。
   **直接复用 observe/settle_bed**，不要自己重建 rig（重建会破坏 common-mode）。
2. 独立写中心 FD：对每个 leaf ∈ {kn, mu, mu_r}，用相对步长 h_rel ∈ {1.5e-2, 7e-3}：
   `p_plus = p.perturbed(leaf, +h); p_minus = p.perturbed(leaf, -h)`；
   `d = (observe(p_plus)[obs] - observe(p_minus)[obs]) / (getattr(p_plus,leaf)-getattr(p_minus,leaf))`。
   观测量 obs ∈ {`traction`, `sinkage_mm`}。
3. 判据（与 D-line 同精神，但颗粒前向噪声大 → 判符号稳健，不判动态幅值）：
   - **sinkage 三符号全负**（kn/mu/mu_r：更强/更硬土 → 更少沉陷，Bekker）；跨 h 符号不翻。
   - 干净锚 `sinkage_mm/mu` 幅值跨 h 收敛（相邻 rtol < 0.2）。
   - `traction`（Wong 轴，动态）梯度此尺度**噪声主导**——只报数，**不判符号**（S2 冻结伴随
     / showcase 尺度才稳健，见 `simtalks/mbd_diff/observe.py` 模块 docstring）。
4. 对账我的金标准 `docs/mbd_diff/golden_S1.json`：sinkage 三符号一致 + 干净锚 rtol 同量级即过。

## 产出
`docs/mbd_diff/golden_S1_codex.json`：`{"jacobian": {"<obs>/<leaf>": val, ...},
"h_rels": [...], "jacobian_per_h": [...], "sinkage_signs_all_negative": <bool>,
"clean_anchor_rtol": <float>, "agree_with_d": <bool>, "forward_source": "observe+settle_bed"}`。
脚本留 `scripts/mbd_diff_fd_codex_S1.py`。用 .venv 的 python，cwd=mbd worktree。完成回报三符号 + 干净锚 rtol + agree。

```bash
codex exec --cd C:/_Projects/SimTalks/mbd --skip-git-repo-check -s workspace-write \
  -m gpt-5.5 -c model_reasoning_effort="xhigh" "执行 docs/mbd_diff/codex_S1_fd.md" < /dev/null
```
