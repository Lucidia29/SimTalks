"""T0-4 comparison figure: sim vs Kharaz 2001 (e_t and rebound angle)."""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.kharaz_oblique import run_oblique, load_reference

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_d1")
BETA = 0.0144
MU, E_N = 0.092, 0.98

et_ref, ra_ref = load_reference()
angles = np.linspace(2, 87, 30)
sim = [run_oblique(a, BETA) for a in angles]
sim_et = [s[0] for s in sim]
sim_ra = [s[1] for s in sim]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(angles, sim_et, "-", color="tab:blue", lw=2, label="simtalks (Hertz-Mindlin)")
ax1.plot([a for a, _ in et_ref], [v for _, v in et_ref], "o", color="crimson",
         ms=7, label="Kharaz 2001 (实验, 数字化)")
# analytic sliding relation
ts = np.linspace(30, 87, 50)
ax1.plot(ts, 1 - MU * (1 + E_N) / np.tan(np.radians(ts)), "--", color="gray",
         lw=1, label="滑动区解析解 1-μ(1+e_n)cotθ")
ax1.axvspan(0, 9, color="orange", alpha=0.12)
ax1.text(4.5, 0.62, "HM no-slip\n近法向高估\n(已登记)", fontsize=8, ha="center")
ax1.set_xlabel("入射角（自法向, deg）")
ax1.set_ylabel("切向恢复系数 e_t")
ax1.set_title("T0-4a 切向恢复系数")
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

ax2.plot(angles, sim_ra, "-", color="tab:blue", lw=2, label="simtalks (Hertz-Mindlin)")
ax2.plot([a for a, _ in ra_ref], [v for _, v in ra_ref], "o", color="crimson",
         ms=7, label="Kharaz 2001 (实验, 数字化)")
ax2.axhline(0, color="k", lw=0.6)
ax2.axvspan(7, 33, color="tab:green", alpha=0.10)
ax2.text(20, -6.5, "切向速度反转区\n(Mindlin 特征)", fontsize=9, ha="center",
         color="darkgreen")
ax2.set_xlabel("入射角（自法向, deg）")
ax2.set_ylabel("反弹角（接触点定义, deg）")
ax2.set_title("T0-4b 反弹角")
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

fig.suptitle("T0-4 斜碰撞验证：simtalks Hertz-Mindlin vs Kharaz et al. (2001)  "
             "[5mm Al₂O₃ / 玻璃, 3.9 m/s, μ=0.092, e_n=0.98]", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "t0_4_kharaz.png"), dpi=140)
print("saved t0_4_kharaz.png")
