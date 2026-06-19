"""Generate D1 report charts into docs/report_d1/."""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simtalks.particle.engine import DEMSolver, FIX_ROTATION

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_d1")
os.makedirs(OUT, exist_ok=True)

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
G = 9.81


def fig_t0_2():
    """Bouncing sphere: trajectory + measured vs analytic restitution."""
    kn = 1e5
    zeta = 0.1
    cn = 2.0 * zeta * math.sqrt(kn * MASS)
    gamma = cn / (2.0 * MASS)
    omega_d = math.sqrt(kn / MASS - gamma**2)
    e_ana = math.exp(-math.pi * gamma / omega_d)

    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=kn, cn=cn, gravity=(0.0, -G, 0.0))
    h0 = 0.06
    sim.set_state(x=[[0.5, h0, 0.5]], v=[[0, 0, 0]])
    dt = 2e-6
    T, Y = [], []
    for s in range(400000):
        sim.step(dt)
        if s % 200 == 0:
            T.append(s * dt)
            Y.append(sim.get_state()[0][0][1])
    T, Y = np.array(T), np.array(Y)

    # measured restitution from peak heights: e = sqrt(h2/h1)
    drop = h0 - R
    peaks = []
    for i in range(1, len(Y) - 1):
        if Y[i] > Y[i - 1] and Y[i] > Y[i + 1] and Y[i] > R * 1.5:
            peaks.append(Y[i])
    e_meas = math.sqrt((peaks[0] - R) / drop) if peaks else float("nan")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(T, Y * 1000)
    ax.axhline(R * 1000, color="gray", ls="--", lw=0.8, label="地面接触高度 r")
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("球心高度 y (mm)")
    ax.set_title(
        f"T0-2 恢复系数验证（线性弹簧-阻尼, ζ=0.1）\n"
        f"解析 e = exp(-πγ/ω_d) = {e_ana:.4f}   |   "
        f"首次回弹高度实测 e = {e_meas:.4f}   |   "
        f"偏差 {abs(e_meas-e_ana)/e_ana*100:.2f}%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "t0_2_restitution.png"), dpi=140)
    print("t0_2 done", e_ana, e_meas)


def fig_t0_3():
    """Hertz impact: overlap history vs analytic delta_max and t_c."""
    e_star = 1e7
    m_eff = MASS / 2.0
    r_eff = R / 2.0
    v_rel = 1.0
    d_max = (15.0 * m_eff * v_rel**2 / (16.0 * e_star * math.sqrt(r_eff))) ** 0.4
    t_c = 2.94328 * d_max / v_rel

    sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="hertz", e_star=e_star, beta=0.0,
                 gravity=(0.0, 0.0, 0.0))
    gap = 2e-4
    sim.set_state(x=[[0.5 - R - gap / 2, 0.5, 0.5], [0.5 + R + gap / 2, 0.5, 0.5]],
                  v=[[0.5, 0, 0], [-0.5, 0, 0]])
    dt = 2e-6
    T, D = [], []
    t0 = None
    for s in range(1400):
        sim.step(dt)
        x, _ = sim.get_state()
        delta = 2 * R - (x[1][0] - x[0][0])
        T.append(s * dt)
        D.append(max(delta, 0.0))
        if delta > 0 and t0 is None:
            t0 = s * dt
    T, D = np.array(T), np.array(D)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot((T - t0) * 1e3, D * 1e6, label="仿真重叠量 δ(t)")
    ax.axhline(d_max * 1e6, color="crimson", ls="--",
               label=f"Hertz 解析 δ_max = {d_max*1e6:.1f} μm")
    ax.axvline(t_c * 1e3, color="darkorange", ls=":",
               label=f"Hertz 解析接触时间 t_c = {t_c*1e3:.3f} ms")
    ax.set_xlim(-0.1, t_c * 1e3 * 1.4)
    ax.set_xlabel("接触起始后时间 (ms)")
    ax.set_ylabel("重叠量 δ (μm)")
    ax.set_title("T0-3 Hertz 正碰验证：仿真曲线 vs 理论极值/接触时长")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "t0_3_hertz.png"), dpi=140)
    print("t0_3 done", d_max, D.max())


def _incline_curve(theta_deg, mu_s, mu_r, fix_rotation, steps=16000, dt=2e-5):
    th = math.radians(theta_deg)
    kn = 1e5
    cn = 2.0 * 0.7 * math.sqrt(kn * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=kn, cn=cn, ct=20.0, mu=mu_s, mu_r=mu_r,
                 gravity=(G * math.sin(th), -G * math.cos(th), 0.0))
    delta0 = MASS * G * math.cos(th) / kn
    sim.set_state(x=[[0.5, R - delta0, 0.5]], v=[[0, 0, 0]],
                  flags=[FIX_ROTATION] if fix_rotation else [0])
    T, X = [], []
    for s in range(steps):
        sim.step(dt)
        if s % 80 == 0:
            T.append(s * dt)
            X.append(sim.get_state()[0][0][0] - 0.5)
    return np.array(T), np.array(X)


def fig_t0_56():
    cases = [
        (24.0, 0.5, 0.0, True,  "T0-5  24° < 26.6°（静止）", "tab:blue", "-", 2.8),
        (29.0, 0.5, 0.0, True,  "T0-5  29° > 26.6°（滑动）", "tab:red", "-", 2.8),
        (8.0,  0.6, 0.2, False, "T0-6   8° < 11.3°（静止）", "tab:green", "--", 1.6),
        (15.0, 0.6, 0.2, False, "T0-6  15° > 11.3°（滚动）", "tab:orange", "--", 1.6),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for theta, mu_s, mu_r, fixrot, label, color, ls, lw in cases:
        T, X = _incline_curve(theta, mu_s, mu_r, fixrot)
        ax.plot(T, np.abs(X) * 1000, label=label, color=color, ls=ls, lw=lw)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("时间 t (s)")
    ax.set_ylabel("沿斜面位移 |x| (mm, symlog)")
    ax.set_title("T0-5/6 摩擦临界角验证：滑动 μ_s=0.5 (θ_c=26.6°)，滚动 μ_r=0.2 (θ_c=11.3°)\n"
                 "临界角以下位移有界（微滑移加载后静止），以上持续增长")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "t0_56_friction.png"), dpi=140)
    print("t0_56 done")


def fig_perf():
    labels = ["CPU 笔记本\n(单线程)", "4090D v0.1\n1e6 无历史", "4090D v0.2\n1e6 含历史",
              "4090D v0.1\n1e7 无历史", "4090D v0.2\n1e7 含历史"]
    vals = [1.6e6, 1.586e9, 8.90e8, 1.080e9, 6.38e8]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, vals,
                  color=["gray", "#76b7b2", "#4e79a7", "#76b7b2", "#4e79a7"])
    ax.set_yscale("log")
    ax.set_ylabel("particle-steps / s（对数轴）")
    ax.set_title("吞吐量基线（重力填充稀疏接触工况 = 上限包络，非堆积稳态）")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15,
                f"{v/1e6:,.0f}M" if v < 1e9 else f"{v/1e9:.2f}B",
                ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "performance.png"), dpi=140)
    print("perf done")


if __name__ == "__main__":
    fig_t0_2()
    fig_t0_3()
    fig_t0_56()
    fig_perf()
    print("all charts written to", OUT)
