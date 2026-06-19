"""Demo 03 — 接触热传导。

演示：ThermalField（FieldPlugin）通过颗粒接触点传导热量。两颗相互接触、
初始温差 100K 的同材料球，温差按 DT(t)=DT0·exp(-t/τ) 指数衰减，
τ 由收缩热导 H=2·k_s·a 解析给出（Batchelor-O'Brien 1977）。

看什么：仿真温差衰减曲线落在解析 exp(-t/τ) 上；平均温度守恒（绝热系统）。

对应 V&V：tests/test_t0_thermal.py（T0-11 双球 + T0-12 链稳态）。
"""
import math
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
from simtalks.particle.engine import DEMSolver
from simtalks.fields.thermal import ThermalField


def main():
    rho, R, cp, k_s = 2500.0, 0.01, 500.0, 50.0
    mass = 4.0 / 3.0 * math.pi * R**3 * rho
    cap = mass * cp
    delta = 2.0e-4                          # 接触重叠
    a = math.sqrt(0.5 * R * delta)          # 接触斑半径
    H = 2.0 * k_s * a                        # 同材料收缩热导 W/K
    tau = cap / (2.0 * H)                    # 双 lumped 容时间常数

    # 两球静接触（力学惰性：只用颗粒数组+网格，不调 sim.step）
    sim = DEMSolver(n=2, radius=R, mass=mass,
                 box_lo=(0, 0, 0), box_hi=(4, 4, 4),
                 model="linear", kn=1e5, open_faces=(False,) * 6,
                 gravity=(0, 0, 0))
    sim.set_state(x=[[1.0, 1.0, 1.0], [1.0 + 2 * R - delta, 1.0, 1.0]],
                  v=np.zeros((2, 3)))
    field = ThermalField(sim, k_s=k_s, c_p=cp)
    field.set_temperature([300.0, 400.0])   # 温差 100K

    # stable_dt 是显式更新的稳定上界；这里用 τ/30 细分以看清衰减曲线
    dt = min(field.stable_dt(safety=0.4), tau / 30.0)
    nsteps = int(2.5 * tau / dt)
    sample_every = max(1, nsteps // 5)
    print(f"双球接触热传导：H={H:.4f} W/K, τ={tau:.2f}s, dt={dt:.3f}s")
    print(f"{'t(s)':>8} {'DT_sim(K)':>12} {'DT_analytic(K)':>16} {'Tmean(K)':>10}")
    t = 0.0
    for k in range(nsteps + 1):
        if k % sample_every == 0:
            T = field.get_temperature()
            dT, tmean = abs(T[1] - T[0]), 0.5 * (T[0] + T[1])
            print(f"{t:8.2f} {dT:12.3f} {100*math.exp(-t/tau):16.3f} {tmean:10.4f}")
        field.step(dt)
        t += dt
    print("→ 温差落在解析 exp(-t/τ) 上；Tmean 恒为 350K = 绝热守恒。")


if __name__ == "__main__":
    main()
