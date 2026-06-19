"""Demo 04 — CFD-DEM 曳力沉降（单向耦合）。

演示：UniformFlowDrag（FieldPlugin）在静止流体中给颗粒施加 Stokes 曳力 + 浮力。
一颗玻璃球在水中沉降，加速到终端速度——此时重力-浮力=曳力，速度恒定。
终端速度有解析解 v_t=(ρ_p-ρ_f)g·d²/(18μ)（Stokes 定律）。

看什么：仿真终端速度收敛到解析 v_t（rel <0.5%）。这是 CFD-DEM 曳力护城河的
最小单元；流化床（demo_06）就是把这个反过来：流体托起颗粒床。

对应 V&V：tests/test_coupling_drag.py（T0-13，Stokes + Schiller-Naumann 双律）。
"""
import math
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
from simtalks.particle.engine import DEMSolver, WALLS_ALL
from simtalks.coupling import UniformFlowDrag


def main():
    g, rho_f, mu_f, rho_p = 9.81, 1000.0, 1.0e-3, 2500.0
    r = 2.5e-5                                    # d=50um → Re_t~0.1，Stokes 适用
    d = 2.0 * r
    m = 4.0 / 3.0 * math.pi * r**3 * rho_p
    v_t = (rho_p - rho_f) * g * d * d / (18.0 * mu_f)        # Stokes 终端速度
    tau = rho_p * d * d / (18.0 * mu_f)                       # 弛豫时间

    sim = DEMSolver(n=1, radius=r, mass=m,
                 box_lo=(0, 0, 0), box_hi=(0.01, 0.01, 0.01),
                 model="linear", kn=1e4, cn=0.0, mu=0.0,
                 open_faces=WALLS_ALL, gravity=(0.0, -g, 0.0))
    sim.set_state(x=[[0.005, 0.005, 0.005]], v=[[0.0, 0.0, 0.0]])
    drag = UniformFlowDrag(rho_f=rho_f, mu_f=mu_f, law="stokes")
    sim.attach_plugin(drag)

    dt = tau / 50.0
    print(f"玻璃球 d=50um 水中沉降：解析终端速度 v_t={v_t*1000:.4f} mm/s, τ={tau:.2e}s")
    print(f"{'t/τ':>8} {'v_sim(mm/s)':>14} {'v_t·(1-e^-t/τ)':>16}")
    for k in range(301):
        sim.step(dt)
        if k % 50 == 0:
            v = -float(sim.v.numpy()[0, 1])
            print(f"{k*dt/tau:8.1f} {v*1000:14.4f} "
                  f"{v_t*(1-math.exp(-k*dt/tau))*1000:16.4f}")
    v_final = -float(sim.v.numpy()[0, 1])
    print(f"\n终端速度 rel 误差 = {abs(v_final - v_t)/v_t:.2e}")
    print("→ 沉降速度收敛到 Stokes 解析 v_t = 重力浮力曳力三者平衡。")


if __name__ == "__main__":
    main()
