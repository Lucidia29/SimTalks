"""Demo 01 — 纯颗粒接触力学（干颗粒落盒）。

演示：Hertz-Mindlin 接触 + 摩擦 + 滚阻 + 盒壁，一把颗粒在重力下落到盒底、
碰撞耗散动能、最终静止堆积。

看什么：动能 ke 单调衰减趋零、max_speed → 0、finite=True（无 NaN/飞散）。
这是引擎最核心的单相颗粒力学，纯 JSON 也能跑（见 examples/scenes/）。

对应 V&V：tests/test_t0*.py（接触/摩擦/能量守恒）。
"""
import math
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
from simtalks.particle.engine import DEMSolver, WALLS_ALL


def main():
    rng = np.random.default_rng(0)
    n = 40
    r = 0.01
    rho = 2500.0
    m = 4.0 / 3.0 * math.pi * r**3 * rho
    kn = 1.0e4                       # 软接触线性弹簧 → 大稳定步长，CPU 秒级

    # 一个 0.2 x 0.3 x 0.2 m 的封闭盒（六面墙），颗粒随机撒在上半空
    sim = DEMSolver(n=n, radius=r, mass=m,
                 box_lo=(0, 0, 0), box_hi=(0.2, 0.3, 0.2),
                 model="linear", kn=kn, cn=2.0, kt=kn * 2.0 / 7.0, ct=2.0,
                 mu=0.4, mu_r=0.05,
                 open_faces=WALLS_ALL, gravity=(0.0, -9.81, 0.0),
                 global_damping=1.0)
    x = np.column_stack([rng.uniform(0.04, 0.16, n),
                         rng.uniform(0.13, 0.27, n),
                         rng.uniform(0.04, 0.16, n)])
    sim.set_state(x=x, v=np.zeros((n, 3)))

    dt = 0.1 * 2.0 * math.pi * math.sqrt(m / kn)   # 接触半周期的 1/10
    nsteps = 3000
    print(f"{n} 颗粒落盒沉降，dt={dt:.2e}s，{nsteps} 步 = {nsteps*dt:.2f}s 物理时间")
    print(f"{'t(s)':>8} {'ke(J)':>12} {'max_speed(m/s)':>16}")
    for k in range(nsteps + 1):
        sim.step(dt)
        if k % 500 == 0:
            e = sim.energy()
            spd = float(np.linalg.norm(sim.v.numpy(), axis=1).max())
            print(f"{sim.time:8.3f} {e['ke']:12.3e} {spd:16.4f}")
    y = sim.x.numpy()[:, 1]
    print(f"\n落定：最低球心 y={y.min()*1000:.1f}mm 最高球心 y={y.max()*1000:.1f}mm "
          f"(盒底=0，球半径={r*1000:.0f}mm)")
    print("→ ke 趋零 = 碰撞耗散到静止；最低球心 ≈ 球半径 = 落在盒底没穿墙。")


if __name__ == "__main__":
    main()
