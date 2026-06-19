"""Demo 02 — 网格墙反作用力（应力探针）。

演示：MeshReactionProbe（Coupler）测量颗粒压在网格边界上的合反力/合力矩。
一颗球静压在一块水平板上，板受的反力应精确等于球重 mg（牛顿第三定律 + 静力学）。

看什么：probe.force(0) 的 y 分量 = -mg（rel ~1e-3）。这是三轴/料仓壁应力
σ=F/A 测量的基础设施（F 流 T1-9 三轴体模量用的就是它）。

对应 V&V：tests/test_couplers.py（静载反力/力矩/分离清零/位级确定性）。
"""
import math
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np
import warp as wp
from simtalks.particle.engine import DEMSolver
from simtalks.core.couplers import MeshReactionProbe


def main():
    r = 1e-3
    rho = 2500.0
    m = 4.0 / 3.0 * math.pi * r**3 * rho
    mg = m * 9.81

    # 一块 y=0 的水平方板（2 三角形），球压在板上方
    half = 0.05
    verts = [[-half, 0, -half], [half, 0, -half], [half, 0, half], [-half, 0, half]]
    faces = [0, 1, 2, 0, 2, 3]
    sim = DEMSolver(n=1, radius=r, mass=m,
                 box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model="hertz", e_star=1e6, nu=0.3, beta=0.9, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, -9.81, 0.0),
                 global_damping=50.0,
                 meshes=[{"vertices": verts, "faces": faces}])
    sim.x = wp.array(np.array([[0.0, r - 2e-6, 0.0]], dtype=np.float32),
                     dtype=wp.vec3, device=sim.device)

    probe = MeshReactionProbe()
    sim.register_coupler(probe)        # 首次注册自动分配 staging 数组

    for _ in range(4000):
        sim.step(2e-6)

    fx, fy, fz = probe.force(0)
    print(f"球重 mg          = {mg:.6e} N")
    print(f"板受反力 (x,y,z) = ({fx:.3e}, {fy:.6e}, {fz:.3e}) N")
    print(f"相对误差         = {abs(abs(fy) - mg) / mg:.2e}")
    print("→ 板反力 y 分量 = -mg（牛顿第三定律）；σ = |F| / 板面积 即墙应力。")


if __name__ == "__main__":
    main()
