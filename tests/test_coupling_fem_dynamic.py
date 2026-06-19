"""F3 V&V —— 动态 DEM⇄FEM 表面速度反馈（FemCoupler dynamic=True）。

A 的 sim.py F3 hook（6eecdc1，per-vertex 表面速度，重心插值）+ 本线 coupler 侧速度写回。
锚：FEM 墙以速度 v 上行撞静止颗粒。
  - 弹性 sanity：~2v（几何即给，F2/F3 同）。
  - 运动墙恢复系数：阻尼下颗粒得 (1+e)v；F3（用面速度 v）命中，F2（面速度读 0）偏。
"""
import math

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simtalks.particle.engine import DEMSolver
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler

DEV = "cpu"
R = 3e-3
MASS = 2500.0 * 4.0 / 3.0 * math.pi * R ** 3
H = 0.04
_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def _column(a=0.04, nz=4):
    xs = np.linspace(-a / 2, a / 2, 3)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * 3 + j) * (nz + 1) + k
    nodes = np.zeros((3 * 3 * (nz + 1), 3))
    for i in range(3):
        for j in range(3):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = [xs[i], xs[j], zs[k]]
    elems = []
    for i in range(2):
        for j in range(2):
            for k in range(nz):
                h = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                     nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX6:
                    elems.append([h[t[0]], h[t[1]], h[t[2]], h[t[3]]])
    top_ids = [nid(i, j, nz) for i in range(3) for j in range(3)]
    tmap = {t: m for m, t in enumerate(top_ids)}
    faces = []
    for i in range(2):
        for j in range(2):
            q = [tmap[nid(i, j, nz)], tmap[nid(i + 1, j, nz)],
                 tmap[nid(i + 1, j + 1, nz)], tmap[nid(i, j + 1, nz)]]
            faces += [q[0], q[1], q[2], q[0], q[2], q[3]]
    return (np.array(nodes), np.array(elems, int),
            {"vertices": nodes[top_ids].tolist(), "faces": faces})


def _dem(beta, mesh):
    return DEMSolver(n=1, radius=R, mass=MASS, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                  model='hertz', e_star=1e6, nu=0.3, beta=beta, mu=0.0,
                  open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0),
                  global_damping=0.0, meshes=[mesh], device=DEV)


def _restitution(beta, u=0.5, steps=6000, dt=2e-6):
    """e from a particle hitting a STATIONARY rigid mesh wall (pure DEM)."""
    _, _, mesh = _column()
    sim = _dem(beta, mesh)
    sim.x = wp.array([[0.0, 0.0, H + R + 2e-3]], dtype=wp.vec3, device=DEV)
    sim.v = wp.array([[0.0, 0.0, -u]], dtype=wp.vec3, device=DEV)
    vz_up = 0.0
    for _ in range(steps):
        sim.step(dt)
        vz_up = max(vz_up, float(sim.v.numpy()[0, 2]))
    return vz_up / u


def _moving_wall(dynamic, beta, v=0.5, steps=6000, dt=2e-6):
    """FEM block driven rigidly UP at v; stationary particle above. Return vz_max."""
    nodes, elems, mesh = _column()
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV)
    fem.set_driven_velocity(list(range(fem.n_node)), [0.0, 0.0, v])
    sim = _dem(beta, mesh)
    sim.x = wp.array([[0.0, 0.0, H + R + 3e-4]], dtype=wp.vec3, device=DEV)
    cpl = FemCoupler(fem, bidirectional=True, dynamic=dynamic)
    cpl.bind(sim, 0)
    sim.register_coupler(cpl)
    vz_max = 0.0
    for _ in range(steps):
        sim.step(dt)
        vz_max = max(vz_max, float(sim.v.numpy()[0, 2]))
    return vz_max


def test_f3_elastic_moving_wall_gives_2v():
    # elastic (beta=0): a wall at v elastically hits a stationary particle -> ~2v
    v = 0.5
    vz = _moving_wall(dynamic=True, beta=0.0, v=v)
    assert 1.7 * v < vz < 2.1 * v


def test_f3_matches_moving_wall_restitution():
    # dissipative: particle leaves at (1+e)v; F3 (uses surface velocity v) hits it
    v, beta = 0.5, 0.5
    e = _restitution(beta, u=v)
    vz_f3 = _moving_wall(dynamic=True, beta=beta, v=v)
    assert abs(vz_f3 - (1.0 + e) * v) / ((1.0 + e) * v) < 0.10


def test_f3_velocity_feedback_changes_result_vs_f2():
    # F3 (surface velocity fed) differs from F2 (surface velocity read as 0)
    v, beta = 0.5, 0.5
    vz_f3 = _moving_wall(dynamic=True, beta=beta, v=v)
    vz_f2 = _moving_wall(dynamic=False, beta=beta, v=v)
    assert abs(vz_f3 - vz_f2) / v > 0.04
    e = _restitution(beta, u=v)
    # F3 is the physically correct one (closer to the (1+e)v moving-wall result)
    assert abs(vz_f3 - (1 + e) * v) < abs(vz_f2 - (1 + e) * v)


def test_f3_requires_bidirectional():
    nodes, elems, _ = _column()
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV)
    with pytest.raises(ValueError):
        FemCoupler(fem, bidirectional=False, dynamic=True)
