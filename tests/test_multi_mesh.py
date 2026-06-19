"""Multi-mesh boundaries: independent geometry, material and rigid motion.

  1. two stacked plates: sphere rests on the upper one (nearest-mesh wins);
  2. static floor + separately rotating paddle: the paddle sweeps a resting
     sphere sideways while the floor stays put (per-mesh motion);
  3. checkpoint round-trip preserves both meshes and their motions.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver

R = 0.01
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
KN = 1e5


def _plate(y, size=0.5, center=(0.0, 0.0)):
    cx, cz = center
    v = np.array([[cx - size, y, cz - size], [cx + size, y, cz - size],
                  [cx + size, y, cz + size], [cx - size, y, cz + size]],
                 dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return v, f


def test_two_plates_rest_on_upper():
    v0, f0 = _plate(0.0, size=1.0)
    v1, f1 = _plate(0.1, size=0.2)        # small upper plate
    cn = 2.0 * 0.5 * math.sqrt(KN * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-2, -1, -2),
                 box_hi=(2, 2, 2), model="linear", kn=KN, cn=cn, mu=0.3,
                 meshes=[{"vertices": v0, "faces": f0},
                         {"vertices": v1, "faces": f1}],
                 gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[0.0, 0.3, 0.0]], v=[[0, 0, 0]])
    for _ in range(60000):
        sim.step(2e-5)
    x, v = sim.get_state()
    assert abs(x[0][1] - (0.1 + R)) < 1e-3, f"rest height {x[0][1]:.4f}"
    assert np.linalg.norm(v[0]) < 1e-2


def test_static_floor_with_rotating_paddle():
    vf, ff = _plate(0.0, size=1.0)
    # vertical paddle: small plate in the XY plane at z=0... build directly
    vp = np.array([[0.05, 0.0, -0.15], [0.05, 0.05, -0.15],
                   [0.05, 0.05, 0.15], [0.05, 0.0, 0.15]], dtype=np.float32)
    fp = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    cn = 2.0 * 0.5 * math.sqrt(KN * MASS)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-2, -1, -2),
                 box_hi=(2, 2, 2), model="linear", kn=KN, cn=cn, ct=cn,
                 mu=0.4,
                 meshes=[{"vertices": vf, "faces": ff},
                         {"vertices": vp, "faces": fp,
                          "omega": (0.0, -2.0, 0.0),  # sweep toward +z side
                          "pivot": (0.0, 0.0, 0.0)}],
                 gravity=(0.0, -9.81, 0.0))
    # sphere resting on the floor in the paddle's sweep circle
    sim.set_state(x=[[0.0, R, 0.10]], v=[[0, 0, 0]])
    floor_before = sim.meshes[0].points.numpy().copy()
    for _ in range(30000):                 # 0.6 s; paddle sweeps ~69 deg
        sim.step(2e-5)
    x, v = sim.get_state()
    floor_after = sim.meshes[0].points.numpy()
    assert np.array_equal(floor_before, floor_after), "floor must not move"
    # paddle reached the sphere and shoved it tangentially
    disp = np.array(x[0]) - [0.0, R, 0.10]
    assert np.linalg.norm(disp[[0, 2]]) > 0.05, f"not swept: {disp}"
    assert x[0][1] < 0.05, "sphere should stay near the floor"


def test_checkpoint_two_meshes_roundtrip(tmp_path):
    import os
    v0, f0 = _plate(0.0)
    v1, f1 = _plate(0.2, size=0.1)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-1, -1, -1),
                 box_hi=(1, 1, 1), model="linear", kn=KN,
                 meshes=[{"vertices": v0, "faces": f0, "material": 0},
                         {"vertices": v1, "faces": f1,
                          "velocity": (0.1, 0, 0), "omega": (0, 1, 0),
                          "pivot": (0, 0.2, 0)}],
                 gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[0.0, 0.5, 0.0]], v=[[0, 0, 0]])
    ck = os.path.join(tmp_path, "mm.npz")
    sim.save(ck)
    b = DEMSolver.load(ck)
    assert b.n_mesh == 2
    assert np.allclose(b.meshes[1].points.numpy(), v1)
    assert abs(b._mesh_motion[1][0][0] - 0.1) < 1e-12
    assert abs(b._mesh_motion[1][1][1] - 1.0) < 1e-12
    for _ in range(200):
        sim.step(2e-5)
        b.step(2e-5)
    assert np.array_equal(sim.get_state()[0], b.get_state()[0])
    assert np.allclose(sim.meshes[1].points.numpy(),
                       b.meshes[1].points.numpy())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
