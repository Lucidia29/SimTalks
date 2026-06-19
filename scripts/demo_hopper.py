"""End-to-end mesh demo: particles settle and discharge through the codex_003
hopper STL. Validates STL loading + complex (cone + orifice) mesh contact.
Renders initial and discharging states to docs/report_d4/.
"""

import math
import os

import numpy as np

from simtalks.particle.engine import DEMSolver
from simtalks.io.viz import dump_frame, snapshot
from simtalks.io.meshio import load_stl

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_d4")
os.makedirs(OUT, exist_ok=True)
MESH = os.path.join(os.path.dirname(__file__), "..", "assets", "meshes", "hopper.stl")

V, F = load_stl(MESH)
lo = V.min(0)
hi = V.max(0)
print(f"hopper bbox {lo} -> {hi}, {len(F)} faces")

R = 0.008
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
kn = 2e4
cn = 2.0 * 0.3 * math.sqrt(kn * MASS / 2.0)
dt = 0.1 * math.sqrt(MASS / kn)

# seed particles in the upper cylindrical region
rng = np.random.default_rng(3)
cx, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2])
top = hi[1]
pts = []
rad_fill = 0.10
y = top - 0.05
while len(pts) < 1500 and y > 0.5 * (lo[1] + hi[1]):
    for _ in range(120):
        rr = rad_fill * math.sqrt(rng.random())
        th = rng.uniform(0, 2 * math.pi)
        pts.append([cx + rr * math.cos(th), y, cz + rr * math.sin(th)])
    y -= 2.2 * R
x = np.array(pts[:1500]) + rng.uniform(-0.1 * R, 0.1 * R, (min(1500, len(pts)), 3))
n = len(x)

pad = 0.5
sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
             box_lo=(lo[0] - pad, lo[1] - 2.0, lo[2] - pad),
             box_hi=(hi[0] + pad, hi[1] + pad, hi[2] + pad),
             model="linear", kn=kn, cn=cn, ct=cn, mu=0.4, mu_r=0.1,
             mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
sim.set_state(x=x, v=np.zeros_like(x))
print(f"n={n}, dt={dt:.2e}")

dump_frame(os.path.join(OUT, "hopper_0.vtp"), *[sim.get_state()[0], R][:1],
           R, sim.get_state()[1])
y_mid = 0.5 * (lo[1] + hi[1])
for s in range(40000):
    sim.step(dt)
    if s % 8000 == 7999:
        xs, vs = sim.get_state()
        below = int((xs[:, 1] < lo[1]).sum())   # discharged below the orifice
        print(f"step {s+1}: discharged {below}/{n}, "
              f"max|v|={np.linalg.norm(vs, axis=1).max():.3f}")
        dump_frame(os.path.join(OUT, f"hopper_{(s+1)//8000}.vtp"), xs, R, vs)

snapshot(os.path.join(OUT, "hopper_0.vtp"),
         os.path.join(OUT, "hopper_initial.png"), point_size=6.0, cpos="xy")
snapshot(os.path.join(OUT, "hopper_5.vtp"),
         os.path.join(OUT, "hopper_discharge.png"), point_size=6.0, cpos="xy")
print("done")
