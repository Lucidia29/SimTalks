"""Friction demo: a particle column collapses onto the floor and forms a heap.

With sliding + rolling friction the material comes to rest as a pile instead
of spreading into a monolayer — the qualitative signature that the D1 friction
physics works at system level (quantitative AoR validation is T1-1).
Renders initial and final states to docs/report_d1/.
"""

import math
import os

import numpy as np

from simtalks.particle.engine import DEMSolver
from simtalks.io.viz import dump_frame, snapshot

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_d1")
os.makedirs(OUT, exist_ok=True)

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO

# jittered grid column above the floor center
nx, ny, nz = 10, 26, 10
spacing = 2.1 * R
rng = np.random.default_rng(7)
pts = []
for ix in range(nx):
    for iy in range(ny):
        for iz in range(nz):
            pts.append([0.3 + (ix - nx / 2) * spacing,
                        R + 0.002 + iy * spacing,
                        0.3 + (iz - nz / 2) * spacing])
x = np.array(pts) + rng.uniform(-0.15 * R, 0.15 * R, (len(pts), 3))
n = len(x)

kn = 5e3
cn = 2.0 * 0.3 * math.sqrt(kn * MASS / 2.0)
sim = DEMSolver(open_faces=(False,) * 6, n=n, radius=R, mass=MASS,
             box_lo=(0.0, 0.0, 0.0), box_hi=(0.6, 0.6, 0.6),
             model="linear", kn=kn, cn=cn, ct=cn, mu=0.5, mu_r=0.15,
             gravity=(0.0, -9.81, 0.0))
sim.set_state(x=x, v=np.zeros_like(x))

dt = 0.1 * math.sqrt(MASS / kn)
steps = 24000   # ~1.2 s physical
xs, vs = sim.get_state()
dump_frame(os.path.join(OUT, "heap_initial.vtp"), xs, R, vs)

for s in range(steps):
    sim.step(dt)
sim.synchronize()

xs, vs = sim.get_state()
dump_frame(os.path.join(OUT, "heap_final.vtp"), xs, R, vs)
print(f"n={n}, steps={steps}, final max height={xs[:,1].max():.4f} m, "
      f"max |v|={np.linalg.norm(vs,axis=1).max():.4f} m/s")

snapshot(os.path.join(OUT, "heap_initial.vtp"),
         os.path.join(OUT, "heap_initial.png"), point_size=9.0)
snapshot(os.path.join(OUT, "heap_final.vtp"),
         os.path.join(OUT, "heap_final.png"), point_size=9.0)
