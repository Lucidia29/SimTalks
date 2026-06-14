"""F3 spike: dynamic surface-velocity feedback (DEM⇄FEM).

A FEM block driven rigidly UP at velocity v (its top face = DEM mesh) hits a
stationary particle. Elastic limit: a massive wall moving at v elastically
hits a stationary particle -> particle leaves at ~2v.
  - F3 (dynamic=True): contact sees the surface velocity v  -> particle ~2v.
  - F2 (dynamic=False): surface velocity read as 0           -> particle << 2v.
Confirms the coupler's per-vertex velocity writeback drives the DEM contact.
Run:  python loop_fem/work/fem_f3_spike.py
"""
import numpy as np
import warp as wp

from simtalks.sim import DemSim
from simtalks.solid import FemSolid
from simtalks.coupling.particle_fem import FemCoupler

wp.init()
DEV = "cpu"

# reuse the column builder from the F1 self-check
exec(open(r"C:\_Projects\SimTalks\fem\loop_fem\work\fem_coupler_selfcheck.py")
     .read().split("def main")[0])


def restitution(beta, u=0.5, steps=6000, dt=2e-6):
    """Calibrate e: a particle moving DOWN at u onto a STATIONARY rigid mesh
    wall rebounds at e*u. Pure DEM (no FEM), same contact params."""
    nodes, elems, bottom, mesh, H, a = column(a=0.04, H=0.04, nz=4)
    R = 3e-3
    mass = 2500.0 * 4.0 / 3.0 * np.pi * R ** 3
    sim = DemSim(n=1, radius=R, mass=mass, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=beta, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0),
                 global_damping=0.0, meshes=[mesh], device=DEV)
    sim.x = wp.array(np.array([[0.0, 0.0, H + R + 2e-3]], np.float32),
                     dtype=wp.vec3, device=DEV)
    sim.v = wp.array(np.array([[0.0, 0.0, -u]], np.float32), dtype=wp.vec3, device=DEV)
    vz_up = 0.0
    for _ in range(steps):
        sim.step(dt)
        vz_up = max(vz_up, float(sim.v.numpy()[0, 2]))
    return vz_up / u


def run(dynamic, beta, v=0.5, steps=6000, dt=2e-6):
    nodes, elems, bottom, mesh, H, a = column(a=0.04, H=0.04, nz=4)
    fem = FemSolid(nodes, elems, E=5e6, nu=0.0, rho=2700.0, device=DEV)
    fem.set_driven_velocity(list(range(fem.n_node)), [0.0, 0.0, v])  # rigid wall up at v
    R = 3e-3
    mass = 2500.0 * 4.0 / 3.0 * np.pi * R ** 3
    sim = DemSim(n=1, radius=R, mass=mass, box_lo=(-1, -1, -1), box_hi=(1, 1, 1),
                 model='hertz', e_star=1e6, nu=0.3, beta=beta, mu=0.0,
                 open_faces=(False,) * 6, gravity=(0.0, 0.0, 0.0),
                 global_damping=0.0, meshes=[mesh], device=DEV)
    sim.x = wp.array(np.array([[0.0, 0.0, H + R + 3e-4]], np.float32),
                     dtype=wp.vec3, device=DEV)
    cpl = FemCoupler(fem, bidirectional=True, dynamic=dynamic)
    cpl.bind(sim, 0)
    sim.register_coupler(cpl)
    vz_max = 0.0
    for _ in range(steps):
        sim.step(dt)
        vz_max = max(vz_max, float(sim.v.numpy()[0, 2]))
    return vz_max


def main():
    v = 0.5
    # 1) elastic sanity (beta=0): moving wall -> ~2v (geometry; F2 and F3 both).
    f3_el = run(dynamic=True, beta=0.0, v=v)
    print(f"[弹性 sanity beta=0] F3 vz={f3_el:.4f} (≈2v={2*v:.2f}; 几何即给，F2/F3 同)")

    # 2) dissipative discriminator (beta>0): vmesh enters the damping term.
    beta = 0.5
    e = restitution(beta, u=v)
    f3 = run(dynamic=True, beta=beta, v=v)
    f2 = run(dynamic=False, beta=beta, v=v)
    print(f"[标定] beta={beta} -> 恢复系数 e≈{e:.3f}; 运动墙解析 (1+e)v={ (1+e)*v:.4f}")
    print(f"[F3 dynamic=True ] vz={f3:.4f}  rel vs (1+e)v = {abs(f3-(1+e)*v)/((1+e)*v):.3f}")
    print(f"[F2 dynamic=False] vz={f2:.4f}  (面速度读作 0 -> 阻尼项错)")
    print(f"[判别] |F3-F2|/v = {abs(f3-f2)/v:.3f}")

    ok = (1.7*v < f3_el < 2.1*v) \
         and (abs(f3 - (1+e)*v) / ((1+e)*v) < 0.10) \
         and (abs(f3 - f2) / v > 0.05)
    print("\n=== F3 spike ===")
    print(f"  弹性 sanity ~2v          {'PASS' if 1.7*v < f3_el < 2.1*v else 'FAIL'}")
    print(f"  F3 ≈ (1+e)v 运动墙解析   {'PASS' if abs(f3-(1+e)*v)/((1+e)*v) < 0.10 else 'FAIL'}")
    print(f"  F3 ≠ F2 (速度反馈生效)   {'PASS' if abs(f3-f2)/v > 0.05 else 'FAIL'}")
    print("ALL", "GREEN" if ok else "RED")


if __name__ == "__main__":
    main()
