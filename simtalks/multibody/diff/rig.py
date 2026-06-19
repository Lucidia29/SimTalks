"""Terramechanics single-wheel rig (grouser wheel on a granular bed).

Lifted from the case-3 showcase into simtalks so it is a first-class,
importable rig — the differentiable terramechanics-calibration line
(mbd_diff) needs to drive it with *varying* contact parameters, and a
package cannot import a scripts/ module cleanly. scripts/showcase/wheel_rig.py
is now a thin re-export of this module (zero logic duplication); the showcase
behaviour is unchanged because every contact-parameter argument defaults to
the same SAND constant used before.

Soil-bin test rig, pure MBD assembly on top of merged M0 — zero core changes:

    GROUND --prismatic(x)-- carriage --prismatic(y)-- slider
                                                       --revolute(z) + angle
                                                         driver-- wheel

* carriage — horizontal velocity source. For the fixed-slip protocol it gets
  a soil-bin-scale mass (1e6 kg) and initial velocity v_x: soil forces (~10 N)
  perturb it by ~1e-6 m/s over a run, so the commanded slip holds while the
  drawbar force is *measured* from the feedback, not imposed.
* slider — free vertical DOF: sinkage settles where the bed carries the load.
* wheel — spun at constant omega by the angle driver.
  Slip i = 1 - v_x / (omega * R_eff), R_eff = lug-tip radius.

Every reported quantity flows through the M0.3 upstream coupling chain
(mw staging -> two-stage gather -> f_ext/t_ext -> mbd.step -> multipliers):
  drawbar pull DP = <f_ext[wheel] . x>     soil thrust on the wheel
  load check    W = <f_ext[wheel] . y>     vertical equilibrium
  motor torque  T = angle-driver multiplier
  sinkage       z = bed_top + R_lug - wheel-center y
The DEM box's solid walls are the bin — no container mesh, the wheel is the
only mesh (exactly the T0-M6-validated one-mesh/one-body pattern).
"""
import os
import hashlib

import numpy as np

from ...particle.engine import DEMSolver, MESH_PARTNER, WALLS_ALL
from .. import MBDSolver
from ...coupling.particle_mbd import ParticleMbdCoupling
from ...particle.generate import pack_box

GRAV = 9.81
RHO = 2600.0          # quartz-sand grain density

# numeric sand: linear contact, soft enough for dt ~ 1e-5 at r ~ 3 mm grains.
# The calibratable contact parameters (kn, mu, mu_r) live here; mbd_diff
# perturbs them by passing a modified `sand` dict to make_bed / build_rig.
SAND = dict(model="linear", kn=2.0e4, cn=1.0, kt=5.7e3, ct=0.5,
            mu=0.6, mu_r=0.15)


def particle_mass(r):
    return RHO * (4.0 / 3.0) * np.pi * float(r) ** 3


def grouser_wheel_mesh(radius, width, n_grousers=12, grouser_h=0.009,
                       grouser_frac=0.35, arc_seg=3, center=(0.0, 0.0, 0.0)):
    """Closed triangulated grouser wheel, axis along z, centered at `center`.

    Cross-section: base circle of `radius` with n_grousers radial lugs of
    height grouser_h spanning grouser_frac of each pitch. Single-valued
    r(theta) -> star-shaped, so the end caps fan from the axis. Returns
    (vertices float64 (2P+2, 3), faces int32 (4P, 3)); winding is irrelevant
    to the contact kernel (unsigned closest-point queries, see T0-M5 mesh).
    """
    pitch = 2.0 * np.pi / n_grousers
    prof = []                                   # CCW 2D cross-section
    for k in range(n_grousers):
        a0 = k * pitch
        a1 = a0 + (1.0 - grouser_frac) * pitch  # land ends / lug starts
        a2 = a0 + pitch                         # lug ends (next land root)
        for t in np.linspace(a0, a1, arc_seg, endpoint=False):
            prof.append((radius * np.cos(t), radius * np.sin(t)))
        prof.append((radius * np.cos(a1), radius * np.sin(a1)))   # lug root
        ro = radius + grouser_h
        for t in np.linspace(a1, a2, 3):                          # lug tip arc
            prof.append((ro * np.cos(t), ro * np.sin(t)))
        # the radial drop back to `radius` at a2 is the edge to the next
        # sector's first land point (same angle, smaller radius)
    p = len(prof)
    prof = np.asarray(prof)
    c = np.asarray(center, dtype=np.float64)
    half_w = 0.5 * width
    verts = np.empty((2 * p + 2, 3))
    verts[:p, 0] = prof[:, 0]
    verts[:p, 1] = prof[:, 1]
    verts[:p, 2] = -half_w
    verts[p:2 * p, 0] = prof[:, 0]
    verts[p:2 * p, 1] = prof[:, 1]
    verts[p:2 * p, 2] = half_w
    verts[2 * p] = (0.0, 0.0, -half_w)          # cap centers
    verts[2 * p + 1] = (0.0, 0.0, half_w)
    verts += c
    faces = []
    for i in range(p):
        j = (i + 1) % p
        faces.append((i, j, p + j))             # side wall
        faces.append((i, p + j, p + i))
        faces.append((2 * p, j, i))             # caps (fan from axis)
        faces.append((2 * p + 1, p + i, p + j))
    return verts, np.asarray(faces, dtype=np.int32)


def bed_surface_y(x, r, x_range, z_half, n_bins=24):
    """Median over x-bins of the per-bin highest particle top, restricted to
    the central track |z| < z_half — robust bed-surface height."""
    sel = (np.abs(x[:, 2]) < z_half) & \
          (x[:, 0] > x_range[0]) & (x[:, 0] < x_range[1])
    xs = x[sel]
    bins = np.linspace(x_range[0], x_range[1], n_bins + 1)
    tops = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (xs[:, 0] >= b0) & (xs[:, 0] < b1)
        if m.any():
            tops.append(xs[m, 1].max() + r)
    return float(np.median(tops))


def make_bed(box_lo, box_hi, bed_top, r_p, *, sand=SAND, phi=0.58, seed=0,
             device="cpu", dt=1.2e-5, settle_time=0.35, cache_dir=None,
             verbose=False):
    """Granular bed: near-RCP pack of [box_lo, bed_top] (radius-growth packer)
    then a gravity settle inside the solid-wall sim box. Returns
    (positions (n, 3), radius): in a small bin the packer can jam slightly
    below the target radius (wall effects) — the bed MUST then be simulated
    at the radius it actually reached, or the residual overlaps explode."""
    lo = np.asarray(box_lo, dtype=float)
    hi = np.asarray(box_hi, dtype=float)
    vol = (hi[0] - lo[0]) * (bed_top - lo[1]) * (hi[2] - lo[2])
    n = int(round(phi * vol / ((4.0 / 3.0) * np.pi * r_p ** 3)))
    key = None
    if cache_dir:
        sig = repr((tuple(lo), tuple(hi), bed_top, r_p, phi, seed, dt,
                    settle_time, sorted(sand.items())))
        key = os.path.join(cache_dir, "bed_" +
                           hashlib.sha1(sig.encode()).hexdigest()[:12] + ".npz")
        if os.path.exists(key):
            d = np.load(key)
            return d["x"], float(d["r"])
    if verbose:
        print(f"  packing {n} grains r={r_p * 1e3:.1f} mm ...")
    x, r = pack_box(n, tuple(lo), (hi[0], bed_top, hi[2]),
                    target_radius=r_p, target_phi=0.635, seed=seed,
                    device=device)
    r = float(r)
    # the soil bin: solid walls (the box default is open/outflow — particles
    # would simply be deleted at the faces) + a real damping RATE in 1/s
    # (v *= 1 - rate*dt) to bleed the pack's release pop during the settle
    sim = DEMSolver(n=n, radius=r, mass=particle_mass(r),
                 box_lo=tuple(lo), box_hi=tuple(hi), **sand,
                 open_faces=WALLS_ALL,
                 global_damping=25.0, gravity=(0.0, -GRAV, 0.0),
                 device=device)
    sim.set_state(x=np.asarray(x, dtype=np.float64), v=np.zeros((n, 3)))
    for _ in range(int(settle_time / dt)):
        sim.step(dt)
    xs, _ = sim.get_state()
    if key:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(key, x=xs, r=r)
    return xs, r


def build_rig(bed_x, r_p, *, box_lo, box_hi, bed_top, wheel_x0, sand=SAND,
              wheel_radius=0.050, wheel_width=0.040, n_grousers=12,
              grouser_h=0.009, wheel_mass=0.5, slider_mass=1.5,
              carriage_mass=1.0e6, v_x=0.0, omega=0.0, gap=None,
              device="cpu", k_slots=16):
    """Assemble sim + MBD rig. `omega` is the signed spin about +z (negative
    for forward +x travel); `v_x` is the carriage speed (the whole rig starts
    at v_x so the prismatic chain begins violation-free). `sand` carries the
    (calibratable) contact parameters."""
    n = len(bed_x)
    r_lug = wheel_radius + grouser_h
    if gap is None:
        gap = 0.6 * r_p
    pos = np.array([wheel_x0, bed_top + r_lug + gap, 0.0])
    verts, faces = grouser_wheel_mesh(wheel_radius, wheel_width, n_grousers,
                                      grouser_h, center=pos)
    sim = DEMSolver(n=n, radius=r_p, mass=particle_mass(r_p),
                 box_lo=tuple(box_lo), box_hi=tuple(box_hi), **sand,
                 open_faces=WALLS_ALL,
                 gravity=(0.0, -GRAV, 0.0), k_slots=k_slots,
                 meshes=[{"vertices": verts, "faces": faces,
                          "velocity": (0.0, 0.0, 0.0),
                          "omega": (0.0, 0.0, 0.0),
                          "pivot": (0.0, 0.0, 0.0)}],
                 device=device)
    sim.set_state(x=bed_x, v=np.zeros_like(bed_x))

    mbd = MBDSolver(gravity=(0.0, -GRAV, 0.0), device=sim.device)
    iz = 0.5 * wheel_mass * r_lug ** 2
    it = wheel_mass * (3.0 * wheel_radius ** 2 + wheel_width ** 2) / 12.0
    v0 = (v_x, 0.0, 0.0)
    carriage = mbd.add_body(mass=carriage_mass,
                            inertia=np.diag([carriage_mass * 1e-2] * 3),
                            x=pos, v=v0)
    slider = mbd.add_body(mass=slider_mass, inertia=np.diag([1e-3] * 3),
                          x=pos, v=v0)
    wheel = mbd.add_body(mass=wheel_mass, inertia=np.diag([it, it, iz]),
                         x=pos, v=v0, w=(0.0, 0.0, omega))
    mbd.add_prismatic(carriage, MBDSolver.GROUND, point=pos, axis=(1, 0, 0))
    mbd.add_prismatic(slider, carriage, point=pos, axis=(0, 1, 0))
    mbd.add_revolute(wheel, slider, point=pos, axis=(0, 0, 1))
    jd = mbd.add_angle_driver(wheel, slider, point=pos, axis=(0, 0, 1),
                              omega=omega)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim, mesh_index=0, body=wheel)
    sim.register_coupler(cpl)
    return dict(sim=sim, mbd=mbd, carriage=carriage, slider=slider,
                wheel=wheel, jd=jd, r_lug=r_lug, bed_top=bed_top,
                wheel_radius=wheel_radius, grouser_h=grouser_h, gap=gap)


def capture_frame(rig):
    """Particle positions + per-particle wheel-contact force magnitude
    (summed |mw_force| over the wheel's slots) + wheel pose, for rendering."""
    sim, mbd = rig["sim"], rig["mbd"]
    xs, vs = sim.get_state()
    ids = sim.ids.numpy()
    mwf = sim.mw_force.numpy()
    on_wheel = ids == MESH_PARTNER          # wheel is mesh 0 -> partner -100
    cf = (np.linalg.norm(mwf, axis=2) * on_wheel).sum(axis=1)
    st = mbd.get_state()
    qz, qw = st["q"][rig["wheel"]][2], st["q"][rig["wheel"]][3]
    return dict(t=sim.time, x=xs, cf=cf, wx=st["x"][rig["wheel"]].copy(),
                theta=2.0 * np.arctan2(qz, qw))


def run_rig(rig, dt, n_steps, sample_every=500, frame_every=0):
    """Step the coupled system, sampling the fed-back wrench/multiplier and
    rig kinematics every `sample_every` steps (host readbacks stay out of the
    inner loop). Returns (records dict of np arrays, frames list)."""
    sim, mbd = rig["sim"], rig["mbd"]
    rec = {k: [] for k in ("t", "fx", "fy", "tau", "tz", "y_w", "x_w",
                           "vx_w", "vx_c", "wz")}
    frames = []
    for s in range(n_steps):
        sim.step(dt)
        if (s + 1) % sample_every == 0:
            f = mbd.f_ext.numpy()[rig["wheel"]]
            tz = mbd.t_ext.numpy()[rig["wheel"]][2]
            st = mbd.get_state()
            rec["t"].append(sim.time)
            rec["fx"].append(f[0])
            rec["fy"].append(f[1])
            rec["tau"].append(mbd.joint_multipliers(rig["jd"])[0])
            rec["tz"].append(tz)
            rec["y_w"].append(st["x"][rig["wheel"]][1])
            rec["x_w"].append(st["x"][rig["wheel"]][0])
            rec["vx_w"].append(st["v"][rig["wheel"]][0])
            rec["vx_c"].append(st["v"][rig["carriage"]][0])
            rec["wz"].append(st["w"][rig["wheel"]][2])
        if frame_every and (s + 1) % frame_every == 0:
            frames.append(capture_frame(rig))
    return {k: np.asarray(v) for k, v in rec.items()}, frames


def lug_sinkage(rig, y_wheel):
    """Lug-tip depth below the undisturbed bed surface (positive = bitten)."""
    return rig["bed_top"] - (np.asarray(y_wheel) - rig["r_lug"])
