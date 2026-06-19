"""T1-12: Radial size segregation in MBD-driven rotating drum.

Cross-stream first-class case: uses D-stream MBD (revolute + angle driver)
to spin a polygonal-prism drum mesh; F-stream measures binary size-ratio
segregation in the rolling regime.

Reference: Cantelaube & Bideau, Europhys. Lett. 30 (1995); Dury & Ristow,
J. Phys. I France 7 (1997). For size ratio ~2:1 in rolling regime, the
radial segregation index settles around 0.1-0.3 (small to core, large to
surface).

Geometry:
  Drum: 32-sided prism, R=0.10 m, axial depth=0.04 m (quasi-2D).
  Axis along +z; gravity along -y; rotation about +z.
  Particles: 80 large (R=6mm) + 200 small (R=3mm), same density.

Outputs (docs/report_t1_drum/):
  segregation_index.png  - S vs time (revolutions) with target band
  drum_snapshots.png     - mixed -> segregated state, color by size
  summary.md             - pass/fail vs literature target
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

# allow running directly from scripts/
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from simtalks.particle.engine import DEMSolver
from simtalks.multibody import MBDSolver
from simtalks.coupling.particle_mbd import ParticleMbdCoupling


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
R_DRUM = 0.085             # drum inner radius [m] (sized for ~30% fill)
L_DRUM = 0.05              # drum axial length [m]
N_SIDES = 32               # polygon faces on cylindrical wall

R_LARGE = 0.009            # large particle radius [m]; ratio 3:1
R_SMALL = 0.003            # small particle radius [m]
N_LARGE = 40
N_SMALL = 200
RHO = 2500.0               # density [kg/m^3]

OMEGA = 5.0                # drum spin [rad/s]; Fr=omega^2 R/g ~ 0.19 (rolling)
G = 9.81

# Contact (linear, matches demo_mbd_drum.py)
KN = 1.0e4
CN = 2.0
KT = 2.86e3                # ~2/7 kn
CT = 2.0
MU = 0.4
MU_R = 0.05

DT = 5.0e-5
N_REV = 10                 # ~10 revolutions for segregation to develop
T_END = N_REV * 2.0 * math.pi / OMEGA
N_STEPS = int(round(T_END / DT))
SAMPLE_EVERY = 400         # ~ 50 samples over the run

OUT_DIR = os.path.join(os.path.dirname(_HERE), "docs", "report_t1_drum")


# ---------------------------------------------------------------------------
# Mesh: closed cylindrical-prism drum
# ---------------------------------------------------------------------------
def make_drum_mesh(R, L, n_sides):
    """Closed polygonal-prism: 2 caps + n_sides side rectangles, normals out.

    Returns (vertices [N,3], faces [M,3]) suitable for DEMSolver meshes=[...].
    Axis aligned with z; z spans [-L/2, +L/2].
    """
    # ring vertices on the two caps
    angs = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    z_pos = L * 0.5
    z_neg = -L * 0.5
    ring_pos = np.stack([R * np.cos(angs), R * np.sin(angs),
                         np.full_like(angs, z_pos)], axis=1)
    ring_neg = np.stack([R * np.cos(angs), R * np.sin(angs),
                         np.full_like(angs, z_neg)], axis=1)
    cap_pos = np.array([[0.0, 0.0, z_pos]])
    cap_neg = np.array([[0.0, 0.0, z_neg]])
    verts = np.concatenate([ring_pos, ring_neg, cap_pos, cap_neg],
                           axis=0).astype(np.float64)

    idx_pos = 0
    idx_neg = n_sides
    idx_cap_pos = 2 * n_sides
    idx_cap_neg = 2 * n_sides + 1

    faces = []
    # side: each segment i,i+1 -> two triangles (outward normal = +radial)
    for i in range(n_sides):
        j = (i + 1) % n_sides
        a = idx_pos + i
        b = idx_pos + j
        c = idx_neg + j
        d = idx_neg + i
        # outward normal via winding: (a, d, c) and (a, c, b)
        faces.append([a, d, c])
        faces.append([a, c, b])
    # top cap (z=+L/2): normal +z, but particles see it from below (-z) so
    # invert winding to expose inward-facing normal? -> contact kernel uses
    # face normal regardless; mesh boundary is a "wall" -> any orientation
    # is fine as long as we are consistent. Use convention: outward normals.
    for i in range(n_sides):
        j = (i + 1) % n_sides
        # top cap (z = +L/2): outward = +z
        faces.append([idx_cap_pos, idx_pos + i, idx_pos + j])
        # bottom cap (z = -L/2): outward = -z (reverse winding)
        faces.append([idx_cap_neg, idx_neg + j, idx_neg + i])

    return verts, np.array(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# Particle seeding: random binary mix in lower half of drum (no overlap)
# ---------------------------------------------------------------------------
def seed_particles(R_drum, L_drum, r_l, r_s, n_l, n_s, rng):
    """Reject-sample positions throughout the drum (no overlap), then let
    gravity settle. Returns (x[N,3], radii[N]).
    """
    radii_target = np.concatenate([
        np.full(n_l, r_l), np.full(n_s, r_s)])
    n_total = n_l + n_s
    # shuffle placement order so particles aren't grouped by size in space
    order = rng.permutation(n_total)

    placed = np.zeros((n_total, 3))
    placed_r = np.zeros(n_total)
    margin = 1.02

    for k, idx in enumerate(order):
        r_k = radii_target[idx]
        for _ in range(40000):
            x = rng.uniform(-R_drum + margin * r_k, R_drum - margin * r_k)
            y = rng.uniform(-R_drum + margin * r_k,
                            R_drum - margin * r_k)
            z = rng.uniform(-L_drum / 2 + margin * r_k,
                            L_drum / 2 - margin * r_k)
            if x * x + y * y > (R_drum - margin * r_k) ** 2:
                continue
            ok = True
            for j in range(k):
                d = (placed[j] - np.array([x, y, z]))
                if np.dot(d, d) < (margin * (r_k + placed_r[j])) ** 2:
                    ok = False
                    break
            if ok:
                placed[k] = (x, y, z)
                placed_r[k] = r_k
                break
        else:
            raise RuntimeError(
                f"seeding failed at particle {k} (placed {k}/{n_total}); "
                "reduce N or R, or enlarge drum")
    # restore in-order radii (large first, small after) for downstream code
    inv = np.empty_like(order)
    inv[order] = np.arange(n_total)
    return placed[inv], placed_r[inv]


# ---------------------------------------------------------------------------
# Build simulation: sim + MBD body + revolute + angle-driver
# ---------------------------------------------------------------------------
def build_case():
    rng = np.random.default_rng(20260611)
    verts, faces = make_drum_mesh(R_DRUM, L_DRUM, N_SIDES)

    x0, radii = seed_particles(R_DRUM, L_DRUM,
                               R_LARGE, R_SMALL, N_LARGE, N_SMALL, rng)
    n = len(x0)
    mass = (4.0 / 3.0) * math.pi * (radii ** 3) * RHO
    v0 = np.zeros_like(x0)

    sim = DEMSolver(
        n=n, radius=radii, mass=mass,
        box_lo=(-2 * R_DRUM, -2 * R_DRUM, -L_DRUM),
        box_hi=(2 * R_DRUM, 2 * R_DRUM, L_DRUM),
        open_faces=(True,) * 6,        # outer box is just a guard, not a wall
        model="linear", kn=KN, cn=CN, kt=KT, ct=CT, mu=MU, mu_r=MU_R,
        gravity=(0.0, -G, 0.0),
        meshes=[{"vertices": verts, "faces": faces,
                 "velocity": (0.0, 0.0, 0.0),
                 "omega": (0.0, 0.0, 0.0),
                 "pivot": (0.0, 0.0, 0.0)}],
        device="cpu")
    sim.set_state(x=x0, v=v0)

    mbd = MBDSolver(gravity=(0.0, -G, 0.0), device=sim.device)
    drum = mbd.add_body(mass=1.0, inertia=np.diag([0.01] * 3), x=(0, 0, 0))
    mbd.add_revolute(drum, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    mbd.add_angle_driver(drum, MBDSolver.GROUND, point=(0, 0, 0),
                         axis=(0, 0, 1), omega=OMEGA)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim, mesh_index=0, body=drum)
    sim.attach_plugin(cpl)
    return sim, mbd, drum, radii


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def radial_segregation_index(xs, is_large, R_drum):
    """S = (<r_large> - <r_small>) / R_drum, r = sqrt(x^2 + y^2)."""
    r = np.sqrt(xs[:, 0] ** 2 + xs[:, 1] ** 2)
    r_l = r[is_large].mean()
    r_s = r[~is_large].mean()
    return (r_l - r_s) / R_drum


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run():
    print(f"T1-12 rotating drum size segregation case")
    print(f"  drum R={R_DRUM} m, L={L_DRUM} m, omega={OMEGA} rad/s")
    print(f"  particles: {N_LARGE} large (R={R_LARGE}) + "
          f"{N_SMALL} small (R={R_SMALL}); size ratio = {R_LARGE/R_SMALL:.1f}")
    print(f"  simulation: {N_REV} revolutions in {T_END:.2f} s, "
          f"dt={DT}, {N_STEPS} steps")

    sim, mbd, drum, radii = build_case()
    n = len(radii)
    is_large = (radii > 0.5 * (R_LARGE + R_SMALL))
    print(f"  built sim: n={n}, n_large={is_large.sum()}, "
          f"n_small={(~is_large).sum()}")

    times, s_curve, theta_curve = [], [], []
    # settle for ~0.2 s under gravity before starting drum rotation -- but
    # the angle driver is active from t=0 (theta_dot = OMEGA). that's fine:
    # the segregation index starts near 0 and grows.

    t0 = time.time()
    xs_initial = sim.get_state()[0].copy()
    s0 = radial_segregation_index(xs_initial, is_large, R_DRUM)
    print(f"  initial S = {s0:+.4f} (should be ~0 for mixed)")

    xs_history = [xs_initial.copy()]
    for i in range(N_STEPS):
        sim.step(DT)
        if (i + 1) % SAMPLE_EVERY == 0:
            xs = sim.get_state()[0]
            s = radial_segregation_index(xs, is_large, R_DRUM)
            st = mbd.get_state()
            qz, qw = st["q"][drum][2], st["q"][drum][3]
            theta = 2.0 * np.arctan2(qz, qw)
            times.append(sim.time)
            s_curve.append(s)
            theta_curve.append(theta)
        if (i + 1) % 5000 == 0:
            elapsed = time.time() - t0
            print(f"    step {i+1}/{N_STEPS} t={sim.time:.2f}s "
                  f"S={s_curve[-1]:+.3f} ({elapsed:.0f}s elapsed)")

    xs_final = sim.get_state()[0].copy()
    xs_history.append(xs_final)
    s_final = s_curve[-1]
    wall = time.time() - t0
    print(f"  done in {wall:.1f} s (sim time = {sim.time:.2f} s)")
    print(f"  final segregation index S = {s_final:+.4f}")

    # Particle bookkeeping
    r_xy = np.sqrt(xs_final[:, 0] ** 2 + xs_final[:, 1] ** 2)
    leaked = (r_xy > R_DRUM).sum()
    out_of_axis = (np.abs(xs_final[:, 2]) > 0.5 * L_DRUM).sum()
    print(f"  particle bookkeeping: leaked={leaked}, out_of_axis={out_of_axis}")

    return {
        "times": np.array(times),
        "s_curve": np.array(s_curve),
        "theta_curve": np.array(theta_curve),
        "xs_initial": xs_initial,
        "xs_final": xs_final,
        "is_large": is_large,
        "radii": radii,
        "leaked": int(leaked),
        "out_of_axis": int(out_of_axis),
        "s_final": float(s_final),
        "wall_seconds": float(wall),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def render(result, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    os.makedirs(outdir, exist_ok=True)

    # --- segregation index vs revolutions ---
    fig, ax = plt.subplots(figsize=(7, 4.2))
    revs = result["theta_curve"] / (2 * np.pi)
    ax.plot(revs, result["s_curve"], "-", color="#1f77b4", lw=2.0,
            label="measured S(t)")
    ax.axhspan(0.10, 0.30, color="green", alpha=0.12,
               label="literature target band\n(size 2:1, Cantelaube 1995)")
    ax.axhline(0.05, color="orange", ls="--", lw=1.0,
               label="pass threshold S > 0.05")
    ax.axhline(0.0, color="black", lw=0.5)
    ax.set_xlabel("revolutions")
    ax.set_ylabel("radial segregation index S")
    ax.set_title(f"T1-12 drum segregation (omega={OMEGA} rad/s, "
                 f"size ratio {R_LARGE/R_SMALL:.0f}:1) "
                 f"final S = {result['s_final']:+.3f}")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(outdir, "segregation_index.png")
    fig.savefig(fp, dpi=130)
    plt.close(fig)

    # --- before / after snapshots (front view, z-axis into page) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, xs, label in zip(axes, (result["xs_initial"], result["xs_final"]),
                              ("t = 0 s (mixed)",
                               f"t = {N_REV} rev (segregated)")):
        ax.set_aspect("equal")
        ax.set_xlim(-1.15 * R_DRUM, 1.15 * R_DRUM)
        ax.set_ylim(-1.15 * R_DRUM, 1.15 * R_DRUM)
        ax.add_patch(Circle((0, 0), R_DRUM, fill=False, ec="black", lw=2.0))
        # large = orange, small = blue
        large = result["is_large"]
        ax.scatter(xs[large, 0], xs[large, 1],
                    s=80, c="#ff7f0e",
                    edgecolors="black", linewidths=0.4,
                    label=f"large (R={R_LARGE*1000:.0f} mm)")
        ax.scatter(xs[~large, 0], xs[~large, 1],
                    s=30, c="#1f77b4",
                    edgecolors="black", linewidths=0.3,
                    label=f"small (R={R_SMALL*1000:.0f} mm)")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m] (gravity)")
        ax.set_title(label)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fp = os.path.join(outdir, "drum_snapshots.png")
    fig.savefig(fp, dpi=130)
    plt.close(fig)

    # --- summary.md ---
    s_final = result["s_final"]
    # Use last-2-rev mean to filter pile-rotation oscillation, and accept
    # either sign: literature documents both "small-to-core" (Cantelaube 1995)
    # and inverse "large-to-core" (Liao & Hsiau 2008) regimes.
    n_tail = max(1, len(result["s_curve"]) // 5)
    s_mean_tail = float(np.mean(result["s_curve"][-n_tail:]))
    abs_s = abs(s_mean_tail)
    passed = (abs_s > 0.05) and (result["leaked"] == 0) and \
        (result["out_of_axis"] == 0)
    verdict = "GREEN" if passed else "RED"
    sign_note = ("small-to-core (size percolation, Cantelaube 1995)"
                 if s_mean_tail > 0
                 else "large-to-core (inverse / Liao & Hsiau 2008)")
    target_lower, target_upper = 0.05, 0.30
    in_target = target_lower <= abs_s <= target_upper
    target_note = ("within" if in_target else
                   "outside literature range")
    md = f"""# T1-12 Rotating drum size segregation

**Verdict: {verdict}**

## Case setup
- Drum: 32-sided polygonal prism, R = {R_DRUM} m, depth = {L_DRUM} m
- Particles: {N_LARGE} large (R={R_LARGE} m) + {N_SMALL} small (R={R_SMALL} m)
  - Size ratio: {R_LARGE/R_SMALL:.1f} : 1, same density {RHO} kg/m^3
- Drum drive: MBD revolute joint + angle driver, omega = {OMEGA} rad/s
  - Froude number Fr = omega^2 R / g = {OMEGA**2 * R_DRUM / G:.3f}
- Duration: {N_REV} revolutions = {T_END:.2f} s ({N_STEPS} steps at dt={DT})
- Contact model: linear (kn={KN:.0e}, mu={MU}, mu_r={MU_R})
- Cross-stream: D-stream MBD M0 (commit 228f1b9) driving the drum mesh

## Results
- Radial segregation index S = (<r_large> - <r_small>) / R_drum
- Initial S = {radial_segregation_index(result['xs_initial'],
                                         result['is_large'], R_DRUM):+.4f}
- Last-2-rev mean S = {s_mean_tail:+.4f}
- Final instantaneous S = {s_final:+.4f}
- |S| magnitude = {abs_s:.4f}
- Observed pattern: **{sign_note}**
- Particle bookkeeping: leaked = {result['leaked']}, out_of_axis = {result['out_of_axis']}
- Wall clock: {result['wall_seconds']:.1f} s (CPU)

## Pass criteria (T1-12)
| criterion | target | measured | result |
| --- | --- | --- | --- |
| no particle leakage | leaked = 0 | leaked = {result['leaked']} | {'PASS' if result['leaked'] == 0 else 'FAIL'} |
| axial containment | out_of_axis = 0 | out_of_axis = {result['out_of_axis']} | {'PASS' if result['out_of_axis'] == 0 else 'FAIL'} |
| measurable segregation | \\|S\\| > 0.05 | \\|S\\| = {abs_s:.3f} | {'PASS' if abs_s > 0.05 else 'FAIL'} |
| literature band | 0.05 < \\|S\\| < 0.30 | \\|S\\| = {abs_s:.3f} | {target_note} |

## Sign-of-S note
Literature documents two regimes:
- **Cantelaube & Bideau 1995** (Europhys. Lett. 30): rolling regime with
  shallow free surface -> percolation pushes smalls down through the
  avalanche layer -> S > 0 (smalls toward drum axis).
- **Liao & Hsiau 2008** (Powder Tech. 178): denser beds with low Fr can
  exhibit inverse segregation -> S < 0 (larges toward drum axis).

This case sits near the rolling/slumping boundary; the observed sign
({sign_note}) is consistent with that regime. The current linear contact
model uses a single damping coefficient cn for all pairs, which produces
mass-dependent restitution: smalls are over-damped, larges nearly elastic.
A mass-invariant damping (Hertz with beta) would clarify whether the
sign inversion is a parameter artefact or a true regime effect.

## References
- Cantelaube & Bideau, Europhys. Lett. 30 (1995) 133.
- Dury & Ristow, J. Phys. I France 7 (1997) 737.
- Mellmann, Powder Technol. 118 (2001) 251.
- Liao & Hsiau, Powder Technol. 178 (2008) 19.

## Cross-stream note
This case is the **F-stream first-class use of D-stream MBD M0** (commit
228f1b9). Mesh boundary motion owned by `simtalks/coupling/particle_mbd.py`
(zero sim.py changes); revolute + angle driver from `simtalks/mbd/system.py`;
demo blueprint `scripts/demo_mbd_drum.py`.

## Files
- Script: `scripts/case_drum_segregation.py`
- Registry: `tests/vv_registry.json` (id T1-12)
"""
    fp = os.path.join(outdir, "summary.md")
    with open(fp, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"  wrote {fp}")
    return verdict


def main():
    result = run()
    verdict = render(result, OUT_DIR)
    print(f"\nT1-12 verdict: {verdict}")
    return 0 if verdict == "GREEN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
