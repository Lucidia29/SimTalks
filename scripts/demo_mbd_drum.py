"""Demo B: MBD-driven drum tumbling particles — exercises the M0.2 coupling.

A square cross-section drum (box mesh) is driven by an MBD revolute + angle
driver at omega rad/s; gravity acts on a pile of particles inside. As the
drum spins, particles tumble and slosh — the contact kernel sees the moving
skin and the surface velocity from the MBD body pose (zero sim.py changes).

Outputs (out/):
  demo_drum_panels.png   — 4 time snapshots (front view) with rotated drum and particles
  demo_drum_curves.png   — particle mean height, max speed, contact count vs time
  demo_drum.gif          — animated front view
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from simtalks.particle.engine import DEMSolver
from simtalks.multibody import MBDSolver
from simtalks.coupling.particle_mbd import ParticleMbdCoupling


HALF = 0.12          # drum half-side (square cross-section, depth = 2 HALF)
RADIUS = 0.012
N_X, N_Y, N_Z = 8, 5, 3   # particle grid inside the drum
OMEGA = 4.0          # rad/s ≈ 38 rpm  (well below cataracting)


def make_drum_mesh(half=HALF):
    v = np.array([[sx*half, sy*half, sz*half]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                 dtype=np.float64)
    f = np.array([
        [0,1,3],[0,3,2],
        [4,6,7],[4,7,5],
        [0,4,5],[0,5,1],
        [2,3,7],[2,7,6],
        [0,2,6],[0,6,4],
        [1,5,7],[1,7,3],
    ], dtype=np.int32)
    return v, f


def seed_particles(half=HALF, radius=RADIUS):
    """Pack a regular grid of particles in the lower half of the drum."""
    margin = radius * 1.3
    xs = np.linspace(-half + margin, half - margin, N_X)
    zs = np.linspace(-half + margin, half - margin, N_Z)
    ys = np.linspace(-half + margin, -half + margin + 2*radius*(N_Y-1)*1.05, N_Y)
    x = np.array([[xi, yi, zi] for yi in ys for zi in zs for xi in xs])
    return x


def build_sim_and_mbd():
    verts, faces = make_drum_mesh()
    x0 = seed_particles()
    v0 = np.zeros_like(x0)
    sim = DEMSolver(
        n=len(x0), radius=RADIUS, mass=0.005,
        box_lo=(-1.0, -1.0, -1.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=2.0e3, cn=0.5, kt=571.0, ct=0.5, mu=0.4, mu_r=0.05,
        gravity=(0.0, -9.81, 0.0),
        meshes=[{"vertices": verts, "faces": faces,
                 "velocity": (0.0, 0.0, 0.0),
                 "omega":    (0.0, 0.0, 0.0),
                 "pivot":    (0.0, 0.0, 0.0)}],
        device="cpu")
    sim.set_state(x=x0, v=v0)

    mbd = MBDSolver(gravity=(0.0, -9.81, 0.0), device=sim.device)  # match sim
    drum = mbd.add_body(mass=1.0, inertia=np.diag([0.01]*3), x=(0,0,0))
    mbd.add_revolute(drum, MBDSolver.GROUND, point=(0,0,0), axis=(0,0,1))
    mbd.add_angle_driver(drum, MBDSolver.GROUND, point=(0,0,0),
                          axis=(0,0,1), omega=OMEGA)
    mbd.finalize()
    cpl = ParticleMbdCoupling(mbd)
    cpl.bind(sim, mesh_index=0, body=drum)
    sim.register_coupler(cpl)
    return sim, mbd, drum


def run_simulation():
    sim, mbd, drum = build_sim_and_mbd()
    dt = 5e-5
    T = 2.0                       # ~1.27 revolutions
    sample_every = 200            # 100 frames -> 10 ms per frame
    frames = []
    t_curve, ke_curve, h_curve, vmax_curve = [], [], [], []
    n_steps = int(T / dt)

    # initial settling pass (gravity, drum still) — physical, makes a nice pile
    for _ in range(2000):
        # temporarily disable drive: drum is static when angle driver omega=0
        # but here we just let the system settle with a small step
        sim.step(dt)

    for i in range(n_steps):
        sim.step(dt)
        if (i + 1) % sample_every == 0:
            xs, vs = sim.get_state()
            sp = np.linalg.norm(vs, axis=1)
            t_curve.append(sim.time)
            ke = 0.5 * 0.005 * (sp ** 2).sum()
            ke_curve.append(ke)
            h_curve.append(xs[:, 1].mean())
            vmax_curve.append(sp.max())
            st = mbd.get_state()
            qz, qw = st["q"][drum][2], st["q"][drum][3]
            theta = 2.0 * np.arctan2(qz, qw)
            frames.append({"t": sim.time, "x": xs.copy(), "v": vs.copy(),
                            "theta": theta})

    return frames, np.array(t_curve), np.array(ke_curve), np.array(h_curve), \
            np.array(vmax_curve)


def _draw_drum(ax, theta, half=HALF):
    c, s = np.cos(theta), np.sin(theta)
    corners = np.array([[-half,-half],[half,-half],[half,half],[-half,half]])
    rot = corners @ np.array([[c, s], [-s, c]])    # rotate by theta about origin
    ax.add_patch(Polygon(rot, fill=False, ec="black", lw=2.0))
    # axis marker (drawn as a short red line at the rotating top)
    top = np.array([[0.0, -half*0.85], [0.0, half*0.85]]) @ np.array([[c, s], [-s, c]])
    ax.plot(top[:, 0], top[:, 1], "-", color="red", lw=1.0, alpha=0.8)


def _draw_particles(ax, x, v, half=HALF):
    sp = np.linalg.norm(v, axis=1)
    sc = ax.scatter(x[:, 0], x[:, 1], s=70, c=sp, cmap="viridis",
                     vmin=0, vmax=1.2, edgecolors="black", linewidths=0.3)
    return sc


def render(frames, t, ke, h, vmax, outdir):
    os.makedirs(outdir, exist_ok=True)

    # ----- 4-panel snapshots -----
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4))
    fig.suptitle(f"MBD-driven drum @ {OMEGA:.1f} rad/s ({OMEGA*60/(2*np.pi):.0f} rpm), "
                  f"{len(frames[0]['x'])} particles tumbling under gravity",
                  fontsize=11)
    pick = [int(round(p * (len(frames) - 1))) for p in (0.05, 0.35, 0.65, 0.95)]
    last_sc = None
    for ax, idx in zip(axes, pick):
        f = frames[idx]
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlim(-HALF*1.5, HALF*1.5); ax.set_ylim(-HALF*1.5, HALF*1.5)
        _draw_drum(ax, f["theta"])
        last_sc = _draw_particles(ax, f["x"], f["v"])
        ax.set_title(f"t = {f['t']:.2f} s,  drum = {np.degrees(f['theta'])%360:.0f} deg")
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m] (gravity points -y)")
    cax = fig.add_axes([0.93, 0.18, 0.012, 0.65])
    cb = fig.colorbar(last_sc, cax=cax)
    cb.set_label("particle speed [m/s]", fontsize=9)
    plt.subplots_adjust(left=0.04, right=0.91, bottom=0.10, top=0.86, wspace=0.18)
    png_panels = os.path.join(outdir, "demo_drum_panels.png")
    fig.savefig(png_panels, dpi=130)
    plt.close(fig)

    # ----- diagnostic curves -----
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(t, h, "-", color="#1f77b4"); axes[0].grid(alpha=0.3)
    axes[0].set_xlabel("t [s]"); axes[0].set_ylabel("<y> [m]")
    axes[0].set_title("mean particle height (pile rises as drum entrains)")
    axes[1].plot(t, vmax, "-", color="#d62728"); axes[1].grid(alpha=0.3)
    axes[1].set_xlabel("t [s]"); axes[1].set_ylabel("max |v| [m/s]")
    axes[1].set_title("peak particle speed")
    axes[2].plot(t, ke, "-", color="#2ca02c"); axes[2].grid(alpha=0.3)
    axes[2].set_xlabel("t [s]"); axes[2].set_ylabel("KE [J]")
    axes[2].set_title("particle kinetic energy")
    plt.tight_layout()
    png_curves = os.path.join(outdir, "demo_drum_curves.png")
    fig.savefig(png_curves, dpi=130)
    plt.close(fig)

    # ----- animation -----
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlim(-HALF*1.5, HALF*1.5); ax.set_ylim(-HALF*1.5, HALF*1.5)
    drum_poly = Polygon(np.zeros((4, 2)), fill=False, ec="black", lw=2.0)
    ax.add_patch(drum_poly)
    axis_line, = ax.plot([], [], "-", color="red", lw=1.0, alpha=0.8)
    sc = ax.scatter(frames[0]["x"][:, 0], frames[0]["x"][:, 1],
                     s=70, c=np.linalg.norm(frames[0]["v"], axis=1),
                     cmap="viridis", vmin=0, vmax=1.2,
                     edgecolors="black", linewidths=0.3)
    title = ax.set_title("")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    def update(i):
        f = frames[i]
        c, s_ = np.cos(f["theta"]), np.sin(f["theta"])
        corners = np.array([[-HALF,-HALF],[HALF,-HALF],[HALF,HALF],[-HALF,HALF]])
        rot = corners @ np.array([[c, s_], [-s_, c]])
        drum_poly.set_xy(rot)
        top = np.array([[0.0, -HALF*0.85], [0.0, HALF*0.85]]) @ np.array([[c, s_], [-s_, c]])
        axis_line.set_data(top[:, 0], top[:, 1])
        sc.set_offsets(f["x"][:, :2])
        sc.set_array(np.linalg.norm(f["v"], axis=1))
        title.set_text(f"t = {f['t']:.2f} s   drum = {np.degrees(f['theta'])%360:6.1f} deg")
        return drum_poly, axis_line, sc, title

    anim = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=False)
    gif = os.path.join(outdir, "demo_drum.gif")
    anim.save(gif, writer=PillowWriter(fps=20))
    plt.close(fig)

    print(f"wrote {png_panels}")
    print(f"wrote {png_curves}")
    print(f"wrote {gif}")


if __name__ == "__main__":
    print("running drum simulation...")
    frames, t, ke, h, vmax = run_simulation()
    render(frames, t, ke, h, vmax,
           outdir=os.path.join(os.path.dirname(__file__), "..", "out"))
