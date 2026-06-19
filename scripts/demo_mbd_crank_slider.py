"""Demo A: slider-crank mechanism — MBD with closed loop + driver, vs analytic.

Outputs (out/):
  demo_crank_slider.gif      — mechanism animation (1 full revolution)
  demo_crank_slider.png      — multi-panel: snapshot + x(t)/v(t)/a(t) vs analytic + |phi|
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from simtalks.multibody import MBDSolver
from scripts.mbd_ref import slider_crank_kinematics


def _rod_inertia(m, length, u, r_axial=0.01):
    u = np.asarray(u, dtype=float)
    i_tr = m * length * length / 12.0
    i_ax = 0.5 * m * r_axial * r_axial
    return i_tr * (np.eye(3) - np.outer(u, u)) + i_ax * np.outer(u, u)


def run_simulation():
    r, l = 0.3, 1.0
    omega = 2.0 * np.pi             # 1 rev/s
    ex = np.array([1.0, 0.0, 0.0])
    a_pt = np.array([r, 0.0, 0.0])
    b_pt = np.array([r + l, 0.0, 0.0])

    s = MBDSolver(gravity=(0.0, 0.0, 0.0))
    crank = s.add_body(mass=1.0, inertia=_rod_inertia(1.0, r, ex), x=a_pt / 2.0)
    rod = s.add_body(mass=1.0, inertia=_rod_inertia(1.0, l, ex), x=(a_pt + b_pt) / 2.0)
    slider = s.add_body(mass=1.0, inertia=np.diag([1e-3] * 3), x=b_pt)
    s.add_revolute(crank, MBDSolver.GROUND, point=(0, 0, 0), axis=(0, 0, 1))
    s.add_revolute(rod, crank, point=a_pt, axis=(0, 0, 1))
    s.add_revolute(slider, rod, point=b_pt, axis=(0, 0, 1))
    s.add_prismatic(slider, MBDSolver.GROUND, point=b_pt, axis=(1, 0, 0))
    s.add_angle_driver(crank, MBDSolver.GROUND, point=(0, 0, 0),
                       axis=(0, 0, 1), omega=omega)
    s.finalize()

    dt = 1e-4
    T = 1.0                          # one full revolution
    sample = 50                      # every 5 ms -> 200 frames
    frames = []
    for i in range(int(T / dt)):
        s.step(dt)
        if (i + 1) % sample == 0:
            st = s.get_state()
            frames.append({
                "t": s.time,
                "crank_com": st["x"][crank].copy(),
                "rod_com": st["x"][rod].copy(),
                "slider": st["x"][slider].copy(),
                "phi": s.constraint_violation(),
            })
    return r, l, omega, frames


def render(r, l, omega, frames, outdir):
    os.makedirs(outdir, exist_ok=True)
    ts = np.array([f["t"] for f in frames])
    xs_sim = np.array([f["slider"][0] for f in frames])
    crank_coms = np.array([f["crank_com"] for f in frames])
    rod_coms = np.array([f["rod_com"] for f in frames])
    sliders = np.array([f["slider"] for f in frames])
    phis = np.array([f["phi"] for f in frames])

    # analytic ref
    ref = slider_crank_kinematics(r, l, omega, 0.0, ts)
    xs_ana = ref["x"]
    vs_ana = ref["v"]
    as_ana = ref["a"]

    # numerical v/a via central differences (display only)
    vs_sim = np.gradient(xs_sim, ts)
    as_sim = np.gradient(vs_sim, ts)

    # ----- animation -----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title("Slider-crank: MBD solver (color) vs analytic ghost (gray)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")

    ground = ax.plot([-0.05, 0.05], [0, 0], "k-", lw=2)[0]
    ax.plot(0, 0, "ko", markersize=6, zorder=5)
    rail = ax.plot([0.4, 1.5], [0, 0], "k-", lw=0.8, alpha=0.5)[0]

    crank_line, = ax.plot([], [], "-", lw=3, color="#1f77b4")
    rod_line, = ax.plot([], [], "-", lw=2.5, color="#d62728")
    slider_box = Rectangle((0, 0), 0.08, 0.06, facecolor="#2ca02c",
                            edgecolor="black")
    ax.add_patch(slider_box)
    crank_pin, = ax.plot([], [], "o", color="black", markersize=5)
    slider_pin, = ax.plot([], [], "o", color="black", markersize=5)
    ghost_crank, = ax.plot([], [], "-", lw=2, color="gray", alpha=0.35)
    ghost_rod, = ax.plot([], [], "-", lw=2, color="gray", alpha=0.35)
    info = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=9,
                    verticalalignment="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))

    def update(i):
        a_pt = 2.0 * crank_coms[i]          # crank pin
        b_pt = sliders[i]                    # slider pin
        crank_line.set_data([0.0, a_pt[0]], [0.0, a_pt[1]])
        rod_line.set_data([a_pt[0], b_pt[0]], [a_pt[1], b_pt[1]])
        crank_pin.set_data([a_pt[0]], [a_pt[1]])
        slider_pin.set_data([b_pt[0]], [b_pt[1]])
        slider_box.set_xy((b_pt[0] - 0.04, -0.03))

        th = omega * ts[i]
        ax_g = r * np.cos(th); ay_g = r * np.sin(th)
        bx_g = xs_ana[i]
        ghost_crank.set_data([0.0, ax_g], [0.0, ay_g])
        ghost_rod.set_data([ax_g, bx_g], [ay_g, 0.0])
        info.set_text(f"t = {ts[i]:.3f} s   theta = {np.degrees(th)%360:6.1f} deg\n"
                       f"x_slider = {b_pt[0]:.4f} m  |  ana = {xs_ana[i]:.4f}\n"
                       f"|phi| = {phis[i]:.2e}")
        return (crank_line, rod_line, crank_pin, slider_pin, slider_box,
                ghost_crank, ghost_rod, info)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=33, blit=False)
    gif_path = os.path.join(outdir, "demo_crank_slider.gif")
    anim.save(gif_path, writer=PillowWriter(fps=30))
    plt.close(fig)

    # ----- multi-panel static figure -----
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("Slider-crank: MBD (lines) vs analytic (dashed); errors scaled to stroke",
                  fontsize=11)

    # snapshot at theta=120 deg
    i_snap = int(len(frames) * (1.0/3.0))
    a_pt = 2.0 * crank_coms[i_snap]
    b_pt = sliders[i_snap]
    ax0 = axes[0, 0]
    ax0.set_aspect("equal"); ax0.grid(alpha=0.3)
    ax0.set_title(f"snapshot at theta = 120 deg")
    ax0.plot([-0.05, 0.05], [0, 0], "k-", lw=2)
    ax0.plot([0.4, 1.5], [0, 0], "k-", lw=0.7, alpha=0.5)
    ax0.plot(0, 0, "ko", ms=6)
    ax0.plot([0.0, a_pt[0]], [0.0, a_pt[1]], "-", lw=3, color="#1f77b4", label="crank")
    ax0.plot([a_pt[0], b_pt[0]], [a_pt[1], b_pt[1]], "-", lw=2.5, color="#d62728", label="rod")
    ax0.add_patch(Rectangle((b_pt[0]-0.04,-0.03), 0.08, 0.06, fc="#2ca02c", ec="k"))
    ax0.set_xlim(-0.5, 1.5); ax0.set_ylim(-0.55, 0.55)
    ax0.legend(loc="upper right", fontsize=8)

    ax1 = axes[0, 1]
    ax1.plot(ts, xs_sim, "-", color="#2ca02c", lw=1.5, label="MBD")
    ax1.plot(ts, xs_ana, "--", color="black", lw=1.0, label="analytic")
    ax1.set_xlabel("t [s]"); ax1.set_ylabel("x_slider [m]")
    ax1.set_title("slider position vs time"); ax1.grid(alpha=0.3); ax1.legend(fontsize=9)

    ax2 = axes[1, 0]
    ax2.plot(ts, vs_sim, "-", color="#2ca02c", lw=1.5, label="MBD (FD)")
    ax2.plot(ts, vs_ana, "--", color="black", lw=1.0, label="analytic")
    ax2.set_xlabel("t [s]"); ax2.set_ylabel("v_slider [m/s]")
    ax2.set_title("slider velocity vs time"); ax2.grid(alpha=0.3); ax2.legend(fontsize=9)

    ax3 = axes[1, 1]
    err_x = (xs_sim - xs_ana) / r        # normalize by stroke amplitude
    ax3.semilogy(ts, np.abs(err_x) + 1e-16, "-", color="#d62728", lw=1.2,
                  label="|x_err|/r")
    ax3.semilogy(ts, phis + 1e-16, "-", color="#1f77b4", lw=1.2,
                  label="|phi|_inf (constraint drift)")
    ax3.set_xlabel("t [s]"); ax3.set_ylabel("magnitude (log)")
    ax3.set_title("Errors (both well below 1e-4)"); ax3.grid(alpha=0.3, which="both")
    ax3.legend(fontsize=9); ax3.set_ylim(1e-10, 1e-2)

    plt.tight_layout()
    png_path = os.path.join(outdir, "demo_crank_slider.png")
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

    rms_x = np.sqrt(np.mean(err_x ** 2))
    print(f"crank-slider: x RMS/stroke = {rms_x:.2e}  max|phi| = {phis.max():.2e}")
    print(f"wrote {gif_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    r, l, omega, frames = run_simulation()
    render(r, l, omega, frames,
           outdir=os.path.join(os.path.dirname(__file__), "..", "out"))
