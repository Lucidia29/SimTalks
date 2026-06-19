"""Run a DEM settling case and plot system energy diagnostics.

codex_004 done
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simtalks.particle.engine import DEMSolver

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RHO = 2500.0
RADIUS = 0.005
G = 9.81
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs" / "report_d3"


def _positive_int(text):
    val = int(text)
    if val <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return val


def make_initial_lattice(n, radius, seed):
    """Return a loose cubic lattice lifted above the floor."""
    side = int(math.ceil(n ** (1.0 / 3.0)))
    spacing = 2.25 * radius
    margin = 2.0 * radius
    lift = 0.12

    idx = np.arange(side**3)[:n]
    ix = idx % side
    iy = (idx // side) % side
    iz = idx // side**2
    x = np.stack([ix, iy, iz], axis=1).astype(np.float64) * spacing
    x += np.array([margin, lift, margin], dtype=np.float64)

    rng = np.random.default_rng(seed)
    x += rng.uniform(-0.03 * radius, 0.03 * radius, size=x.shape)
    box_side = (side + 2) * spacing
    box_y = max(0.50, float(x[:, 1].max() + 0.20))
    return x, (box_side, box_y, box_side)


def build_sim(args):
    mass = 4.0 / 3.0 * math.pi * args.radius**3 * args.rho
    cn = 2.0 * args.zeta * math.sqrt(args.kn * mass)
    dt = args.dt if args.dt is not None else args.dt_scale * math.sqrt(mass / args.kn)

    x, box = make_initial_lattice(args.n, args.radius, args.seed)
    sim = DEMSolver(open_faces=(False,) * 6, 
        n=args.n,
        radius=args.radius,
        mass=mass,
        box_lo=(0.0, 0.0, 0.0),
        box_hi=box,
        model="linear",
        kn=args.kn,
        cn=cn,
        ct=0.5 * cn,
        mu=args.mu,
        mu_r=args.mu_r,
        gravity=(0.0, -G, 0.0),
        device=args.device,
        k_slots=args.k_slots,
    )
    sim.set_state(x=x, v=np.zeros_like(x))
    return sim, dt, mass


def sample_energy(sim):
    e = sim.energy()
    return {
        "time_s": float(sim.time),
        "ke_J": e["ke"],
        "pe_contact_J": e["pe_contact"],
        "pe_gravity_J": e["pe_gravity"],
        "total_J": e["total"],
    }


def run_case(args):
    sim, dt, mass = build_sim(args)
    rows = [sample_energy(sim)]

    for step in range(1, args.steps + 1):
        sim.step(dt)
        if step % args.sample_every == 0 or step == args.steps:
            rows.append(sample_energy(sim))
        if not args.quiet and step % args.progress_every == 0:
            ke = rows[-1]["ke_J"]
            print(f"progress step={step}/{args.steps} t={sim.time:.4f}s KE={ke:.6e} J")

    sim.synchronize()
    if rows[-1]["time_s"] != sim.time:
        rows.append(sample_energy(sim))

    return sim, dt, mass, rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["time_s", "ke_J", "pe_contact_J", "pe_gravity_J", "total_J"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_plot(rows, path):
    data = {key: np.array([row[key] for row in rows], dtype=np.float64) for key in rows[0]}
    t = data["time_s"]
    total0 = data["total_J"][0]
    denom = max(abs(total0), 1.0e-30)
    drift = (data["total_J"] - total0) / denom

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    ax_l.plot(t, data["ke_J"], label="动能 KE")
    ax_l.plot(t, data["pe_contact_J"], label="接触势能")
    ax_l.plot(t, data["pe_gravity_J"], label="重力势能")
    ax_l.plot(t, data["total_J"], label="总机械能", lw=2.0)
    ax_l.set_xlabel("时间 t (s)")
    ax_l.set_ylabel("能量 (J)")
    ax_l.set_title("重力沉降能量分量")
    ax_l.grid(True, alpha=0.25)
    ax_l.legend(fontsize=9)

    ax_r.plot(t, drift, color="tab:red")
    ax_r.axhline(0.0, color="0.4", lw=0.8, ls="--")
    ax_r.set_xlabel("时间 t (s)")
    ax_r.set_ylabel("(E(t)-E0)/|E0|")
    ax_r.set_title("总机械能相对漂移")
    ax_r.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_self_check(sim, dt, mass, rows, csv_path, png_path):
    initial = rows[0]
    final = rows[-1]
    pe0 = initial["pe_gravity_J"]
    denom = max(abs(pe0), 1.0e-30)
    ke_ratio = final["ke_J"] / denom
    tail = rows[-min(5, len(rows)):]
    tail_ke_ratio = max(row["ke_J"] for row in tail) / denom

    gravity_down = final["pe_gravity_J"] < initial["pe_gravity_J"]
    contact_up = final["pe_contact_J"] > initial["pe_contact_J"]
    static_ok = ke_ratio < 1.0e-2

    print(f"device={sim.device} n={sim.n} dt={dt:.6e}s steps={sim.nsteps} mass={mass:.6e}kg")
    print(f"wrote CSV: {csv_path}")
    print(f"wrote PNG: {png_path}")
    print("physical self-check:")
    print(f"  final KE / |initial gravitational PE| = {ke_ratio:.6e}")
    print(f"  tail max KE / |initial gravitational PE| = {tail_ke_ratio:.6e}")
    print(
        "  gravitational PE: "
        f"{initial['pe_gravity_J']:.6e} -> {final['pe_gravity_J']:.6e} J "
        f"(down={gravity_down})"
    )
    print(
        "  contact PE: "
        f"{initial['pe_contact_J']:.6e} -> {final['pe_contact_J']:.6e} J "
        f"(up={contact_up})"
    )

    if not static_ok:
        raise SystemExit("final KE is not at least 2 orders below initial gravitational PE")
    if not gravity_down:
        raise SystemExit("gravitational PE did not decrease")
    if not contact_up:
        raise SystemExit("contact PE did not increase")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=_positive_int, default=2000)
    ap.add_argument("--steps", type=_positive_int, default=20000)
    ap.add_argument("--sample-every", type=_positive_int, default=200)
    ap.add_argument("--progress-every", type=_positive_int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default=None, help="Warp device, e.g. cuda or cpu")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--radius", type=float, default=RADIUS)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--kn", type=float, default=1.0e4)
    ap.add_argument("--zeta", type=float, default=0.7)
    ap.add_argument("--mu", type=float, default=0.55)
    ap.add_argument("--mu-r", type=float, default=0.05)
    ap.add_argument("--k-slots", type=_positive_int, default=24)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--dt-scale", type=float, default=0.06)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    sim, dt, mass, rows = run_case(args)
    csv_path = args.out_dir / "energy_curve.csv"
    png_path = args.out_dir / "energy_curve.png"
    write_csv(rows, csv_path)
    write_plot(rows, png_path)
    print_self_check(sim, dt, mass, rows, csv_path, png_path)


if __name__ == "__main__":
    main()
