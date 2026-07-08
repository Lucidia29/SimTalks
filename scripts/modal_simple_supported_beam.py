"""Run a small simply-supported solid-beam modal demo.

This is a demonstration case for ``simtalks.solid.ModalTet4Solver``.  It uses a
3D Tet4 solid beam, not an Euler-Bernoulli beam element.  The support model is a
minimal displacement constraint set:

- z displacement fixed on both end faces (vertical simple supports);
- one left-bottom node fixed in x and y to remove rigid drift;
- one right-bottom node fixed in y to remove residual yaw about z.

The script writes frequency data and mode-shape PNGs under
``out/modal_simple_supported_beam``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.solid import ModalTet4Solver


HEX_TETS = np.array(
    [
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ],
    dtype=np.int64,
)


def structured_tet_beam(L=1.0, B=0.06, H=0.04, nx=18, ny=2, nz=2):
    xs = np.linspace(0.0, float(L), int(nx) + 1)
    ys = np.linspace(-0.5 * float(B), 0.5 * float(B), int(ny) + 1)
    zs = np.linspace(-0.5 * float(H), 0.5 * float(H), int(nz) + 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    nodes = np.zeros(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                nodes[nid(i, j, k)] = [x, y, z]

    elements = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                h = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]
                for tet in HEX_TETS:
                    elements.append([h[int(t)] for t in tet])
    return nodes, np.asarray(elements, dtype=np.int64)


def boundary_faces(elements):
    faces = {}
    for tet in elements:
        for f in (
            (tet[0], tet[2], tet[1]),
            (tet[0], tet[1], tet[3]),
            (tet[1], tet[2], tet[3]),
            (tet[2], tet[0], tet[3]),
        ):
            key = tuple(sorted(int(x) for x in f))
            if key in faces:
                del faces[key]
            else:
                faces[key] = tuple(int(x) for x in f)
    return np.asarray(list(faces.values()), dtype=np.int64)


def simply_supported_dofs(nodes, L):
    tol = 1.0e-12
    left = np.flatnonzero(np.isclose(nodes[:, 0], 0.0, atol=tol))
    right = np.flatnonzero(np.isclose(nodes[:, 0], float(L), atol=tol))
    dofs = []

    # vertical simple supports on both end faces
    for n in np.concatenate([left, right]):
        dofs.append(3 * int(n) + 2)

    # minimal anti-rigid-body constraints
    left_anchor = int(left[np.argmin(nodes[left, 1] ** 2 + nodes[left, 2] ** 2)])
    right_anchor = int(right[np.argmin(nodes[right, 1] ** 2 + nodes[right, 2] ** 2)])
    dofs.extend([3 * left_anchor + 0, 3 * left_anchor + 1, 3 * right_anchor + 1])
    return sorted(set(dofs))


def plot_mode(nodes, faces, mode, freq_hz, index, out_path):
    amp = np.linalg.norm(mode, axis=1)
    scale = 0.12 * (nodes[:, 0].max() - nodes[:, 0].min()) / max(float(np.max(amp)), 1.0e-30)
    deformed = nodes + scale * mode
    color_values = amp / max(float(np.max(amp)), 1.0e-30)
    face_colors = color_values[faces].mean(axis=1)

    fig = plt.figure(figsize=(9.0, 3.8), dpi=180)
    ax = fig.add_subplot(111, projection="3d")

    undeformed = Poly3DCollection(nodes[faces], facecolor=(0.82, 0.82, 0.82, 0.18), edgecolor=(0.6, 0.6, 0.6, 0.15), linewidth=0.2)
    ax.add_collection3d(undeformed)

    collection = Poly3DCollection(deformed[faces], cmap="viridis", edgecolor=(0.1, 0.1, 0.1, 0.22), linewidth=0.25)
    collection.set_array(face_colors)
    collection.set_clim(0.0, 1.0)
    ax.add_collection3d(collection)

    ax.set_title(f"Mode {index}: {freq_hz:.2f} Hz")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_zlabel("z / m")
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((
        np.ptp(nodes[:, 0]),
        max(float(np.ptp(nodes[:, 1])), 1.0e-6),
        max(float(np.ptp(nodes[:, 2])), 1.0e-6),
    ))
    mins = np.minimum(nodes.min(axis=0), deformed.min(axis=0))
    maxs = np.maximum(nodes.max(axis=0), deformed.max(axis=0))
    pad = 0.05 * max(float((maxs - mins).max()), 1.0e-6)
    ax.set_xlim(mins[0] - pad, maxs[0] + pad)
    ax.set_ylim(mins[1] - pad, maxs[1] + pad)
    ax.set_zlim(mins[2] - pad, maxs[2] + pad)
    fig.colorbar(collection, ax=ax, shrink=0.64, pad=0.04, label="normalized |u|")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_centerline_curves(nodes, rows, modes, out_path):
    xs = np.unique(nodes[:, 0])
    labels = ["ux", "uy", "uz"]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.4), dpi=180, sharex=True)
    for ax, row, mode in zip(axes.flat, rows, modes):
        mean_u = np.zeros((xs.size, 3), dtype=np.float64)
        for i, x in enumerate(xs):
            ids = np.flatnonzero(np.isclose(nodes[:, 0], x, atol=1.0e-12))
            mean_u[i] = np.mean(mode[ids], axis=0)
        spans = np.ptp(mean_u, axis=0)
        comp = int(np.argmax(spans))
        y = mean_u[:, comp]
        denom = max(float(np.max(np.abs(y))), 1.0e-30)
        ax.plot(xs, y / denom, lw=1.8)
        ax.axhline(0.0, color="0.7", lw=0.7)
        ax.set_title(f"Mode {row['mode']}  {row['frequency_hz']:.2f} Hz  ({labels[comp]})")
        ax.set_ylim(-1.1, 1.1)
        ax.grid(True, alpha=0.25)
        ax.set_ylabel("normalized")
    for ax in axes[-1]:
        ax.set_xlabel("x / m")
    fig.suptitle("Simply-supported solid beam: centerline modal shape curves")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    out_dir = Path("out/modal_simple_supported_beam")
    out_dir.mkdir(parents=True, exist_ok=True)

    L = 1.0
    B = 0.06
    H = 0.04
    E = 210.0e9
    nu = 0.30
    rho = 7850.0

    nodes, elements = structured_tet_beam(L=L, B=B, H=H, nx=18, ny=2, nz=2)
    fixed_dofs = simply_supported_dofs(nodes, L)

    solver = ModalTet4Solver(
        nodes,
        elements,
        E=E,
        nu=nu,
        rho=rho,
        fixed_dofs=fixed_dofs,
        mass_model="consistent",
    )
    result = solver.solve_modes(n_modes=6)
    faces = boundary_faces(elements)

    rows = []
    for i, (freq, omega, mode) in enumerate(
        zip(result.frequencies_hz, result.angular_frequencies, result.modes),
        start=1,
    ):
        png = out_dir / f"mode_{i:02d}.png"
        plot_mode(nodes, faces, mode, float(freq), i, png)
        rows.append(
            {
                "mode": i,
                "frequency_hz": float(freq),
                "angular_frequency_rad_s": float(omega),
                "image": str(png),
            }
        )

    panel_path = out_dir / "mode_shapes_panel.png"
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.0), dpi=180)
    for ax, row in zip(axes.flat, rows):
        img = plt.imread(row["image"])
        ax.imshow(img)
        ax.set_title(f"Mode {row['mode']} - {row['frequency_hz']:.2f} Hz")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(panel_path)
    plt.close(fig)
    curves_path = out_dir / "mode_shape_curves.png"
    plot_centerline_curves(nodes, rows, result.modes, curves_path)

    summary = {
        "case": "3D Tet4 simply-supported solid beam modal demo",
        "mesh": {"nodes": int(nodes.shape[0]), "elements": int(elements.shape[0])},
        "geometry_m": {"L": L, "B": B, "H": H},
        "material": {"E": E, "nu": nu, "rho": rho},
        "support": "z fixed on both end faces; minimal x/y constraints remove rigid drift",
        "mass_model": "consistent",
        "panel": str(panel_path),
        "curves": str(curves_path),
        "modes": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "frequencies.csv").open("w", encoding="utf-8") as f:
        f.write("mode,frequency_hz,angular_frequency_rad_s,image\n")
        for row in rows:
            f.write(f"{row['mode']},{row['frequency_hz']:.12g},{row['angular_frequency_rad_s']:.12g},{row['image']}\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
