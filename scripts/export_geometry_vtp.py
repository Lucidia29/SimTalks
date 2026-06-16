"""Export the screw-case mesh geometry (shell + screw) to VTP for ParaView, so
the casing/flight can be shown alongside the particle frames.

    python scripts/export_geometry_vtp.py --from-pack <screw_case.npz>

Writes docs/report_screw/shell.vtp + screw.vtp at the INITIAL pose. The shell is
static (aligned with every particle frame); the screw rotates during the run, so
at later frames it is rotated away from this initial export — use it as a spatial
reference. (A per-frame screw export that rotates with the particles can be wired
into case_screw_conveyor.py on request.)
"""
import argparse
import os

import numpy as np

try:
    import pyvista as pv
except ImportError:                                       # pragma: no cover
    pv = None

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_screw")


def _tri_faces(faces):
    """numpy (n_tri,3) -> VTK polydata face stream [3,i,j,k, 3,i,j,k, ...]."""
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    return np.hstack([np.full((len(f), 1), 3, np.int64), f]).ravel()


def export(npz_path, out_dir=OUT):
    if pv is None:
        raise SystemExit("pyvista not installed: pip install pyvista")
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(npz_path)
    n_mesh = int(d["n_mesh"])
    names = []
    for i in range(n_mesh):
        verts = d[f"mesh{i}_v"].astype(np.float32)
        faces = _tri_faces(d[f"mesh{i}_f"])
        om = d[f"mesh{i}_omega"].astype(float)
        moving = bool(np.abs(om).max() > 0)
        name = "screw" if moving else "shell"
        mesh = pv.PolyData(verts, faces)
        path = os.path.join(out_dir, f"{name}.vtp")
        mesh.save(path)
        names.append(path)
        print(f"  {name}: {len(verts)} verts, {len(faces)//4} tris "
              f"({'rotating' if moving else 'static'}) -> {path}")
    print(f"exported {len(names)} mesh(es). Load in ParaView alongside "
          f"screw_*.vtp; show as Surface, set Opacity ~0.3.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-pack", required=True, help="screw_case.npz")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    export(args.from_pack, args.out)
