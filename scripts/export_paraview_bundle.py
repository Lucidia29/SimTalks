"""ParaView bundle for the screw case: particle PVD time series + per-frame
ROTATED screw geometry (phase computed analytically from omega*t) + static
shell. Drop the two .pvd files into ParaView and press play.

    python scripts/export_paraview_bundle.py [--dir docs/report_screw]
"""

import argparse
import glob
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from case_screw_conveyor import unpack_case   # noqa: E402
from simtalks.io.viz import _write_vtp_numpy      # noqa: E402


def write_mesh_vtp(path, verts, faces):
    """ASCII VTP with triangle connectivity (numpy-only)."""
    n, m = len(verts), len(faces)
    with open(path, "w", encoding="ascii") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" '
                'version="0.1" byte_order="LittleEndian">\n<PolyData>\n'
                f'<Piece NumberOfPoints="{n}" NumberOfVerts="0" '
                f'NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="{m}">\n'
                '<Points>\n<DataArray type="Float32" NumberOfComponents="3" '
                'format="ascii">\n')
        for p in verts:
            f.write(f"{p[0]:.7g} {p[1]:.7g} {p[2]:.7g}\n")
        f.write('</DataArray>\n</Points>\n<Polys>\n'
                '<DataArray type="Int32" Name="connectivity" format="ascii">\n')
        for t in faces:
            f.write(f"{t[0]} {t[1]} {t[2]}\n")
        f.write('</DataArray>\n<DataArray type="Int32" Name="offsets" '
                'format="ascii">\n')
        f.write(" ".join(str(3 * (i + 1)) for i in range(m)))
        f.write("\n</DataArray>\n</Polys>\n</Piece>\n</PolyData>\n</VTKFile>\n")


def write_pvd(path, entries):
    with open(path, "w", encoding="ascii") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" '
                'version="0.1">\n<Collection>\n')
        for t, fn in entries:
            f.write(f'<DataSet timestep="{t:.4f}" file="{fn}"/>\n')
        f.write("</Collection>\n</VTKFile>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs/report_screw")
    ap.add_argument("--pack", default=os.path.join(
        os.environ.get("TEMP", "/tmp"), "screw_case.npz"))
    ap.add_argument("--frame-interval", type=float, default=0.25)
    args = ap.parse_args()

    case = unpack_case(args.pack)
    shell, screw = case["meshes"][0], case["meshes"][1]
    om = screw["omega"]
    om_n = float(np.linalg.norm(om))
    axis = om / om_n
    piv = screw["pivot"]

    out = args.dir
    write_mesh_vtp(os.path.join(out, "shell.vtp"),
                   shell["vertices"], shell["faces"])

    frames = sorted(glob.glob(os.path.join(out, "screw_[0-9]*.vtp")))
    part_entries, screw_entries = [], []
    for fp in frames:
        k = int(re.search(r"screw_(\d+)\.vtp", fp).group(1))
        t = k * args.frame_interval
        part_entries.append((t, os.path.basename(fp)))
        # rotate screw to its phase at t (Rodrigues about axis through pivot)
        th = om_n * t
        c, s = math.cos(th), math.sin(th)
        rel = screw["vertices"] - piv
        rot = (rel * c + np.cross(np.broadcast_to(axis, rel.shape), rel) * s
               + np.outer(rel @ axis, axis) * (1 - c))
        gname = f"screwgeo_{k:04d}.vtp"
        write_mesh_vtp(os.path.join(out, gname), piv + rot, screw["faces"])
        screw_entries.append((t, gname))

    write_pvd(os.path.join(out, "particles.pvd"), part_entries)
    write_pvd(os.path.join(out, "screw_geometry.pvd"), screw_entries)
    print(f"bundle: {len(part_entries)} particle frames, "
          f"{len(screw_entries)} screw phases, shell.vtp, 2 pvd files -> {out}")


if __name__ == "__main__":
    main()
