"""Dev-stage particle visualization (single developer).

- dump_frame: write one .vtp point cloud (open the series in ParaView, or use view/snapshot below)
- view:       interactive playback with a frame slider (PyVista window)
- snapshot:   headless render to PNG (also usable by an agent to inspect results)

Usage:
    python viz.py view out
    python viz.py snapshot out\\frame_0019.vtp shot.png
"""

import glob
import os
import sys

import numpy as np

try:
    import pyvista as pv
except ImportError:          # rendering unavailable; VTP writing still works
    pv = None


def _write_vtp_numpy(path, x, speed=None, radius=None):
    """Dependency-free ASCII VTP point-cloud writer (ParaView-compatible).
    Fallback so headless/cloud runs NEVER silently lose frames.
    Writes one Vert cell per point — bare points without cells do not render
    in ParaView's standard representations."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    scalars = [(name, vals) for name, vals in
               (("|v|", speed), ("radius", radius)) if vals is not None]
    with open(path, "w", encoding="ascii") as f:
        f.write('<?xml version="1.0"?>\n'
                '<VTKFile type="PolyData" version="0.1" '
                'byte_order="LittleEndian">\n<PolyData>\n'
                f'<Piece NumberOfPoints="{n}" NumberOfVerts="{n}" '
                'NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">\n')
        if scalars:
            f.write(f'<PointData Scalars="{scalars[0][0]}">\n')
            for name, vals in scalars:
                f.write(f'<DataArray type="Float32" Name="{name}" '
                        'format="ascii">\n')
                f.write(" ".join(f"{s:.5g}" for s in vals))
                f.write("\n</DataArray>\n")
            f.write("</PointData>\n")
        f.write('<Points>\n<DataArray type="Float32" '
                'NumberOfComponents="3" format="ascii">\n')
        for p in x:
            f.write(f"{p[0]:.7g} {p[1]:.7g} {p[2]:.7g}\n")
        f.write("</DataArray>\n</Points>\n<Verts>\n"
                '<DataArray type="Int32" Name="connectivity" format="ascii">\n')
        f.write(" ".join(str(i) for i in range(n)))
        f.write('\n</DataArray>\n<DataArray type="Int32" Name="offsets" '
                'format="ascii">\n')
        f.write(" ".join(str(i + 1) for i in range(n)))
        f.write("\n</DataArray>\n</Verts>\n</Piece>\n</PolyData>\n</VTKFile>\n")


def dump_frame(path, x, radius, v=None):
    """radius: scalar (monodisperse render scale) or per-particle array —
    arrays are written as a 'radius' point scalar so ParaView can glyph
    polydisperse particles at true size."""
    speed = (np.linalg.norm(np.asarray(v), axis=1).astype(np.float32)
             if v is not None else None)
    r_arr = np.asarray(radius, dtype=np.float32).reshape(-1)
    per_particle = r_arr.size == len(x) and len(x) > 0
    r_max = float(r_arr.max()) if r_arr.size else 0.0
    if pv is None:
        _write_vtp_numpy(path, x, speed,
                         radius=r_arr if per_particle else None)
        return
    cloud = pv.PolyData(np.asarray(x, dtype=np.float32))
    if speed is not None:
        cloud["|v|"] = speed
        cloud["velocity"] = np.asarray(v, dtype=np.float32)   # vector: lets
        # ParaView color by the AXIAL (conveying) component via a Calculator
        # filter (velocity_X*0.866 + velocity_Z*0.5), not just |v|
    if per_particle:
        cloud["radius"] = r_arr
    cloud.field_data["radius"] = [r_max]
    cloud.save(path)


def _files(frame_dir):
    files = sorted(glob.glob(os.path.join(frame_dir, "frame_*.vtp")))
    if not files:
        raise FileNotFoundError(f"no frame_*.vtp in {frame_dir}")
    return files


def view(frame_dir, point_size=7.0):
    files = _files(frame_dir)
    mesh = pv.read(files[0])
    clim = [0.0, max(float(pv.read(files[-1])["|v|"].max()), 1e-6)]
    pl = pv.Plotter(window_size=(1280, 900))
    pl.add_mesh(mesh, scalars="|v|", clim=clim, cmap="viridis",
                render_points_as_spheres=True, point_size=point_size)
    pl.add_axes()

    def goto(value):
        m = pv.read(files[int(round(value))])
        mesh.points = m.points
        mesh["|v|"] = m["|v|"]

    pl.add_slider_widget(goto, [0, len(files) - 1], value=0,
                         title="frame", fmt="%.0f")
    pl.show()


def snapshot(frame_file, png, point_size=7.0, cpos=None):
    mesh = pv.read(frame_file)
    pl = pv.Plotter(off_screen=True, window_size=(1280, 900))
    pl.add_mesh(mesh, scalars="|v|", cmap="viridis",
                render_points_as_spheres=True, point_size=point_size)
    pl.add_axes()
    pl.show(screenshot=png, cpos=cpos)
    print(f"saved {png}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "view":
        view(sys.argv[2])
    elif cmd == "snapshot":
        snapshot(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
