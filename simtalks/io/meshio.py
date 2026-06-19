"""Minimal dependency-free STL loader (binary + ASCII) -> (vertices, faces).

Returns deduplicated float32 vertices [V,3] and int32 faces [F,3], suitable
for DEMSolver(mesh_vertices=..., mesh_faces=...).
"""

import struct

import numpy as np


def load_stl(path):
    with open(path, "rb") as f:
        head = f.read(5)
        f.seek(0)
        if head == b"solid":
            txt = f.read().decode("ascii", "replace")
            if "facet" in txt:                 # genuine ASCII STL
                return _from_tris(_parse_ascii(txt))
        return _from_tris(_parse_binary(path))


def _parse_ascii(txt):
    tris, cur = [], []
    for line in txt.splitlines():
        s = line.split()
        if len(s) == 4 and s[0] == "vertex":
            cur.append([float(s[1]), float(s[2]), float(s[3])])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    return np.asarray(tris, dtype=np.float64)


def _parse_binary(path):
    with open(path, "rb") as f:
        f.read(80)
        (n,) = struct.unpack("<I", f.read(4))
        tris = np.empty((n, 3, 3), dtype=np.float64)
        for i in range(n):
            data = f.read(50)
            vals = struct.unpack("<12fH", data)
            tris[i] = np.array(vals[3:12]).reshape(3, 3)
    return tris


def _from_tris(tris):
    """tris: [F,3,3] -> unique vertices + face indices."""
    flat = tris.reshape(-1, 3).astype(np.float32)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    return uniq, faces
