"""EDEM case importer: deck parameters, world-space geometry, particle
snapshot. Reads the open HDF5 layout of an EDEM `input_data/*.h5` database
(inspected via h5py; no EDEM code involved).

Conventions verified against the data itself:
  - GeometryGroups/<g>/coords are base coordinates; `simulation transform`
    (4x4) carries the accumulated rigid motion at save time. The importer
    tries both row- and column-vector conventions and keeps the one whose
    transformed bounding box matches the stored `bounding box` dataset.
  - Kinematics angular velocity lives in `angvelandposlist` (rad/s) with its
    point of action (pivot).
"""

import glob
import os

import h5py
import numpy as np


def _world_coords(grp):
    coords = grp["coords"][:]
    tr = np.array(grp["simulation transform"])
    bbox = grp["bounding box"][:]
    cands = [
        coords,                                            # identity-ish
        coords @ tr[:3, :3].T + tr[:3, 3],                 # row-major, v' = R v + t
        coords @ tr[:3, :3] + tr[3, :3],                   # transposed convention
    ]
    best, err = None, np.inf
    for c in cands:
        e = (np.abs(c.min(0) - bbox[0]).max()
             + np.abs(c.max(0) - bbox[1]).max())
        if e < err:
            best, err = c, e
    if err > 1e-6 + 1e-3 * np.abs(bbox).max():
        raise ValueError(f"no transform convention matches bbox (err={err:g})")
    return np.ascontiguousarray(best, dtype=np.float64)


def load_edem_case(case_dir, time=None):
    """Parse an EDEM case directory (with input_data/*.h5).

    Returns dict: materials, interactions, particle radius, domain, meshes
    (world-space at snapshot time, with angular velocity/pivot), snapshot
    (position/velocity/angular velocity at the chosen save time).
    """
    files = sorted(glob.glob(os.path.join(case_dir, "input_data", "*.h5")))
    if not files:
        raise FileNotFoundError(f"no input_data/*.h5 under {case_dir}")

    # choose the snapshot: nearest to `time` (default: earliest available)
    stamps = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            for k in f["TimestepData"]:
                stamps.append((float(f["TimestepData"][k].attrs["time"]),
                               fp, k))
    stamps.sort()
    t_pick, fp_pick, key_pick = (stamps[0] if time is None else
                                 min(stamps, key=lambda s: abs(s[0] - time)))

    out = {"time": t_pick, "source": fp_pick}
    with h5py.File(fp_pick, "r") as f:
        cd = f["CreatorData/0"]
        out["gravity"] = np.array(cd.attrs["gravity"], dtype=np.float64)

        mats = []
        for m in cd["Materials"][:]:
            mats.append({"name": m["name"].decode().strip("\x00"),
                         "poisson": float(m["poisson"]),
                         "shear_mod": float(m["shearMod"]),
                         "density": float(m["density"])})
        out["materials"] = mats

        inter = {}
        for it in cd["Interactions"][:]:
            key = tuple(s.strip() for s in
                        it["key"].decode().strip("\x00").split("~"))
            inter[key] = {"restitution": float(it["restitution"]),
                          "mu_s": float(it["staticFriction"]),
                          "mu_r": float(it["rollingFriction"])}
        out["interactions"] = inter

        sph = cd["ParticleTypes/0/spheres"][0]
        out["particle_radius"] = float(sph["physicalRadius"])

        dom = cd["Domain"].attrs
        out["domain_lo"] = np.array(dom["domain min"], dtype=np.float64)
        out["domain_hi"] = np.array(dom["domain max"], dtype=np.float64)

        meshes = []
        for gname in cd["GeometryGroups"]:
            grp = cd["GeometryGroups"][gname]
            if "coords" not in grp:
                continue
            verts = _world_coords(grp)
            faces = grp["triangle nodes"][:].astype(np.int32)
            if faces.max() >= len(verts):
                raise ValueError(f"group {gname}: triangle nodes exceed coords")
            avp = grp["angvelandposlist"][:]
            omega = np.zeros(3)
            pivot = np.zeros(3)
            if len(avp):
                omega = np.array(avp[0]["angvel"], dtype=np.float64)
                pivot = np.array(avp[0]["poa"], dtype=np.float64)
            meshes.append({"group": gname, "vertices": verts, "faces": faces,
                           "omega": omega, "pivot": pivot,
                           "moving": bool(np.abs(omega).max() > 0)})
        out["meshes"] = meshes

        ts = f["TimestepData"][key_pick]["ParticleTypes/0"]
        out["position"] = ts["position"][:]
        out["velocity"] = ts["velocity"][:]
        out["angular_velocity"] = ts["angular velocity"][:]

    return out
