"""Adversarial repros for F1 FemCoupler review.

Run from repo root:
    python loop_fem/work/codex_F1_kernel_repros.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.coupling.particle_fem import (
    FemCoupler,
    _fem_reduce_force,
    _fem_stage_force,
)
from simtalks.sim import DemSim, MESH_PARTNER


def _vec_numpy(arr) -> np.ndarray:
    out = arr.numpy()
    if getattr(out.dtype, "fields", None):
        out = out.view(np.float32).reshape(out.shape + (-1,))
    return np.asarray(out, dtype=np.float64)


def _mesh(vertices, faces, device):
    pts = wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=device)
    idx = wp.array(np.asarray(faces, dtype=np.int32).reshape(-1), dtype=wp.int32, device=device)
    return wp.Mesh(points=pts, indices=idx)


def _stage_once(vertices, faces, points, forces, *, n_node=None, max_dist=10.0):
    device = wp.get_device("cpu")
    msh = _mesh(vertices, faces, device)
    pts = np.asarray(points, dtype=np.float32)
    frc = np.asarray(forces, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts[:, None, :]
        frc = frc[:, None, :]
    n, k_slots, _ = pts.shape
    if n_node is None:
        n_node = len(vertices)
    ids = np.full((n, k_slots), MESH_PARTNER, dtype=np.int32)
    ids_wp = wp.array(ids, dtype=wp.int32, device=device)
    mwf = wp.array(frc, dtype=wp.vec3, device=device)
    mwp = wp.array(pts, dtype=wp.vec3, device=device)
    v2n = wp.array(np.arange(len(vertices), dtype=np.int32), dtype=wp.int32, device=device)
    stage = wp.zeros((n, n_node), dtype=wp.vec3, device=device)
    fext = wp.zeros(n_node, dtype=wp.vec3, device=device)
    wp.launch(
        _fem_stage_force,
        dim=n,
        device=device,
        inputs=[
            ids_wp,
            mwf,
            mwp,
            int(k_slots),
            int(MESH_PARTNER),
            wp.uint64(msh.id),
            msh.points,
            msh.indices,
            v2n,
            float(max_dist),
            stage,
        ],
    )
    wp.launch(_fem_reduce_force, dim=n_node, device=device, inputs=[stage, n, fext])
    wp.synchronize_device(device)
    return _vec_numpy(fext)


def _moment(points, forces):
    return np.cross(np.asarray(points, dtype=np.float64), np.asarray(forces, dtype=np.float64)).sum(axis=0)


def determinism_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    points = np.array(
        [
            [[0.0, 0.0, 0.0], [0.20, 0.30, 0.0]],
            [[0.0, 0.0, 0.0], [0.20, 0.30, 0.0]],
        ],
        dtype=np.float32,
    )
    forces = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            [[-7.0, 8.0, -9.0], [0.5, -0.25, 0.125]],
        ],
        dtype=np.float32,
    )
    blobs = []
    values = []
    for _ in range(8):
        fext = _stage_once(vertices, faces, points, forces)
        values.append(fext)
        blobs.append(fext.astype(np.float32).tobytes())
    return {
        "bitwise_repeat": len(set(blobs)) == 1,
        "force_error": float(np.linalg.norm(values[0].sum(axis=0) - forces.reshape(-1, 3).sum(axis=0))),
        "nodal": values[0],
    }


def geometry_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    off_plane_point = np.array([[0.30, 0.50, 0.10]], dtype=np.float64)
    off_plane_force = np.array([[2.0, 0.0, 0.0]], dtype=np.float64)
    off_plane_fext = _stage_once(vertices, faces, off_plane_point, off_plane_force)
    off_plane_moment_error = _moment(vertices, off_plane_fext) - _moment(off_plane_point, off_plane_force)

    outside_point = np.array([[1.20, 0.20, 0.0]], dtype=np.float64)
    outside_force = np.array([[0.0, 0.0, 3.0]], dtype=np.float64)
    outside_fext = _stage_once(vertices, faces, outside_point, outside_force)

    tiny = 1.0e-20
    deg_vertices = np.array(
        [[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [0.0, tiny, 0.0]], dtype=np.float64
    )
    deg_point = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    deg_force = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    deg_fext = _stage_once(deg_vertices, faces, deg_point, deg_force)

    return {
        "off_plane_force_error": float(np.linalg.norm(off_plane_fext.sum(axis=0) - off_plane_force.sum(axis=0))),
        "off_plane_moment_error": off_plane_moment_error,
        "outside_nodal_z": outside_fext[:, 2],
        "outside_has_negative": bool(np.any(outside_fext[:, 2] < 0.0)),
        "degenerate_nodal": deg_fext,
        "degenerate_has_nonfinite": bool(not np.all(np.isfinite(deg_fext))),
        "degenerate_force_error": float(np.linalg.norm(deg_fext.sum(axis=0) - deg_force.sum(axis=0))),
    }


class FakeFem:
    def __init__(self, nodes, *, stable_dt):
        self._nodes = np.asarray(nodes, dtype=np.float64)
        self.n_node = self._nodes.shape[0]
        self.device = "cpu"
        self._stable_dt = float(stable_dt)
        self.step_dts: list[float] = []
        self.f_ext = None

    def positions(self):
        return self._nodes.copy()

    def stable_dt(self, safety=0.5):
        return self._stable_dt

    def step(self, dt, f_ext=None):
        self.step_dts.append(float(dt))
        self.f_ext = f_ext


class MockSim:
    def __init__(self, vertices, faces, *, n=1, k_slots=1):
        self.device = wp.get_device("cpu")
        self.n = int(n)
        self.k_slots = int(k_slots)
        self.meshes = [_mesh(vertices, faces, self.device)]
        self.n_mesh = 1
        self._mesh_motion = [[np.zeros(3), np.zeros(3), np.zeros(3)]]
        self.ids = wp.array(
            np.full((self.n, self.k_slots), 123456, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        self.mw_force = wp.zeros((self.n, self.k_slots), dtype=wp.vec3, device=self.device)
        self.mw_point = wp.zeros((self.n, self.k_slots), dtype=wp.vec3, device=self.device)


def subcycle_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    sim = MockSim(vertices, faces)
    fem = FakeFem(vertices, stable_dt=0.01)
    cpl = FemCoupler(fem).bind(sim, 0, vertex_to_node=np.arange(3, dtype=np.int32))
    cpl.register(sim)
    cpl.update(sim, 0.005)
    cpl.update(sim, 0.025)
    stale_violation = max(fem.step_dts) > fem.stable_dt()

    fem_slow = FakeFem(vertices, stable_dt=1.0e-6)
    cpl_slow = FemCoupler(fem_slow).bind(sim, 0, vertex_to_node=np.arange(3, dtype=np.int32))
    cpl_slow.register(sim)
    t0 = time.perf_counter()
    cpl_slow.update(sim, 0.0123)
    elapsed = time.perf_counter() - t0

    return {
        "variable_dt_step_dts": fem.step_dts,
        "variable_dt_stale_violation": bool(stale_violation),
        "large_n_sub": len(fem_slow.step_dts),
        "large_n_sub_elapsed_s": elapsed,
    }


def multi_coupler_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    sim = MockSim(vertices, faces)
    fem = FakeFem(vertices, stable_dt=1.0)
    c1 = FemCoupler(fem).bind(sim, 0, vertex_to_node=np.arange(3, dtype=np.int32))
    c2 = FemCoupler(fem).bind(sim, 0, vertex_to_node=np.arange(3, dtype=np.int32))
    c1.register(sim)
    c2.register(sim)
    c1.update(sim, 0.1)
    c2.update(sim, 0.1)
    return {
        "step_calls_one_dem_step": len(fem.step_dts),
        "step_dts": fem.step_dts,
        "f_ext_is_first": fem.f_ext is c1._fem_fext,
        "f_ext_is_second": fem.f_ext is c2._fem_fext,
    }


def bind_mapping_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    sim = MockSim(vertices, faces)

    duplicate_error = None
    dup_nodes = np.vstack([vertices, vertices[0]])
    try:
        FemCoupler(FakeFem(dup_nodes, stable_dt=1.0)).bind(sim, 0)
    except ValueError as exc:
        duplicate_error = str(exc)

    missing_error = None
    shifted = vertices + np.array([10.0, 0.0, 0.0])
    try:
        FemCoupler(FakeFem(shifted, stable_dt=1.0)).bind(sim, 0)
    except ValueError as exc:
        missing_error = str(exc)

    explicit_duplicate_accepted = False
    try:
        FemCoupler(FakeFem(vertices, stable_dt=1.0)).bind(
            sim, 0, vertex_to_node=np.array([0, 0, 2], dtype=np.int32)
        )
        explicit_duplicate_accepted = True
    except ValueError:
        explicit_duplicate_accepted = False

    return {
        "default_duplicate_loud": duplicate_error is not None,
        "default_duplicate_error": duplicate_error,
        "default_missing_loud": missing_error is not None,
        "default_missing_error": missing_error,
        "explicit_duplicate_accepted": explicit_duplicate_accepted,
    }


def late_mesh_motion_probe():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    sim = DemSim(
        n=1,
        radius=0.01,
        mass=1.0,
        box_lo=(-10.0, -10.0, -10.0),
        box_hi=(10.0, 10.0, 10.0),
        meshes=[{"vertices": vertices.tolist(), "faces": [0, 1, 2]}],
        gravity=(0.0, 0.0, 0.0),
        device="cpu",
    )
    fem = FakeFem(vertices, stable_dt=1.0)
    coupler = FemCoupler(fem).bind(sim, 0, vertex_to_node=np.arange(3, dtype=np.int32))
    sim.register_coupler(coupler)
    before = sim.meshes[0].points.numpy().copy()
    accepted = True
    try:
        sim.set_mesh_motion(index=0, velocity=(1.0, 0.0, 0.0))
    except ValueError:
        accepted = False
    sim.step(0.1)
    wp.synchronize_device(sim.device)
    delta = float(np.linalg.norm(sim.meshes[0].points.numpy() - before))
    return {"set_mesh_motion_accepted": accepted, "mesh_delta_norm": delta}


def main():
    det = determinism_probe()
    geo = geometry_probe()
    sub = subcycle_probe()
    multi = multi_coupler_probe()
    bind = bind_mapping_probe()
    late_motion = late_mesh_motion_probe()

    print("[determinism]")
    print(f"bitwise_repeat={det['bitwise_repeat']} force_error={det['force_error']:.6e}")
    print(f"nodal=\n{det['nodal']}")

    print("\n[geometry]")
    print(f"off_plane_force_error={geo['off_plane_force_error']:.6e}")
    print(f"off_plane_moment_error={geo['off_plane_moment_error']}")
    print(f"outside_nodal_z={geo['outside_nodal_z']}")
    print(f"outside_has_negative={geo['outside_has_negative']}")
    print(f"degenerate_has_nonfinite={geo['degenerate_has_nonfinite']}")
    print(f"degenerate_force_error={geo['degenerate_force_error']:.6e}")
    print(f"degenerate_nodal=\n{geo['degenerate_nodal']}")

    print("\n[subcycle]")
    print(f"variable_dt_step_dts={sub['variable_dt_step_dts']}")
    print(f"variable_dt_stale_violation={sub['variable_dt_stale_violation']}")
    print(f"large_n_sub={sub['large_n_sub']} elapsed_s={sub['large_n_sub_elapsed_s']:.3f}")

    print("\n[multi_coupler]")
    print(f"step_calls_one_dem_step={multi['step_calls_one_dem_step']}")
    print(f"step_dts={multi['step_dts']}")
    print(f"f_ext_is_first={multi['f_ext_is_first']} f_ext_is_second={multi['f_ext_is_second']}")

    print("\n[bind_mapping]")
    print(f"default_duplicate_loud={bind['default_duplicate_loud']}")
    print(f"default_duplicate_error={bind['default_duplicate_error']}")
    print(f"default_missing_loud={bind['default_missing_loud']}")
    print(f"default_missing_error={bind['default_missing_error']}")
    print(f"explicit_duplicate_accepted={bind['explicit_duplicate_accepted']}")

    print("\n[late_mesh_motion]")
    print(f"set_mesh_motion_accepted={late_motion['set_mesh_motion_accepted']}")
    print(f"mesh_delta_norm={late_motion['mesh_delta_norm']:.6e}")

    bad = (
        not det["bitwise_repeat"]
        or geo["outside_has_negative"]
        or geo["degenerate_has_nonfinite"]
        or geo["degenerate_force_error"] > math.sqrt(14.0) * 0.99
        or sub["variable_dt_stale_violation"]
        or multi["step_calls_one_dem_step"] != 1
        or bind["explicit_duplicate_accepted"]
        or late_motion["mesh_delta_norm"] != 0.0
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
