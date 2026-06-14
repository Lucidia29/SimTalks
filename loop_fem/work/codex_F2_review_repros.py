"""Adversarial probes for F2 FemCoupler review.

Run from repo root:
    python loop_fem/work/codex_F2_review_repros.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.coupling.particle_fem import FemCoupler, _fem_to_skin
from simtalks.sim import DemSim
from simtalks.solid import FemSolid
from scripts.fem_coupling_ref import column_mesh


DEV = "cpu"


def _scene(base: float = 0.0, *, f2: bool = True):
    col = column_mesh(
        width_x=0.04,
        width_z=0.04,
        height=0.08,
        nx=2,
        ny=2,
        nz=2,
        top_y=0.0,
    )
    shift = np.array([base + 0.00321, base - 0.00234, base + 0.00456],
                     dtype=np.float64)
    nodes = col.nodes.astype(np.float64) + shift
    mesh = {
        "vertices": nodes[col.vertex_to_node].astype(float).tolist(),
        "faces": col.top_faces_local.reshape(-1).astype(int).tolist(),
    }
    sim = DemSim(
        n=1,
        radius=1.0e-3,
        mass=1.0e-6,
        box_lo=(-1.0e9, -1.0e9, -1.0e9),
        box_hi=(1.0e9, 1.0e9, 1.0e9),
        meshes=[mesh],
        gravity=(0.0, 0.0, 0.0),
        device=DEV,
    )
    fem = FemSolid(
        nodes,
        col.elements.astype(np.int32),
        E=1.0e5,
        nu=0.0,
        rho=1000.0,
        fixed_nodes=col.bottom_nodes.astype(np.int32),
        device=DEV,
    )
    cpl = FemCoupler(fem, bidirectional=f2).bind(
        sim, 0, vertex_to_node=col.vertex_to_node.astype(np.int32)
    )
    return col, nodes, sim, fem, cpl


def origin_precision_probe():
    print("[origin_precision_zero_deformation]")
    for base in (0.0, 1.0e3, 1.0e4, 1.0e5):
        col, _, sim, fem, cpl = _scene(base=base, f2=True)
        before = sim.meshes[0].points.numpy().copy()
        wp.launch(
            _fem_to_skin,
            dim=cpl._n_vert,
            device=DEV,
            inputs=[fem.x, cpl._v2n, cpl._origin_vec, sim.meshes[0].points],
        )
        after = sim.meshes[0].points.numpy().copy()
        expected = fem.positions()[col.vertex_to_node]
        print(
            f"base={base:.0e} "
            f"max_drift_vs_initial={np.max(np.abs(after - before)):.9g} "
            f"max_err_vs_fem_positions={np.max(np.abs(after - expected)):.9g}"
        )


def mode_switch_probe():
    print("\n[mode_switch_rebind]")
    col, _, sim, fem, cpl = _scene(base=0.0, f2=True)
    print(f"after_f2_bind owned_meshes={cpl.owned_meshes}")
    cpl.bidirectional = False
    cpl.bind(sim, 0, vertex_to_node=col.vertex_to_node.astype(np.int32))
    print(
        "after_toggle_false_rebind "
        f"bidirectional={cpl.bidirectional} owned_meshes={cpl.owned_meshes}"
    )
    sim.register_coupler(cpl)
    print(f"mesh_driven_after_register={sim._mesh_driven[0]}")


def surface_velocity_probe():
    print("\n[surface_velocity_table]")
    col, _, sim, fem, cpl = _scene(base=0.0, f2=True)
    fem.set_driven_velocity(col.vertex_to_node.astype(np.int32), (0.0, -0.25, 0.0))
    sim.register_coupler(cpl)
    before = sim.meshes[0].points.numpy().copy()
    dt = 1.0e-3
    cpl.update(sim, dt)
    after = sim.meshes[0].points.numpy().copy()
    finite_difference_velocity = np.mean((after - before) / dt, axis=0)
    velocity_table = sim._mesh_vels.numpy()[0]
    print(f"finite_difference_skin_velocity={finite_difference_velocity}")
    print(f"sim_mesh_velocity_row={velocity_table}")


def late_motion_probe():
    print("\n[late_motion_guard]")
    _, _, sim, _, cpl = _scene(base=0.0, f2=True)
    sim.register_coupler(cpl)
    try:
        sim.set_mesh_motion(index=0, velocity=(1.0, 0.0, 0.0))
        after_register = "accepted"
    except Exception as exc:  # noqa: BLE001 - review probe wants exact behavior
        after_register = f"rejected:{type(exc).__name__}"
    print(f"set_mesh_motion_after_register={after_register}")

    _, _, sim2, _, cpl2 = _scene(base=0.0, f2=True)
    sim2.set_mesh_motion(index=0, velocity=(1.0, 0.0, 0.0))
    try:
        sim2.register_coupler(cpl2)
        before_register = "accepted"
    except Exception as exc:  # noqa: BLE001
        before_register = f"rejected:{type(exc).__name__}"
    print(f"set_mesh_motion_before_register_then_register={before_register}")


def deterministic_writeback_probe():
    print("\n[deterministic_writeback_refit]")
    _, _, sim, fem, cpl = _scene(base=0.0, f2=True)
    disp = np.zeros((fem.n_node, 3), dtype=np.float64)
    disp[cpl._v2n.numpy(), 1] = -1.0e-3
    fem.set_displacement(disp)
    initial = sim.meshes[0].points.numpy().copy()
    outputs = []
    for _ in range(5):
        sim.meshes[0].points = wp.array(initial, dtype=wp.vec3, device=DEV)
        wp.launch(
            _fem_to_skin,
            dim=cpl._n_vert,
            device=DEV,
            inputs=[fem.x, cpl._v2n, cpl._origin_vec, sim.meshes[0].points],
        )
        sim.meshes[0].refit()
        outputs.append(sim.meshes[0].points.numpy().tobytes())
    print(f"five_repeated_outputs_bitwise_identical={len(set(outputs)) == 1}")


def main():
    wp.init()
    origin_precision_probe()
    mode_switch_probe()
    surface_velocity_probe()
    late_motion_probe()
    deterministic_writeback_probe()


if __name__ == "__main__":
    main()
