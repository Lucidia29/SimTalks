"""Adversarial repros for simtalks.solid.fem_explicit F0 review.

Run from repo root:
    python loop_fem/work/codex_F0_kernel_repros.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.solid import FemSolid
from simtalks.solid.fem_explicit import _min_altitude, _tet_grad_volume
from scripts.fem_ref import distorted_cube


def _lame(E: float, nu: float) -> tuple[float, float]:
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def _single_tet_true_dt(nodes: np.ndarray, E: float, nu: float, rho: float) -> tuple[float, float]:
    """Return (h/cd estimate, true central-difference dtcrit) for one Tet4."""
    grad, vol = _tet_grad_volume(nodes)
    mu, lam = _lame(E, nu)
    stiff = np.zeros((12, 12), dtype=np.float64)
    for a in range(4):
        for i in range(3):
            u = np.zeros((4, 3), dtype=np.float64)
            u[a, i] = 1.0
            grad_u = np.einsum("bi,bj->ij", u, grad)
            eps = 0.5 * (grad_u + grad_u.T)
            sig = lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps
            fe = vol * np.einsum("ij,aj->ai", sig, grad)
            stiff[:, 3 * a + i] = fe.reshape(-1)

    mass = np.repeat(rho * vol / 4.0, 12)
    mass_scaled = stiff / np.sqrt(np.outer(mass, mass))
    eig = np.linalg.eigvalsh(0.5 * (mass_scaled + mass_scaled.T))
    true_dt = 2.0 / math.sqrt(float(np.max(eig)))

    h = _min_altitude(nodes, vol)
    cd = math.sqrt((lam + 2.0 * mu) / rho)
    return h / cd, true_dt


def stable_dt_repro() -> None:
    print("\n[1] stable_dt default safety=0.9 can be unstable")
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    elems = np.array([[0, 1, 2, 3]], dtype=np.int64)
    E, nu, rho = 1.0, 0.25, 1.0
    est_dt, true_dt = _single_tet_true_dt(nodes, E, nu, rho)
    print(f"  h/cd estimate={est_dt:.9e}, true dtcrit={true_dt:.9e}, ratio={est_dt/true_dt:.6f}")

    rng = np.random.default_rng(0)
    disp = 1.0e-5 * rng.normal(size=nodes.shape)
    disp -= disp.mean(axis=0)

    for safety in (0.5, 0.9):
        fem = FemSolid(nodes, elems, E=E, nu=nu, rho=rho, device="cpu")
        fem.set_state(x=nodes + disp, v=np.zeros_like(nodes))
        dt = fem.stable_dt(safety=safety)
        e0 = fem.total_energy_sync(dt)
        emax = e0
        nonfinite_step = None
        for step in range(500):
            fem.step(dt)
            e = fem.total_energy_sync(dt)
            if not np.isfinite(e):
                nonfinite_step = step
                break
            emax = max(emax, e)
        status = f"nonfinite at step {nonfinite_step}" if nonfinite_step is not None else "finite"
        print(f"  safety={safety:.1f}, dt={dt:.9e}, emax/e0={emax/e0:.3e}, {status}")


def bc_repro() -> None:
    print("\n[2] BC setter order/state-machine issues")
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    elems = np.array([[0, 1, 2, 3]], dtype=np.int64)

    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu", fixed_nodes=[0])
    disp = np.zeros_like(nodes)
    disp[0] = [0.2, 0.0, 0.0]
    fem.set_displacement(disp)
    fem.step(1.0e-3)
    print(f"  fixed + set_displacement -> node0 pos {fem.positions()[0]}, disp {fem.node_disp(0)}")

    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu", fixed_nodes=[0])
    fem.set_driven_velocity([0], [1.0, 0.0, 0.0])
    fem.step(0.1)
    print(f"  fixed + set_driven_velocity -> node0 pos {fem.positions()[0]}, vel {fem.velocities()[0]}")

    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu")
    fem.set_driven_velocity([0], [1.0, 0.0, 0.0])
    fem.set_velocity(np.zeros_like(nodes))
    fem.step(0.1)
    print(f"  driven then set_velocity -> node0 pos {fem.positions()[0]}, vel {fem.velocities()[0]}")

    fem = FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu")
    fem.set_driven_velocity([-1], [1.0, 0.0, 0.0])
    fem.step(0.1)
    print(f"  set_driven_velocity([-1]) -> last node pos {fem.positions()[-1]}, vel {fem.velocities()[-1]}")


def rigid_translation_repro() -> None:
    print("\n[3] Large rigid translation creates nonzero fp32 pseudo-strain")
    mesh = distorted_cube()
    for shift in (0.0, 1.0, 1.0e3, 1.0e6):
        fem = FemSolid(mesh.nodes, mesh.elements, E=17.0, nu=0.21, rho=2.5, device="cpu")
        fem.set_state(x=mesh.nodes + np.array([shift, shift, shift]), v=np.zeros_like(mesh.nodes))
        stress = fem.element_stresses().astype(np.float64)
        fint = fem.internal_force().astype(np.float64)
        print(
            "  shift={:.0e}, max|sigma|={:.6e}, max|f_int|={:.6e}, interior|f|={:.6e}".format(
                shift,
                np.max(np.linalg.norm(stress, axis=(1, 2))),
                np.max(np.linalg.norm(fint, axis=1)),
                np.linalg.norm(fint[mesh.interior_nodes]),
            )
        )


def determinism_probe() -> None:
    print("\n[4] Determinism probe (CPU)")
    mesh = distorted_cube()
    gradient = np.array(
        [[0.013, -0.007, 0.004], [0.005, -0.011, 0.006], [-0.003, 0.008, 0.009]],
        dtype=np.float64,
    )
    fem = FemSolid(mesh.nodes, mesh.elements, E=17.0, nu=0.21, rho=2.5, device="cpu")
    fem.set_state(x=mesh.nodes + mesh.nodes @ gradient.T, v=np.zeros_like(mesh.nodes))
    forces = [fem.internal_force().copy() for _ in range(5)]
    print(f"  repeated internal_force bitwise: {all(np.array_equal(forces[0], f) for f in forces[1:])}")

    runs = []
    for _ in range(3):
        fem = FemSolid(mesh.nodes, mesh.elements, E=17.0, nu=0.21, rho=2.5, device="cpu")
        fem.set_state(x=mesh.nodes + mesh.nodes @ gradient.T, v=np.zeros_like(mesh.nodes))
        dt = fem.stable_dt(safety=0.2)
        for _ in range(10):
            fem.step(dt)
        runs.append((fem.positions().copy(), fem.velocities().copy(), fem.internal_force().copy()))
    print(f"  rerun positions bitwise: {all(np.array_equal(runs[0][0], r[0]) for r in runs[1:])}")
    print(f"  rerun velocities bitwise: {all(np.array_equal(runs[0][1], r[1]) for r in runs[1:])}")
    print(f"  rerun f_int bitwise: {all(np.array_equal(runs[0][2], r[2]) for r in runs[1:])}")


def input_validation_probe() -> None:
    print("\n[5] Degenerate/material input validation")
    good_nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    probes = [
        ("orphan", np.vstack([good_nodes, [2.0, 2.0, 2.0]]), np.array([[0, 1, 2, 3]])),
        ("repeat-node", good_nodes, np.array([[0, 1, 1, 3]])),
        ("coplanar", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float), np.array([[0, 1, 2, 3]])),
        ("out-of-range", good_nodes, np.array([[0, 1, 2, 4]])),
    ]
    for name, nodes, elems in probes:
        try:
            FemSolid(nodes, elems, E=1.0, nu=0.0, rho=1.0, device="cpu")
            print(f"  {name}: no error")
        except Exception as exc:  # noqa: BLE001 - this is a probe script
            print(f"  {name}: {type(exc).__name__}: {exc}")

    for name, kwargs in [
        ("E<0", {"E": -1.0, "nu": 0.0, "rho": 1.0}),
        ("nu=0.5", {"E": 1.0, "nu": 0.5, "rho": 1.0}),
        ("rho=0", {"E": 1.0, "nu": 0.0, "rho": 0.0}),
    ]:
        try:
            fem = FemSolid(good_nodes, np.array([[0, 1, 2, 3]]), device="cpu", **kwargs)
            print(f"  {name}: no error, stable_dt={fem.stable_dt()}")
        except Exception as exc:  # noqa: BLE001 - this is a probe script
            print(f"  {name}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    stable_dt_repro()
    bc_repro()
    rigid_translation_repro()
    determinism_probe()
    input_validation_probe()
