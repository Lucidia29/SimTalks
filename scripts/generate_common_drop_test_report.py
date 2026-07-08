"""Generate a three-case electronic-product drop-test report.

The report is intentionally based on the current SimTalks DropStudy v0 solver:
single elastic proxy body, rigid target plane, and explicit contact dynamics.
It is a reproducible baseline for solver and Agent delivery plumbing, not a
certified Lenovo or LS-DYNA correlation report.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import sys
import time
from typing import Iterable
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.solid import FemSolid
from simtalks.solid.drop_study import (
    DropCase,
    RigidPlaneTarget,
    impact_velocity_from_height,
    rigid_plane_contact,
    steel_plate_target,
    von_mises_stress,
)
from scripts.drop_agent_loop import _rotation_from_to, proxy_laptop_mesh


G0 = 9.81
FIGURE_DPI = 180
PRIMARY_MESH_CELLS = (8, 6, 2)
PRIMARY_SAFETY = 0.35
CONTACT_DURATION_THRESHOLD_FRACTION = 0.01
PDF_FONT_NAME = "SimTalksCJK"
PDF_FONT_PATH = Path("C:/Windows/Fonts/msyh.ttc")


@dataclass(frozen=True)
class CommonDropSpec:
    case_id: str
    name_cn: str
    orientation_cn: str
    local_impact_vector: tuple[float, float, float]
    drop_height_m: float
    surface: str
    duration_s: float = 6.0e-3


@dataclass(frozen=True)
class Snapshot:
    time_s: float
    positions: np.ndarray
    velocities: np.ndarray
    elem_von_mises: np.ndarray
    contact_force_N: float
    penetration_m: float
    active_contact_nodes: int


def common_specs() -> list[CommonDropSpec]:
    return [
        CommonDropSpec(
            case_id="case_01_bottom_face",
            name_cn="底面平面跌落",
            orientation_cn="底面先着地",
            local_impact_vector=(0.0, 0.0, -1.0),
            drop_height_m=0.30,
            surface="steel_plate",
        ),
        CommonDropSpec(
            case_id="case_02_front_bottom_edge",
            name_cn="前下长边跌落",
            orientation_cn="前下棱边先着地",
            local_impact_vector=(0.0, 1.0, -1.0),
            drop_height_m=0.30,
            surface="steel_plate",
        ),
        CommonDropSpec(
            case_id="case_03_right_front_bottom_corner",
            name_cn="右前下角跌落",
            orientation_cn="右前下角先着地",
            local_impact_vector=(1.0, 1.0, -1.0),
            drop_height_m=0.30,
            surface="steel_plate",
        ),
    ]


def target_from_name(name: str) -> RigidPlaneTarget:
    if name == "steel_plate":
        return steel_plate_target()
    raise ValueError(f"unsupported surface {name!r}")


def make_oriented_proxy_fem(
    impact_vector: Iterable[float],
    *,
    length: float = 0.30,
    width: float = 0.20,
    thickness: float = 0.018,
    nx: int = 8,
    ny: int = 6,
    nz: int = 2,
) -> tuple[FemSolid, np.ndarray, np.ndarray]:
    nodes, elems = proxy_laptop_mesh(
        length=length, width=width, thickness=thickness, nx=nx, ny=ny, nz=nz)
    centered = nodes - np.mean(nodes, axis=0)
    rot = _rotation_from_to(impact_vector, (0.0, 0.0, -1.0))
    oriented = centered @ rot.T
    oriented[:, 2] -= np.min(oriented[:, 2])
    oriented[:, 2] += 1.0e-9
    fem = FemSolid(
        oriented,
        elems,
        E=2.0e9,
        nu=0.30,
        rho=1200.0,
        device="cpu",
        global_damping=0.0,
    )
    return fem, oriented.astype(np.float64), elems.astype(np.int64)


def recommended_contact_dt(
    masses: np.ndarray, target: RigidPlaneTarget, safety: float) -> float:
    m_min = float(np.min(np.asarray(masses, dtype=np.float64)))
    if m_min <= 0.0:
        raise ValueError("all nodal masses must be positive")
    return float(safety) * math.sqrt(m_min / target.stiffness)


def run_drop_with_snapshots(
    fem: FemSolid,
    case: DropCase,
    *,
    record_interval: int = 1,
) -> dict[str, object]:
    target = case.target
    speed = case.impact_speed()
    fem.set_velocity(
        np.broadcast_to(-target.normal_array * speed, (fem.n_node, 3)).copy())

    masses = fem.m_node.numpy().astype(np.float64)
    step_dt = min(
        float(fem.stable_dt(safety=case.safety)),
        recommended_contact_dt(masses, target, case.safety),
    )
    n_steps = int(math.ceil(case.duration_s / step_dt))
    gravity = np.asarray(case.gravity, dtype=np.float64)
    prev_v = fem.velocities().astype(np.float64)

    histories: dict[str, list[float | int]] = {
        "time_s": [],
        "contact_force_N": [],
        "penetration_m": [],
        "max_von_mises_Pa": [],
        "kinetic_energy_J": [],
        "strain_energy_J": [],
        "peak_acceleration_mps2": [],
        "active_contact_nodes": [],
    }

    peak_contact = -1.0
    peak_vm = -1.0
    peak_acc = 0.0
    max_penetration = 0.0
    peak_contact_snapshot: Snapshot | None = None
    peak_vm_snapshot: Snapshot | None = None

    def sample(t: float, vel_prev: np.ndarray) -> tuple[Snapshot, float]:
        pos = fem.positions().astype(np.float64)
        vel = fem.velocities().astype(np.float64)
        contact = rigid_plane_contact(pos, vel, target)
        elem_vm = von_mises_stress(fem.element_stresses()).astype(np.float64)
        force_norm = float(np.linalg.norm(contact.total_force))
        acc = float(np.max(np.linalg.norm((vel - vel_prev) / step_dt, axis=1)))
        snap = Snapshot(
            time_s=t,
            positions=pos.copy(),
            velocities=vel.copy(),
            elem_von_mises=elem_vm.copy(),
            contact_force_N=force_norm,
            penetration_m=float(contact.max_penetration),
            active_contact_nodes=int(contact.active_nodes),
        )
        return snap, acc

    for step in range(n_steps):
        t = step * step_dt
        snap, acc = sample(t, prev_v)
        vm = float(np.max(snap.elem_von_mises))
        max_penetration = max(max_penetration, snap.penetration_m)
        peak_acc = max(peak_acc, acc)
        if snap.contact_force_N > peak_contact:
            peak_contact = snap.contact_force_N
            peak_contact_snapshot = snap
        if vm > peak_vm:
            peak_vm = vm
            peak_vm_snapshot = snap

        if step % record_interval == 0:
            histories["time_s"].append(t)
            histories["contact_force_N"].append(snap.contact_force_N)
            histories["penetration_m"].append(snap.penetration_m)
            histories["max_von_mises_Pa"].append(vm)
            histories["kinetic_energy_J"].append(float(fem.kinetic_energy()))
            histories["strain_energy_J"].append(float(fem.strain_energy()))
            histories["peak_acceleration_mps2"].append(acc)
            histories["active_contact_nodes"].append(snap.active_contact_nodes)

        pos = fem.positions().astype(np.float64)
        vel = fem.velocities().astype(np.float64)
        contact = rigid_plane_contact(pos, vel, target)
        f_ext = masses[:, None] * gravity[None, :] + contact.forces
        prev_v = vel
        fem.step(step_dt, f_ext=f_ext.astype(np.float32))

    final_snap, final_acc = sample(n_steps * step_dt, prev_v)
    final_vm = float(np.max(final_snap.elem_von_mises))
    max_penetration = max(max_penetration, final_snap.penetration_m)
    peak_acc = max(peak_acc, final_acc)
    if final_snap.contact_force_N > peak_contact:
        peak_contact = final_snap.contact_force_N
        peak_contact_snapshot = final_snap
    if final_vm > peak_vm:
        peak_vm = final_vm
        peak_vm_snapshot = final_snap

    histories["time_s"].append(final_snap.time_s)
    histories["contact_force_N"].append(final_snap.contact_force_N)
    histories["penetration_m"].append(final_snap.penetration_m)
    histories["max_von_mises_Pa"].append(final_vm)
    histories["kinetic_energy_J"].append(float(fem.kinetic_energy()))
    histories["strain_energy_J"].append(float(fem.strain_energy()))
    histories["peak_acceleration_mps2"].append(final_acc)
    histories["active_contact_nodes"].append(final_snap.active_contact_nodes)

    assert peak_contact_snapshot is not None
    assert peak_vm_snapshot is not None

    return {
        "dt_s": step_dt,
        "steps": n_steps,
        "histories": {
            key: np.asarray(value, dtype=np.float64)
            for key, value in histories.items()
        },
        "peak_contact_force_N": float(peak_contact),
        "peak_contact_time_s": float(peak_contact_snapshot.time_s),
        "peak_von_mises_Pa": float(peak_vm),
        "peak_von_mises_time_s": float(peak_vm_snapshot.time_s),
        "peak_acceleration_mps2": float(peak_acc),
        "max_penetration_m": float(max_penetration),
        "final_kinetic_energy_J": float(fem.kinetic_energy()),
        "final_strain_energy_J": float(fem.strain_energy()),
        "peak_contact_snapshot": peak_contact_snapshot,
        "peak_vm_snapshot": peak_vm_snapshot,
        "final_snapshot": final_snap,
    }


def boundary_faces(elems: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    face_locals = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    seen: dict[tuple[int, int, int], list[object]] = {}
    for elem_id, tet in enumerate(np.asarray(elems, dtype=np.int64)):
        for local in face_locals:
            face = tuple(int(tet[i]) for i in local)
            key = tuple(sorted(face))
            if key not in seen:
                seen[key] = [1, face, elem_id]
            else:
                seen[key][0] = int(seen[key][0]) + 1
    faces = []
    owner_elems = []
    for count, face, elem_id in seen.values():
        if int(count) == 1:
            faces.append(face)
            owner_elems.append(elem_id)
    return np.asarray(faces, dtype=np.int64), np.asarray(owner_elems, dtype=np.int64)


def set_axes_equal(ax, points: np.ndarray) -> None:
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * float(np.max(maxs - mins))
    radius = max(radius, 1.0e-6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def plot_surface_cloud(
    *,
    initial_positions: np.ndarray,
    snapshot: Snapshot,
    elems: np.ndarray,
    values: np.ndarray,
    value_kind: str,
    title: str,
    units: str,
    path: Path,
    cmap: str,
    deformation_scale: float = 8.0,
) -> None:
    faces, owner_elems = boundary_faces(elems)
    disp = snapshot.positions - initial_positions
    deformed = initial_positions + deformation_scale * disp
    verts = [deformed[face] for face in faces]

    if value_kind == "nodal":
        face_values = np.mean(values[faces], axis=1)
    elif value_kind == "element":
        face_values = values[owner_elems]
    else:
        raise ValueError(f"unsupported value_kind {value_kind!r}")

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    collection = Poly3DCollection(
        verts,
        linewidths=0.18,
        edgecolors=(0.08, 0.08, 0.08, 0.22),
        alpha=1.0,
    )
    collection.set_array(face_values)
    collection.set_cmap(cmap)
    vmax = float(np.max(face_values)) if face_values.size else 1.0
    collection.set_clim(0.0, max(vmax, 1.0e-12))
    ax.add_collection3d(collection)
    set_axes_equal(ax, deformed)
    ax.view_init(elev=24, azim=-54)
    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.set_title(title, fontsize=10)
    colorbar = fig.colorbar(collection, ax=ax, shrink=0.72, pad=0.08)
    colorbar.set_label(units)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_histories(case_id: str, histories: dict[str, np.ndarray],
                   path: Path, *, mass_kg: float) -> None:
    t_ms = histories["time_s"] * 1.0e3
    force_kN = histories["contact_force_N"] / 1.0e3
    vm_MPa = histories["max_von_mises_Pa"] / 1.0e6
    decel_g = histories["contact_force_N"] / (float(mass_kg) * G0)

    fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.0), sharex=True)
    axes[0].plot(t_ms, force_kN, color="#2563eb", linewidth=1.5)
    axes[0].set_ylabel("Contact force / kN")
    axes[0].grid(True, alpha=0.28)

    axes[1].plot(t_ms, vm_MPa, color="#dc2626", linewidth=1.5)
    axes[1].set_ylabel("Max von Mises / MPa")
    axes[1].grid(True, alpha=0.28)

    axes[2].plot(t_ms, decel_g, color="#16a34a", linewidth=1.5)
    axes[2].set_ylabel("Equivalent COM decel. / g")
    axes[2].set_xlabel("Time / ms")
    axes[2].grid(True, alpha=0.28)

    fig.suptitle(f"{case_id} response histories", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def metric_summary(
    *,
    spec: CommonDropSpec,
    run: dict[str, object],
    initial_positions: np.ndarray,
    mass_kg: float,
    node_count: int,
    element_count: int,
) -> dict[str, object]:
    peak_contact_snapshot = run["peak_contact_snapshot"]
    assert isinstance(peak_contact_snapshot, Snapshot)
    peak_disp = np.linalg.norm(
        peak_contact_snapshot.positions - initial_positions, axis=1)
    histories = run["histories"]
    assert isinstance(histories, dict)
    contact_metrics = contact_history_metrics(histories)
    return {
        "case_id": spec.case_id,
        "name_cn": spec.name_cn,
        "orientation_cn": spec.orientation_cn,
        "surface": spec.surface,
        "drop_height_m": spec.drop_height_m,
        "impact_velocity_mps": impact_velocity_from_height(spec.drop_height_m),
        "duration_s": spec.duration_s,
        "dt_s": run["dt_s"],
        "steps": run["steps"],
        "body_mass_kg": mass_kg,
        "node_count": node_count,
        "element_count": element_count,
        "peak_contact_force_N": run["peak_contact_force_N"],
        "peak_contact_time_s": run["peak_contact_time_s"],
        "max_penetration_m": run["max_penetration_m"],
        "peak_acceleration_mps2": run["peak_acceleration_mps2"],
        "peak_equivalent_com_deceleration_g": (
            float(run["peak_contact_force_N"]) / (mass_kg * G0)
        ),
        "peak_von_mises_Pa": run["peak_von_mises_Pa"],
        "peak_von_mises_time_s": run["peak_von_mises_time_s"],
        "max_nodal_displacement_at_peak_contact_m": float(np.max(peak_disp)),
        "active_contact_nodes_at_peak_contact": (
            peak_contact_snapshot.active_contact_nodes
        ),
        "contact_impulse_Ns": contact_metrics["contact_impulse_Ns"],
        "contact_duration_s": contact_metrics["contact_duration_s"],
        "mean_contact_force_N": contact_metrics["mean_contact_force_N"],
        "duration_force_threshold_fraction": (
            contact_metrics["duration_force_threshold_fraction"]
        ),
        "final_kinetic_energy_J": run["final_kinetic_energy_J"],
        "final_strain_energy_J": run["final_strain_energy_J"],
        "finite": bool(
            np.isfinite([
                run["peak_contact_force_N"],
                run["max_penetration_m"],
                run["peak_acceleration_mps2"],
                run["peak_von_mises_Pa"],
                run["final_kinetic_energy_J"],
                run["final_strain_energy_J"],
            ]).all()
        ),
        "history_sample_count": int(len(histories["time_s"])),
    }


def relative_error(value: float, reference: float) -> float:
    return abs(float(value) - float(reference)) / max(abs(float(reference)), 1.0e-30)


def contact_history_metrics(histories: dict[str, np.ndarray]) -> dict[str, float]:
    t = np.asarray(histories["time_s"], dtype=np.float64)
    force = np.asarray(histories["contact_force_N"], dtype=np.float64)
    if t.size < 2:
        return {
            "contact_impulse_Ns": 0.0,
            "contact_duration_s": 0.0,
            "mean_contact_force_N": 0.0,
        }
    impulse = float(np.trapezoid(force, t))
    threshold = max(
        1.0e-12,
        CONTACT_DURATION_THRESHOLD_FRACTION * float(np.max(force)),
    )
    active = np.flatnonzero(force > threshold)
    if active.size >= 2:
        duration = float(t[active[-1]] - t[active[0]])
    else:
        duration = 0.0
    mean_force = impulse / duration if duration > 0.0 else 0.0
    return {
        "contact_impulse_Ns": impulse,
        "contact_duration_s": duration,
        "mean_contact_force_N": mean_force,
        "duration_force_threshold_fraction": CONTACT_DURATION_THRESHOLD_FRACTION,
    }


def kelvin_voigt_reference(
    *,
    mass_kg: float,
    impact_velocity_mps: float,
    stiffness_Npm: float,
    damping_NsPm: float,
    gravity_mps2: float = G0,
) -> dict[str, float]:
    """Single-DOF translating rigid body against Kelvin-Voigt contact."""

    m = float(mass_kg)
    v0 = float(impact_velocity_mps)
    k = float(stiffness_Npm)
    c = float(damping_NsPm)
    if m <= 0.0 or k <= 0.0:
        raise ValueError("mass and stiffness must be positive")
    dt = min(2.0e-7, max(1.0e-9, math.sqrt(m / k) / 400.0))
    t_max = max(0.02, 20.0 * math.sqrt(m / k))

    penetration = 0.0
    velocity = v0
    time_s = 0.0
    peak_force = c * max(velocity, 0.0)
    max_penetration = penetration
    impulse = 0.0
    previous_force = peak_force
    previous_time = 0.0
    contact_started = False
    contact_end = 0.0

    def acceleration(x: float, v: float) -> float:
        force = k * max(x, 0.0)
        if v > 0.0:
            force += c * v
        return gravity_mps2 - force / m

    while time_s < t_max:
        contact_force = k * max(penetration, 0.0)
        if velocity > 0.0:
            contact_force += c * velocity
        peak_force = max(peak_force, contact_force)
        max_penetration = max(max_penetration, penetration)
        impulse += 0.5 * (previous_force + contact_force) * (
            time_s - previous_time)
        previous_force = contact_force
        previous_time = time_s

        if penetration > 0.0 or contact_force > 0.0:
            contact_started = True
        if contact_started and penetration <= 0.0 and velocity < 0.0 and time_s > 0.0:
            contact_end = time_s
            break

        a0 = acceleration(penetration, velocity)
        velocity_mid = velocity + 0.5 * dt * a0
        penetration_mid = penetration + 0.5 * dt * velocity
        a_mid = acceleration(penetration_mid, velocity_mid)
        velocity += dt * a_mid
        penetration += dt * velocity_mid
        time_s += dt

    if contact_end <= 0.0:
        contact_end = time_s
    return {
        "peak_force_N": float(peak_force),
        "max_penetration_m": float(max_penetration),
        "contact_duration_s": float(contact_end),
        "contact_impulse_Ns": float(impulse),
    }


def theoretical_reference_summary(
    *,
    spec: CommonDropSpec,
    summary: dict[str, object],
    initial_positions: np.ndarray,
    target: RigidPlaneTarget,
) -> dict[str, object]:
    mass = float(summary["body_mass_kg"])
    v = impact_velocity_from_height(spec.drop_height_m)
    contact_nodes = int(np.count_nonzero(
        np.abs(initial_positions[:, 2] - np.min(initial_positions[:, 2])) <= 1.0e-7
    ))
    effective_stiffness = contact_nodes * float(target.stiffness)
    effective_damping = contact_nodes * float(target.damping)
    kv = kelvin_voigt_reference(
        mass_kg=mass,
        impact_velocity_mps=v,
        stiffness_Npm=effective_stiffness,
        damping_NsPm=effective_damping,
    )
    return {
        "case_id": spec.case_id,
        "impact_velocity_mps": v,
        "input_energy_J": mass * G0 * spec.drop_height_m,
        "minimum_stop_impulse_Ns": mass * v,
        "initial_contact_node_count": contact_nodes,
        "effective_contact_stiffness_Npm": effective_stiffness,
        "effective_contact_damping_NsPm": effective_damping,
        "kv_peak_force_N": kv["peak_force_N"],
        "kv_max_penetration_m": kv["max_penetration_m"],
        "kv_contact_duration_s": kv["contact_duration_s"],
        "kv_contact_impulse_Ns": kv["contact_impulse_Ns"],
        "force_relative_error": relative_error(
            float(summary["peak_contact_force_N"]), kv["peak_force_N"]),
        "penetration_relative_error": relative_error(
            float(summary["max_penetration_m"]), kv["max_penetration_m"]),
        "impulse_relative_error": relative_error(
            float(summary["contact_impulse_Ns"]), mass * v),
    }


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}"


def write_report(
    *,
    out_dir: Path,
    summaries: list[dict[str, object]],
    theoretical_references: list[dict[str, object]],
    figure_relpaths: dict[str, dict[str, str]],
    mesh_dims_m: tuple[float, float, float],
    sources: list[tuple[str, str]],
    literature_rows: list[list[str]],
) -> Path:
    report_path = out_dir / "common_drop_test_report.md"
    body_mass = float(summaries[0]["body_mass_kg"])
    node_count = int(summaries[0]["node_count"])
    element_count = int(summaries[0]["element_count"])
    dims = " x ".join(f"{v:.3f}" for v in mesh_dims_m)

    case_rows = []
    for item in summaries:
        case_rows.append([
            str(item["case_id"]),
            str(item["name_cn"]),
            str(item["orientation_cn"]),
            f'{float(item["drop_height_m"]):.2f}',
            str(item["surface"]),
            f'{float(item["impact_velocity_mps"]):.3f}',
        ])

    result_rows = []
    for item in summaries:
        result_rows.append([
            str(item["case_id"]),
            f'{float(item["peak_contact_force_N"]) / 1.0e3:.3f}',
            f'{float(item["peak_contact_time_s"]) * 1.0e3:.3f}',
            f'{float(item["max_penetration_m"]) * 1.0e3:.3f}',
            f'{float(item["peak_equivalent_com_deceleration_g"]):.2f}',
            f'{float(item["peak_von_mises_Pa"]) / 1.0e6:.3f}',
            f'{float(item["peak_von_mises_time_s"]) * 1.0e3:.3f}',
            f'{float(item["max_nodal_displacement_at_peak_contact_m"]) * 1.0e3:.3f}',
            str(item["finite"]),
        ])

    theory_by_case = {
        str(item["case_id"]): item for item in theoretical_references
    }
    theory_rows = []
    for item in summaries:
        ref = theory_by_case[str(item["case_id"])]
        theory_rows.append([
            str(item["case_id"]),
            str(ref["initial_contact_node_count"]),
            f'{float(item["impact_velocity_mps"]):.3f}',
            f'{float(ref["input_energy_J"]):.3f}',
            f'{float(item["contact_impulse_Ns"]):.3f}',
            f'{float(ref["minimum_stop_impulse_Ns"]):.3f}',
            f'{100.0 * float(ref["impulse_relative_error"]):.1f}%',
            f'{float(item["peak_contact_force_N"]) / 1.0e3:.3f}',
            f'{float(ref["kv_peak_force_N"]) / 1.0e3:.3f}',
            f'{100.0 * float(ref["force_relative_error"]):.1f}%',
            f'{float(item["max_penetration_m"]) * 1.0e3:.3f}',
            f'{float(ref["kv_max_penetration_m"]) * 1.0e3:.3f}',
            f'{100.0 * float(ref["penetration_relative_error"]):.1f}%',
        ])

    source_lines = "\n".join(f"- [{label}]({url})" for label, url in sources)
    case_sections = []
    for item in summaries:
        figs = figure_relpaths[str(item["case_id"])]
        case_sections.append(f"""
## {item["case_id"]} - {item["name_cn"]}

- 姿态：{item["orientation_cn"]}
- 峰值接触力：{float(item["peak_contact_force_N"]) / 1.0e3:.3f} kN，发生在 {float(item["peak_contact_time_s"]) * 1.0e3:.3f} ms
- 最大侵入量：{float(item["max_penetration_m"]) * 1.0e3:.3f} mm
- 等效整机 COM 减速度：{float(item["peak_equivalent_com_deceleration_g"]):.2f} g
- 峰值 von Mises：{float(item["peak_von_mises_Pa"]) / 1.0e6:.3f} MPa，发生在 {float(item["peak_von_mises_time_s"]) * 1.0e3:.3f} ms

![{item["case_id"]} displacement cloud]({figs["displacement"]})

![{item["case_id"]} von Mises cloud]({figs["stress"]})

![{item["case_id"]} histories]({figs["history"]})
""".strip())

    text = f"""# 三个常见电子产品跌落测试算例报告

生成日期：{date.today().isoformat()}

## 结论先行

本报告已经基于 SimTalks 当前显式动力学 DropStudy 求解器，跑通三类常见跌落姿态：平面、棱边、角。输出包括求解数值、峰值接触时刻位移云图、峰值 von Mises 时刻应力云图和响应历程图。

客观边界：这是一组可复现的求解器基线算例，适合验证“自动建工况 -> 求解 -> 后处理 -> 报告”的最小交付闭环；它还不能替代 Lenovo 实机跌落、LS-DYNA/Abaqus 显式动力学标定或最终验收报告。主要原因是当前模型仍是线弹性粗粒度代理整机，没有真实 CAD/网格、LCD/电池/螺钉/铰链/胶粘/材料失效和实测相关。

## 工况来源与选择

公开跌落测试资料通常都围绕 face、edge、corner 三类姿态组织。IEC 60068-2-31 覆盖 face drop、edge/corner drop 和 topple；MIL-STD-810 类设备跌落说明中常见 6 个面、12 条边、8 个角的组合；ASTM/ISTA 包装跌落也使用面、边、角姿态。因此本报告选取平面、棱边、角三类作为电子产品跌落求解器的第一组通用验证工况。

公开参考：
{source_lines}

## 模型与求解设置

- 几何：代理笔记本板壳块体，尺寸约 {dims} m
- 网格：Tet4，{node_count} 个节点，{element_count} 个单元
- 质量：{body_mass:.3f} kg
- 材料：线弹性等效材料，E = 2.0 GPa，nu = 0.30，rho = 1200 kg/m3
- 接触：刚性钢板 penalty contact，法向刚度 5.0e7 N/m，阻尼 1.0e3 Ns/m，摩擦系数 0.3
- 求解：显式中心差分，直接施加自由落体等效撞击速度 sqrt(2gh)，跳过空中自由落体段
- 云图：位移云图取峰值接触力时刻；应力云图取峰值 von Mises 时刻；图中变形显示放大 8 倍，颜色数值未放大
- 减速度：主表采用峰值接触力/整机质量得到的等效 COM 减速度；局部节点加速度仅保留在 JSON 诊断数据中

## 工况表

{md_table(["ID", "工况", "姿态", "高度 / m", "地面", "撞击速度 / m/s"], case_rows)}

## 关键结果汇总

{md_table([
    "ID",
    "峰值接触力 / kN",
    "接触峰值时刻 / ms",
    "最大侵入 / mm",
    "等效COM减速度 / g",
    "峰值VM / MPa",
    "VM峰值时刻 / ms",
    "峰值接触时最大位移 / mm",
    "有限值",
], result_rows)}

## 参考值对比与精度评价

参考值定义：采用理论值，而不是细网格自洽值。自由落体速度和输入能量采用 v = sqrt(2gh), E = mgh；冲量参考采用 J = m v，代表把入射速度降到零所需的最小法向冲量；峰值力和最大侵入采用 Kelvin-Voigt 单自由度接触模型，等效刚度/阻尼按初始接触节点数乘以当前 penalty 接触参数得到。

误差定义：abs(求解器结果 - 理论参考) / abs(理论参考)。von Mises 应力和局部结构变形没有针对当前代理结构的闭式理论解，因此不在理论误差表中强行评价。

{md_table([
    "ID",
    "接触节点",
    "v理论 / m/s",
    "E理论 / J",
    "求解冲量 / Ns",
    "J理论 / Ns",
    "冲量误差",
    "求解峰值力 / kN",
    "KV理论峰值力 / kN",
    "力误差",
    "求解侵入 / mm",
    "KV理论侵入 / mm",
    "侵入误差",
], theory_rows)}

精度判断：平面跌落更接近单自由度法向压缩假设；棱边和角跌落会出现转动、局部弯曲和接触区域扩展，因此与单自由度理论参考的误差不应被解释为纯求解器误差。它反映的是当前代理模型相对简化理论的偏离。

## 公开论文/公开案例参照

这些公开数据用于判断数量级和建模路线，不用于直接计算本代理模型的误差，因为几何、质量、材料、地面、跌落高度和评价点都不同。

{md_table([
    "来源",
    "对象与工况",
    "公开结果",
    "可用于本报告的意义",
], literature_rows)}

{"\n\n".join(case_sections)}

## 工程解释

1. 平面跌落的接触节点更多，接触力分布更分散，适合作为求解器接触稳定性和能量响应的基线。
2. 棱边跌落会把接触集中到一条边附近，对局部弯曲、边框强度、屏幕边缘缓冲设计更敏感。
3. 角跌落通常是整机壳体、框架和内部连接件的高风险姿态之一，因为初始接触区域最小，局部应力和转动响应更明显。

## 不能据此直接判定合格/不合格

本报告没有使用 Lenovo 的真实 CAD、BOM、材料卡、接触对、螺钉/胶粘连接、LCD 失效模型、电池安全判据，也没有公开可追溯的实测或 LS-DYNA baseline。因此本报告只能作为 SimTalks 当前求解器闭环验证和演示交付件，不能作为最终产品认证依据。

下一步最小闭环应补齐三项：真实整机网格与命名区域、实测或高可信显式动力学 baseline、围绕 LCD 缺陷/电池痕迹/外壳裂纹/永久变形的验收阈值。
"""
    report_path.write_text(text, encoding="utf-8")
    return report_path


def pdf_paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def scaled_pdf_image(path: Path, max_width: float, max_height: float) -> Image:
    reader = ImageReader(str(path))
    width_px, height_px = reader.getSize()
    scale = min(max_width / width_px, max_height / height_px)
    return Image(str(path), width=width_px * scale, height=height_px * scale)


def pdf_table(
    headers: list[str],
    rows: list[list[object]],
    *,
    col_widths: list[float],
    body_style: ParagraphStyle,
    header_style: ParagraphStyle,
    font_size: float = 7.0,
) -> Table:
    data = [
        [pdf_paragraph(header, header_style) for header in headers],
    ]
    data.extend([
        [pdf_paragraph(cell, body_style) for cell in row]
        for row in rows
    ])
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), PDF_FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111827")),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white, colors.HexColor("#f8fafc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def pdf_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont(PDF_FONT_NAME, 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(
        doc.pagesize[0] - 1.2 * cm,
        0.7 * cm,
        f"SimTalks DropStudy v0 | Page {doc.page}",
    )
    canvas.restoreState()


def write_pdf_report(
    *,
    out_dir: Path,
    summaries: list[dict[str, object]],
    theoretical_references: list[dict[str, object]],
    figure_relpaths: dict[str, dict[str, str]],
    mesh_dims_m: tuple[float, float, float],
    sources: list[tuple[str, str]],
    literature_rows: list[list[str]],
) -> Path:
    pdfmetrics.registerFont(TTFont(PDF_FONT_NAME, str(PDF_FONT_PATH)))
    pdf_path = out_dir / "common_drop_test_report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(A4),
        leftMargin=1.15 * cm,
        rightMargin=1.15 * cm,
        topMargin=1.0 * cm,
        bottomMargin=1.1 * cm,
        title="SimTalks common electronic-product drop-test report",
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle(
        "SimNormal",
        parent=styles["BodyText"],
        fontName=PDF_FONT_NAME,
        fontSize=8.5,
        leading=12,
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "SimSmall",
        parent=normal,
        fontSize=7,
        leading=9,
        spaceAfter=3,
    )
    header = ParagraphStyle(
        "SimHeader",
        parent=small,
        alignment=TA_CENTER,
        fontSize=7,
        leading=9,
        textColor=colors.HexColor("#111827"),
    )
    title = ParagraphStyle(
        "SimTitle",
        parent=styles["Title"],
        fontName=PDF_FONT_NAME,
        fontSize=18,
        leading=24,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    h1 = ParagraphStyle(
        "SimH1",
        parent=styles["Heading1"],
        fontName=PDF_FONT_NAME,
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=6,
        textColor=colors.HexColor("#0f172a"),
    )
    h2 = ParagraphStyle(
        "SimH2",
        parent=styles["Heading2"],
        fontName=PDF_FONT_NAME,
        fontSize=10,
        leading=13,
        spaceBefore=7,
        spaceAfter=4,
        textColor=colors.HexColor("#1e293b"),
    )

    theory_by_case = {
        str(item["case_id"]): item for item in theoretical_references
    }
    case_rows = [
        [
            item["case_id"], item["name_cn"], item["orientation_cn"],
            f'{float(item["drop_height_m"]):.2f}',
            item["surface"],
            f'{float(item["impact_velocity_mps"]):.3f}',
        ]
        for item in summaries
    ]
    result_rows = [
        [
            item["case_id"],
            f'{float(item["peak_contact_force_N"]) / 1.0e3:.3f}',
            f'{float(item["max_penetration_m"]) * 1.0e3:.3f}',
            f'{float(item["peak_equivalent_com_deceleration_g"]):.2f}',
            f'{float(item["peak_von_mises_Pa"]) / 1.0e6:.3f}',
            f'{float(item["contact_impulse_Ns"]):.3f}',
            f'{float(item["contact_duration_s"]) * 1.0e3:.3f}',
        ]
        for item in summaries
    ]
    theory_rows = []
    for item in summaries:
        ref = theory_by_case[str(item["case_id"])]
        theory_rows.append([
            item["case_id"],
            ref["initial_contact_node_count"],
            f'{float(ref["minimum_stop_impulse_Ns"]):.3f}',
            f'{float(item["contact_impulse_Ns"]):.3f}',
            f'{100.0 * float(ref["impulse_relative_error"]):.1f}%',
            f'{float(ref["kv_peak_force_N"]) / 1.0e3:.3f}',
            f'{float(item["peak_contact_force_N"]) / 1.0e3:.3f}',
            f'{100.0 * float(ref["force_relative_error"]):.1f}%',
            f'{float(ref["kv_max_penetration_m"]) * 1.0e3:.3f}',
            f'{float(item["max_penetration_m"]) * 1.0e3:.3f}',
            f'{100.0 * float(ref["penetration_relative_error"]):.1f}%',
        ])

    story = [
        pdf_paragraph("三个常见电子产品跌落测试算例报告", title),
        pdf_paragraph(f"生成日期：{date.today().isoformat()}", normal),
        pdf_paragraph("结论先行", h1),
        pdf_paragraph(
            "本报告基于 SimTalks 当前显式动力学 DropStudy 求解器，跑通平面、棱边、角三类常见跌落姿态。"
            "本版新增理论参考值和公开论文案例参照，并输出为 PDF。",
            normal,
        ),
        pdf_paragraph(
            "客观边界：理论参考只覆盖自由落体、冲量和 Kelvin-Voigt 单自由度接触；"
            "von Mises 和局部结构变形没有当前代理结构的闭式理论解。公开论文案例只用于数量级参照，"
            "不能替代同一几何/材料/工况下的实验或 LS-DYNA baseline。",
            normal,
        ),
        pdf_paragraph("模型与工况", h1),
        pdf_paragraph(
            f"代理几何尺寸约 {mesh_dims_m[0]:.3f} x {mesh_dims_m[1]:.3f} x {mesh_dims_m[2]:.3f} m；"
            f"主算例网格 {PRIMARY_MESH_CELLS[0]} x {PRIMARY_MESH_CELLS[1]} x {PRIMARY_MESH_CELLS[2]} cells；"
            "材料为线弹性等效材料 E = 2.0 GPa, nu = 0.30, rho = 1200 kg/m3；"
            "钢板 penalty 接触刚度 5.0e7 N/m，阻尼 1.0e3 Ns/m，摩擦系数 0.3。",
            normal,
        ),
        pdf_table(
            ["ID", "工况", "姿态", "高度/m", "地面", "v理论/m/s"],
            case_rows,
            col_widths=[6.2 * cm, 3.0 * cm, 3.6 * cm, 1.7 * cm, 2.5 * cm, 2.1 * cm],
            body_style=small,
            header_style=header,
        ),
        Spacer(1, 0.25 * cm),
        pdf_paragraph("求解结果", h1),
        pdf_table(
            ["ID", "峰值力/kN", "最大侵入/mm", "等效COM减速度/g", "峰值VM/MPa", "冲量/Ns", "接触时长/ms"],
            result_rows,
            col_widths=[6.2 * cm, 2.2 * cm, 2.3 * cm, 2.7 * cm, 2.2 * cm, 2.0 * cm, 2.2 * cm],
            body_style=small,
            header_style=header,
        ),
        Spacer(1, 0.25 * cm),
        pdf_paragraph("理论参考值对比", h1),
        pdf_paragraph(
            "理论值：v=sqrt(2gh), E=mgh, J=m v；峰值力和侵入使用 Kelvin-Voigt 单自由度接触模型。"
            "等效刚度和阻尼按初始接触节点数乘以当前 penalty 接触参数得到。",
            normal,
        ),
        pdf_table(
            ["ID", "节点", "J理论", "J求解", "冲量误差", "KV力/kN", "求解力/kN", "力误差", "KV侵入/mm", "求解侵入/mm", "侵入误差"],
            theory_rows,
            col_widths=[
                6.2 * cm, 1.1 * cm, 1.55 * cm, 1.55 * cm, 1.7 * cm,
                1.8 * cm, 1.8 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm, 1.7 * cm,
            ],
            body_style=small,
            header_style=header,
            font_size=6.4,
        ),
        Spacer(1, 0.25 * cm),
        pdf_paragraph("公开论文/公开案例参照", h1),
        pdf_table(
            ["来源", "对象与工况", "公开结果", "意义"],
            literature_rows,
            col_widths=[4.2 * cm, 7.0 * cm, 8.8 * cm, 6.0 * cm],
            body_style=small,
            header_style=header,
            font_size=6.8,
        ),
        PageBreak(),
    ]

    for item in summaries:
        figs = figure_relpaths[str(item["case_id"])]
        story.extend([
            pdf_paragraph(f'{item["case_id"]} - {item["name_cn"]}', h1),
            pdf_paragraph(
                f'姿态：{item["orientation_cn"]}；峰值接触力 '
                f'{float(item["peak_contact_force_N"]) / 1.0e3:.3f} kN；'
                f'最大侵入 {float(item["max_penetration_m"]) * 1.0e3:.3f} mm；'
                f'峰值 von Mises {float(item["peak_von_mises_Pa"]) / 1.0e6:.3f} MPa。',
                normal,
            ),
            Table(
                [[
                    scaled_pdf_image(out_dir / figs["displacement"], 12.3 * cm, 8.4 * cm),
                    scaled_pdf_image(out_dir / figs["stress"], 12.3 * cm, 8.4 * cm),
                ]],
                colWidths=[12.8 * cm, 12.8 * cm],
            ),
            Spacer(1, 0.15 * cm),
            scaled_pdf_image(out_dir / figs["history"], 17.5 * cm, 10.0 * cm),
            PageBreak(),
        ])

    story.extend([
        pdf_paragraph("参考资料", h1),
    ])
    for label, url in sources:
        story.append(pdf_paragraph(f"{label}: {url}", small))

    doc.build(story, onFirstPage=pdf_footer, onLaterPages=pdf_footer)
    return pdf_path


def run(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    sources = [
        (
            "IEC 60068-2-31 sample: face, edge/corner and topple procedures",
            "https://cdn.standards.iteh.ai/samples/12768/53757701173f49d3bb50efca0106d564/IEC-60068-2-31-2008.pdf",
        ),
        (
            "Zebra overview of MIL-STD-810-style face/edge/corner device drops",
            "https://www.zebra.com/us/en/resource-library/faq/what-is-a-drop-test.html",
        ),
        (
            "Westpak ASTM D5276 overview for package free-fall drop testing",
            "https://westpak.com/test-standards/astm-d5276/",
        ),
        (
            "Westpak drop-testing overview: corners, edges and faces",
            "https://westpak.com/testing-services/package-testing/drop/",
        ),
        (
            "Bhattacharjee et al. ASME 2022 QSTM device drop-test force calculation",
            "https://scholarworks.indianapolis.iu.edu/bitstreams/26cc3264-e25e-4628-9ed6-7b3f416773b5/download",
        ),
        (
            "Hughes et al. 2018 mobile-device drop protection validation",
            "https://doi.org/10.1016/j.ijimpeng.2018.03.001",
        ),
        (
            "Liu and Li cellular-phone LS-DYNA impact analysis",
            "https://www.beta-cae.com/events/c4pdf/2A_1_wei_liu.pdf",
        ),
    ]
    literature_rows = [
        [
            "Bhattacharjee et al., ASME 2022",
            "0.4536 kg handheld QSTM device, 2-5 ft free-fall, assumed 2 ms impact time",
            "Theoretical average force table: 784.22 N at 2 ft, 960 N at 3 ft, 1109.06 N at 4 ft, 1239.96 N at 5 ft",
            "Confirms work-energy / impulse-momentum reference calculation route for handheld electronic products",
        ],
        [
            "Hughes et al., IJIE 2018",
            "iPad Air protection concept, concrete drop including corner and short-edge impacts",
            "Simulation/test peak acceleration: unprotected 2152 g / 1723 g; protected 509 g / 447 g; protected displacement within 6%",
            "Provides public mobile-device FE/test correlation magnitude; not same geometry as this proxy model",
        ],
        [
            "Liu and Li, ANSA & META Conference",
            "Cellular phone LS-DYNA model, 1 m drop on granite, face/edge/corner orientations",
            "Around 550,000 elements and 130+ components; camera module peak acceleration about 30,000 g with viscoelastic pad",
            "Shows product-grade phone drop models require detailed assemblies and component-level outputs",
        ],
    ]

    summaries: list[dict[str, object]] = []
    theoretical_references: list[dict[str, object]] = []
    figure_relpaths: dict[str, dict[str, str]] = {}
    raw_results: dict[str, object] = {
        "schema": "simtalks_common_drop_report_v1",
        "generated_date": date.today().isoformat(),
        "cases": [],
    }
    mesh_dims_m = (0.30, 0.20, 0.018)

    for spec in common_specs():
        start = time.perf_counter()
        fem, initial_positions, elems = make_oriented_proxy_fem(
            spec.local_impact_vector,
            length=mesh_dims_m[0],
            width=mesh_dims_m[1],
            thickness=mesh_dims_m[2],
        )
        mass_kg = float(np.sum(fem.m_node.numpy().astype(np.float64)))
        case = DropCase(
            name=spec.case_id,
            target=target_from_name(spec.surface),
            drop_height_m=spec.drop_height_m,
            gravity=(0.0, 0.0, -G0),
            duration_s=spec.duration_s,
            safety=PRIMARY_SAFETY,
            record_interval=1,
        )
        run_data = run_drop_with_snapshots(fem, case, record_interval=1)
        elapsed_s = time.perf_counter() - start

        peak_contact_snapshot = run_data["peak_contact_snapshot"]
        peak_vm_snapshot = run_data["peak_vm_snapshot"]
        assert isinstance(peak_contact_snapshot, Snapshot)
        assert isinstance(peak_vm_snapshot, Snapshot)
        disp_at_peak_contact = np.linalg.norm(
            peak_contact_snapshot.positions - initial_positions, axis=1)

        disp_png = fig_dir / f"{spec.case_id}_displacement_peak_contact.png"
        vm_png = fig_dir / f"{spec.case_id}_von_mises_peak_vm.png"
        hist_png = fig_dir / f"{spec.case_id}_histories.png"

        plot_surface_cloud(
            initial_positions=initial_positions,
            snapshot=peak_contact_snapshot,
            elems=elems,
            values=disp_at_peak_contact * 1.0e3,
            value_kind="nodal",
            title=f"{spec.case_id}: displacement at peak contact, x8 shape",
            units="Displacement / mm",
            path=disp_png,
            cmap="viridis",
        )
        plot_surface_cloud(
            initial_positions=initial_positions,
            snapshot=peak_vm_snapshot,
            elems=elems,
            values=peak_vm_snapshot.elem_von_mises / 1.0e6,
            value_kind="element",
            title=f"{spec.case_id}: von Mises at peak VM, x8 shape",
            units="von Mises / MPa",
            path=vm_png,
            cmap="inferno",
        )
        histories = run_data["histories"]
        assert isinstance(histories, dict)
        plot_histories(spec.case_id, histories, hist_png, mass_kg=mass_kg)

        summary = metric_summary(
            spec=spec,
            run=run_data,
            initial_positions=initial_positions,
            mass_kg=mass_kg,
            node_count=fem.n_node,
            element_count=fem.n_elem,
        )
        summary["runtime_s"] = elapsed_s
        summaries.append(summary)
        theoretical_references.append(theoretical_reference_summary(
            spec=spec,
            summary=summary,
            initial_positions=initial_positions,
            target=case.target,
        ))
        figure_relpaths[spec.case_id] = {
            "displacement": str(disp_png.relative_to(out_dir)).replace("\\", "/"),
            "stress": str(vm_png.relative_to(out_dir)).replace("\\", "/"),
            "history": str(hist_png.relative_to(out_dir)).replace("\\", "/"),
        }

        raw_case = dict(summary)
        raw_case["theoretical_reference"] = theoretical_references[-1]
        raw_case["figures"] = figure_relpaths[spec.case_id]
        raw_case["history"] = {
            key: value.tolist() for key, value in histories.items()
        }
        raw_results["cases"].append(raw_case)

    (out_dir / "common_drop_test_results.json").write_text(
        json.dumps(raw_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report_path = write_report(
        out_dir=out_dir,
        summaries=summaries,
        theoretical_references=theoretical_references,
        figure_relpaths=figure_relpaths,
        mesh_dims_m=mesh_dims_m,
        sources=sources,
        literature_rows=literature_rows,
    )
    pdf_path = write_pdf_report(
        out_dir=out_dir,
        summaries=summaries,
        theoretical_references=theoretical_references,
        figure_relpaths=figure_relpaths,
        mesh_dims_m=mesh_dims_m,
        sources=sources,
        literature_rows=literature_rows,
    )
    return report_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate common electronic-product drop-test report.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "out" / "drop_study" / "common_drop_report",
        help="Directory for report, figures and raw JSON.",
    )
    args = parser.parse_args()
    report_path, pdf_path = run(args.out_dir)
    print(report_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
