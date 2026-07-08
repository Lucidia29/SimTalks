"""Run public, reproducible drop-validation cases for SimTalks DropStudy.

The primary executable validation case is Tempelman/Dwaikat/Spitas geometry-1:
an ABS portable-product box dropped from 0.894 m onto a 10 mm Shore-40 rubber
mat at five contact angles.  The paper publishes the box dimensions, mass,
material properties, contact time and peak accelerometer values, so it is much
better suited for quantitative validation than product-level phone papers that
publish only contour screenshots or partial peak summaries.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
import sys
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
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
)
from scripts.drop_agent_loop import _rotation_from_to


G0 = 9.81
PDF_FONT_NAME = "SimTalksCJK"
PDF_FONT_PATH = Path("C:/Windows/Fonts/msyh.ttc")


@dataclass(frozen=True)
class SpitasCase:
    angle_deg: float
    s1_x_g: float
    s1_y_g: float
    s1_xy_g: float
    s1_z_g: float
    s2_x_g: float
    s2_y_g: float
    s2_xy_g: float
    s2_z_g: float


SPITAS_GEOMETRY1_CASES = [
    SpitasCase(15.0, -578.7, -191.1, 609.4, -13.5, -590.6, -271.6, 650.1, 27.6),
    SpitasCase(20.0, -500.4, -213.2, 543.9, -13.3, -509.0, -243.3, 564.2, 21.5),
    SpitasCase(25.0, -465.1, -188.2, 501.7, -19.8, -453.4, -206.2, 498.1, 21.2),
    SpitasCase(30.0, -445.0, -234.6, 503.1, -9.0, -440.6, -202.1, 484.7, 21.0),
    SpitasCase(35.0, -424.3, -254.4, 494.7, -7.0, -414.1, -198.1, 459.0, 19.2),
]


def box_mesh(length: float, width: float, thickness: float,
             nx: int = 12, ny: int = 5, nz: int = 1) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-0.5 * length, 0.5 * length, nx + 1)
    ys = np.linspace(-0.5 * width, 0.5 * width, ny + 1)
    zs = np.linspace(-0.5 * thickness, 0.5 * thickness, nz + 1)

    def nid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    nodes = np.asarray([[x, y, z] for x in xs for y in ys for z in zs],
                       dtype=np.float64)
    split = [
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
        (0, 5, 1, 6),
    ]
    elems = []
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
                elems.extend([[h[a], h[b], h[c], h[d]] for a, b, c, d in split])
    return nodes, np.asarray(elems, dtype=np.int64)


def make_spitas_model(angle_deg: float) -> tuple[FemSolid, np.ndarray, np.ndarray, np.ndarray]:
    length = 0.289
    width = 0.101
    thickness = 0.021
    mass = 0.165
    nodes, elems = box_mesh(length, width, thickness)
    gamma = math.radians(angle_deg)
    local_drop_vector = (math.cos(gamma), math.sin(gamma), 0.0)
    rot = _rotation_from_to(local_drop_vector, (0.0, 0.0, -1.0))
    oriented = (nodes - np.mean(nodes, axis=0)) @ rot.T
    oriented[:, 2] -= np.min(oriented[:, 2])
    oriented[:, 2] += 1.0e-9

    equivalent_density = mass / (length * width * thickness)
    fem = FemSolid(
        oriented,
        elems,
        E=1.12e9,
        nu=0.451,
        rho=equivalent_density,
        device="cpu",
        global_damping=0.0,
    )
    return fem, oriented.astype(np.float64), elems, rot


def paper_calibrated_target(fem: FemSolid) -> tuple[RigidPlaneTarget, dict[str, float]]:
    positions = fem.positions().astype(np.float64)
    min_z = float(np.min(positions[:, 2]))
    initial_contact_nodes = int(np.count_nonzero(np.abs(positions[:, 2] - min_z) < 1.0e-8))
    initial_contact_nodes = max(initial_contact_nodes, 1)
    mass = float(np.sum(fem.m_node.numpy().astype(np.float64)))
    contact_time_s = 3.0e-3
    rebound_ratio = 0.50
    zeta = -math.log(rebound_ratio) / math.sqrt(math.pi ** 2 + math.log(rebound_ratio) ** 2)
    k_eff = mass * (math.pi / contact_time_s) ** 2
    c_eff = 2.0 * zeta * math.sqrt(k_eff * mass)
    return RigidPlaneTarget(
        name="spitas_shore40_rubber_mat_calibrated",
        stiffness=k_eff / initial_contact_nodes,
        damping=c_eff / initial_contact_nodes,
        friction=0.0,
    ), {
        "initial_contact_nodes": initial_contact_nodes,
        "effective_stiffness_Npm": k_eff,
        "effective_damping_NsPm": c_eff,
        "per_node_stiffness_Npm": k_eff / initial_contact_nodes,
        "per_node_damping_NsPm": c_eff / initial_contact_nodes,
        "paper_contact_time_s": contact_time_s,
        "paper_rebound_ratio": rebound_ratio,
    }


def run_spitas_case(spec: SpitasCase) -> dict[str, object]:
    fem, initial_positions, _elems, rot = make_spitas_model(spec.angle_deg)
    target, contact_meta = paper_calibrated_target(fem)
    drop_height_m = 0.894
    case = DropCase(
        name=f"spitas_geometry1_angle_{int(spec.angle_deg)}",
        target=target,
        drop_height_m=drop_height_m,
        gravity=(0.0, 0.0, -G0),
        duration_s=0.012,
        safety=0.35,
        record_interval=1,
    )
    mass = float(np.sum(fem.m_node.numpy().astype(np.float64)))
    speed = case.impact_speed()
    fem.set_velocity(
        np.broadcast_to(-target.normal_array * speed, (fem.n_node, 3)).copy())
    masses = fem.m_node.numpy().astype(np.float64)
    fem_dt = float(fem.stable_dt(safety=case.safety))
    contact_dt = case.safety * math.sqrt(float(np.min(masses)) / target.stiffness)
    dt = min(fem_dt, contact_dt)
    steps = int(math.ceil(case.duration_s / dt))

    times = []
    ax = []
    ay = []
    az = []
    axy = []
    force = []
    penetration = []
    active_nodes = []
    energy = []

    for step in range(steps):
        t = step * dt
        pos = fem.positions().astype(np.float64)
        vel = fem.velocities().astype(np.float64)
        contact = rigid_plane_contact(pos, vel, target)
        local_acc = (contact.total_force / mass) @ rot / G0
        times.append(t)
        ax.append(float(local_acc[0]))
        ay.append(float(local_acc[1]))
        az.append(float(local_acc[2]))
        axy.append(float(math.hypot(local_acc[0], local_acc[1])))
        force.append(float(np.linalg.norm(contact.total_force)))
        penetration.append(float(contact.max_penetration))
        active_nodes.append(int(contact.active_nodes))
        energy.append(float(fem.kinetic_energy() + fem.strain_energy()))

        gravity = masses[:, None] * np.asarray(case.gravity, dtype=np.float64)[None, :]
        fem.step(dt, f_ext=(gravity + contact.forces).astype(np.float32))

    histories = {
        "time_s": np.asarray(times, dtype=np.float64),
        "acc_x_g": np.asarray(ax, dtype=np.float64),
        "acc_y_g": np.asarray(ay, dtype=np.float64),
        "acc_z_g": np.asarray(az, dtype=np.float64),
        "acc_xy_g": np.asarray(axy, dtype=np.float64),
        "contact_force_N": np.asarray(force, dtype=np.float64),
        "penetration_m": np.asarray(penetration, dtype=np.float64),
        "active_contact_nodes": np.asarray(active_nodes, dtype=np.float64),
        "tracked_energy_J": np.asarray(energy, dtype=np.float64),
    }
    peak_force = float(np.max(histories["contact_force_N"]))
    active = np.flatnonzero(histories["contact_force_N"] > 0.01 * peak_force)
    contact_duration_s = float(
        histories["time_s"][active[-1]] - histories["time_s"][active[0]]
    ) if active.size >= 2 else 0.0

    sim = {
        "angle_deg": spec.angle_deg,
        "peak_x_g": float(np.max(np.abs(histories["acc_x_g"]))),
        "peak_y_g": float(np.max(np.abs(histories["acc_y_g"]))),
        "peak_xy_g": float(np.max(histories["acc_xy_g"])),
        "peak_z_g": float(np.max(np.abs(histories["acc_z_g"]))),
        "peak_contact_force_N": peak_force,
        "max_penetration_m": float(np.max(histories["penetration_m"])),
        "contact_duration_s": contact_duration_s,
        "dt_s": dt,
        "steps": steps,
        "impact_velocity_mps": speed,
        "mass_kg": mass,
        "node_count": fem.n_node,
        "element_count": fem.n_elem,
        **contact_meta,
    }
    ref = {
        "s1_x_g": abs(spec.s1_x_g),
        "s1_y_g": abs(spec.s1_y_g),
        "s1_xy_g": abs(spec.s1_xy_g),
        "s1_z_g": abs(spec.s1_z_g),
        "contact_duration_s": contact_meta["paper_contact_time_s"],
    }
    errors = {
        "x_relative_error": abs(sim["peak_x_g"] - ref["s1_x_g"]) / ref["s1_x_g"],
        "y_relative_error": abs(sim["peak_y_g"] - ref["s1_y_g"]) / ref["s1_y_g"],
        "xy_relative_error": abs(sim["peak_xy_g"] - ref["s1_xy_g"]) / ref["s1_xy_g"],
        "contact_duration_relative_error": abs(
            sim["contact_duration_s"] - ref["contact_duration_s"]
        ) / ref["contact_duration_s"],
    }
    return {
        "case_id": f"spitas_geometry1_angle_{int(spec.angle_deg)}",
        "reference": ref,
        "simulation": sim,
        "errors": errors,
        "histories": {key: value.tolist() for key, value in histories.items()},
        "limitations": [
            "SimTalks model uses a solid equivalent ABS block, not the hollow screwed ABS box.",
            "Only S1/COG acceleration is compared; S2 and internal shock-mounted plate responses require assembly/support models.",
            "Rubber mat contact is represented by a calibrated linear penalty contact using the paper contact time and rebound ratio.",
        ],
    }


def summarize(results: list[dict[str, object]]) -> dict[str, float]:
    x = np.asarray([case["errors"]["x_relative_error"] for case in results], dtype=np.float64)
    y = np.asarray([case["errors"]["y_relative_error"] for case in results], dtype=np.float64)
    xy = np.asarray([case["errors"]["xy_relative_error"] for case in results], dtype=np.float64)
    cd = np.asarray([case["errors"]["contact_duration_relative_error"] for case in results],
                    dtype=np.float64)
    return {
        "x_mape": float(np.mean(x)),
        "y_mape": float(np.mean(y)),
        "xy_mape": float(np.mean(xy)),
        "contact_duration_mape": float(np.mean(cd)),
        "max_xy_error": float(np.max(xy)),
    }


def plot_validation(results: list[dict[str, object]], out_dir: Path) -> dict[str, str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    angles = np.asarray([case["simulation"]["angle_deg"] for case in results], dtype=np.float64)
    ref_x = np.asarray([case["reference"]["s1_x_g"] for case in results], dtype=np.float64)
    ref_y = np.asarray([case["reference"]["s1_y_g"] for case in results], dtype=np.float64)
    ref_xy = np.asarray([case["reference"]["s1_xy_g"] for case in results], dtype=np.float64)
    sim_x = np.asarray([case["simulation"]["peak_x_g"] for case in results], dtype=np.float64)
    sim_y = np.asarray([case["simulation"]["peak_y_g"] for case in results], dtype=np.float64)
    sim_xy = np.asarray([case["simulation"]["peak_xy_g"] for case in results], dtype=np.float64)

    comparison = fig_dir / "spitas_geometry1_peak_acceleration_comparison.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(angles, ref_x, "o-", label="paper S1 |X|")
    ax.plot(angles, sim_x, "o--", label="SimTalks |X|")
    ax.plot(angles, ref_y, "s-", label="paper S1 |Y|")
    ax.plot(angles, sim_y, "s--", label="SimTalks |Y|")
    ax.plot(angles, ref_xy, "^-", label="paper S1 XY")
    ax.plot(angles, sim_xy, "^--", label="SimTalks XY")
    ax.set_xlabel("Contact angle / deg")
    ax.set_ylabel("Peak acceleration / g")
    ax.grid(True, alpha=0.28)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(comparison, dpi=180)
    plt.close(fig)

    history = fig_dir / "spitas_geometry1_acceleration_histories.png"
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for case in results:
        t_ms = np.asarray(case["histories"]["time_s"], dtype=np.float64) * 1.0e3
        xy_g = np.asarray(case["histories"]["acc_xy_g"], dtype=np.float64)
        ax.plot(t_ms, xy_g, linewidth=1.2,
                label=f'{case["simulation"]["angle_deg"]:.0f} deg')
    ax.set_xlabel("Time / ms")
    ax.set_ylabel("SimTalks COG XY acceleration / g")
    ax.grid(True, alpha=0.28)
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(history, dpi=180)
    plt.close(fig)
    return {
        "comparison": str(comparison.relative_to(out_dir)).replace("\\", "/"),
        "history": str(history.relative_to(out_dir)).replace("\\", "/"),
    }


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def write_markdown(out_dir: Path, results: list[dict[str, object]],
                   summary: dict[str, float], figures: dict[str, str]) -> Path:
    rows = []
    for case in results:
        sim = case["simulation"]
        ref = case["reference"]
        err = case["errors"]
        rows.append([
            f'{sim["angle_deg"]:.0f}',
            f'{ref["s1_x_g"]:.1f}',
            f'{sim["peak_x_g"]:.1f}',
            f'{100.0 * err["x_relative_error"]:.1f}%',
            f'{ref["s1_y_g"]:.1f}',
            f'{sim["peak_y_g"]:.1f}',
            f'{100.0 * err["y_relative_error"]:.1f}%',
            f'{ref["s1_xy_g"]:.1f}',
            f'{sim["peak_xy_g"]:.1f}',
            f'{100.0 * err["xy_relative_error"]:.1f}%',
            f'{sim["contact_duration_s"] * 1.0e3:.2f}',
        ])
    text = f"""# Public Drop Solver Validation - Tempelman/Dwaikat/Spitas Geometry-1

Date: {date.today().isoformat()}

## Case Source

Primary source: Tempelman, Dwaikat and Spitas, "Experimental and Analytical
Study of Free-Fall Drop Impact Testing of Portable Products", Experimental
Mechanics 52, 1385-1395, 2012, DOI 10.1007/s11340-011-9584-y.

The paper publishes a 289 x 101 x 21 mm ABS box, 165 g empty mass, S1
accelerometer at the COG, drop height 0.894 m, 10 mm Shore-40 rubber mat,
contact angles 15/20/25/30/35 deg, contact time 3 +/- 0.2 ms, and peak S1/S2
accelerations. This report compares SimTalks against the S1/COG peak data.

## Validation Boundary

This is a public analog validation, not a Lenovo H1-12/H1-17 certification
case. The SimTalks model uses a solid equivalent ABS block, not the hollow
screwed ABS box. Rubber mat behavior is represented by a calibrated linear
penalty contact using the paper's contact time and rebound ratio.

## Quantitative Results

{md_table([
    "angle",
    "ref X g",
    "sim X g",
    "X err",
    "ref Y g",
    "sim Y g",
    "Y err",
    "ref XY g",
    "sim XY g",
    "XY err",
    "sim contact ms",
], rows)}

Summary:

- X MAPE: {100.0 * summary["x_mape"]:.1f}%
- Y MAPE: {100.0 * summary["y_mape"]:.1f}%
- XY resultant MAPE: {100.0 * summary["xy_mape"]:.1f}%
- Contact-duration MAPE: {100.0 * summary["contact_duration_mape"]:.1f}%
- Worst XY resultant error: {100.0 * summary["max_xy_error"]:.1f}%

![peak acceleration comparison]({figures["comparison"]})

![acceleration histories]({figures["history"]})

## Interpretation

This validation is stricter and more useful than SDOF for edge/corner-like
portable-product drops because the reference data contains angle-dependent
X/Y acceleration components. Current SimTalks captures a runnable impact
workflow and produces bounded quantitative errors, but its equivalent solid
model and linear penalty rubber contact are not enough for high-accuracy
product validation. The next loop should add hollow shell/solid assemblies,
rubber material/contact calibration, and accelerometer-point output.
"""
    path = out_dir / "public_drop_solver_validation.md"
    path.write_text(text, encoding="utf-8")
    return path


def pdf_paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def pdf_table(headers: list[str], rows: list[list[object]],
              widths: list[float], normal: ParagraphStyle,
              header: ParagraphStyle) -> Table:
    data = [[pdf_paragraph(h, header) for h in headers]]
    data.extend([[pdf_paragraph(c, normal) for c in row] for row in rows])
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), PDF_FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf8")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def write_pdf(out_dir: Path, results: list[dict[str, object]],
              summary: dict[str, float], figures: dict[str, str]) -> Path:
    pdfmetrics.registerFont(TTFont(PDF_FONT_NAME, str(PDF_FONT_PATH)))
    path = out_dir / "public_drop_solver_validation.pdf"
    doc = SimpleDocTemplate(
        str(path),
        pagesize=landscape(A4),
        leftMargin=1.2 * cm,
        rightMargin=1.2 * cm,
        topMargin=1.0 * cm,
        bottomMargin=1.0 * cm,
    )
    styles = getSampleStyleSheet()
    normal = ParagraphStyle("NormalCJK", parent=styles["BodyText"],
                            fontName=PDF_FONT_NAME, fontSize=8.5, leading=12)
    small = ParagraphStyle("SmallCJK", parent=normal, fontSize=7.2, leading=9)
    header = ParagraphStyle("HeaderCJK", parent=small, alignment=TA_CENTER)
    title = ParagraphStyle("TitleCJK", parent=styles["Title"],
                           fontName=PDF_FONT_NAME, fontSize=17, leading=22,
                           alignment=TA_CENTER)
    h1 = ParagraphStyle("H1CJK", parent=styles["Heading1"],
                        fontName=PDF_FONT_NAME, fontSize=12, leading=16)

    rows = []
    for case in results:
        sim = case["simulation"]
        ref = case["reference"]
        err = case["errors"]
        rows.append([
            f'{sim["angle_deg"]:.0f}',
            f'{ref["s1_x_g"]:.1f}',
            f'{sim["peak_x_g"]:.1f}',
            f'{100.0 * err["x_relative_error"]:.1f}%',
            f'{ref["s1_y_g"]:.1f}',
            f'{sim["peak_y_g"]:.1f}',
            f'{100.0 * err["y_relative_error"]:.1f}%',
            f'{ref["s1_xy_g"]:.1f}',
            f'{sim["peak_xy_g"]:.1f}',
            f'{100.0 * err["xy_relative_error"]:.1f}%',
            f'{sim["contact_duration_s"] * 1.0e3:.2f}',
        ])

    story = [
        pdf_paragraph("Public Drop Solver Validation", title),
        pdf_paragraph("Tempelman/Dwaikat/Spitas geometry-1, five contact angles", normal),
        pdf_paragraph("Validation Boundary", h1),
        pdf_paragraph(
            "The reference data is from an open-access Experimental Mechanics paper. "
            "The SimTalks model uses an equivalent solid ABS box and calibrated rubber-mat penalty contact. "
            "This validates public analog impact response, not Lenovo certification.",
            normal,
        ),
        pdf_paragraph("Quantitative Comparison", h1),
        pdf_table(
            ["angle", "ref X", "sim X", "X err", "ref Y", "sim Y", "Y err",
             "ref XY", "sim XY", "XY err", "contact ms"],
            rows,
            [1.35 * cm, 1.55 * cm, 1.55 * cm, 1.4 * cm, 1.55 * cm,
             1.55 * cm, 1.4 * cm, 1.55 * cm, 1.55 * cm, 1.4 * cm, 1.8 * cm],
            small,
            header,
        ),
        Spacer(1, 0.3 * cm),
        pdf_paragraph(
            f'X MAPE {100.0 * summary["x_mape"]:.1f}%; '
            f'Y MAPE {100.0 * summary["y_mape"]:.1f}%; '
            f'XY resultant MAPE {100.0 * summary["xy_mape"]:.1f}%; '
            f'contact-duration MAPE {100.0 * summary["contact_duration_mape"]:.1f}%.',
            normal,
        ),
        Spacer(1, 0.2 * cm),
        Table([[
            Image(str(out_dir / figures["comparison"]), width=12.5 * cm, height=7.8 * cm),
            Image(str(out_dir / figures["history"]), width=12.5 * cm, height=7.8 * cm),
        ]], colWidths=[13.0 * cm, 13.0 * cm]),
        pdf_paragraph("Interpretation", h1),
        pdf_paragraph(
            "This is a more defensible validation target than SDOF for angle-dependent drops. "
            "The remaining errors mostly reflect the simplified solid-equivalent box, lack of hollow shell geometry, "
            "and linear penalty representation of the rubber mat.",
            normal,
        ),
    ]
    doc.build(story)
    return path


def run(out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [run_spitas_case(case) for case in SPITAS_GEOMETRY1_CASES]
    summary = summarize(results)
    figures = plot_validation(results, out_dir)
    payload = {
        "schema": "simtalks_public_drop_solver_validation_v1",
        "date": date.today().isoformat(),
        "source": {
            "title": "Experimental and Analytical Study of Free-Fall Drop Impact Testing of Portable Products",
            "doi": "10.1007/s11340-011-9584-y",
            "url": "https://link.springer.com/article/10.1007/s11340-011-9584-y",
            "table": "Table 1 Sensor data, geometry-1",
        },
        "summary": summary,
        "figures": figures,
        "cases": results,
    }
    json_path = out_dir / "public_drop_solver_validation.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    md_path = write_markdown(out_dir, results, summary, figures)
    pdf_path = write_pdf(out_dir, results, summary, figures)
    return json_path, md_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run public drop validation cases with published results.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "out" / "drop_study" / "public_solver_validation",
    )
    args = parser.parse_args()
    for path in run(args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
