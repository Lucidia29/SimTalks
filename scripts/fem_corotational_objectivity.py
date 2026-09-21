"""R33 corotational Tet4 objectivity and fp64-oracle benchmark."""

from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fem_corotational_ref import (  # noqa: E402
    corotational_tet4_response,
    rotation_matrix,
)
from scripts.fem_ref import distorted_cube, lame_parameters, tet4_geometry  # noqa: E402
from simtalks.solid.fem_explicit import FemSolid  # noqa: E402


SCHEMA_VERSION = "simtalks_fem_corotational_objectivity_v1"
DEFAULT_OUT_DIR = ROOT / "out" / "drop_study" / "fem_corotational_objectivity"
RIGID_FORCE_MAX = 1.0e-4
RIGID_STRESS_MAX = 1.0e-5
RIGID_ENERGY_MAX = 1.0e-5
BALANCE_MAX = 1.0e-5
JACOBIAN_ERROR_MAX = 2.0e-6
ORACLE_FORCE_REL_MAX = 5.0e-4
ORACLE_STRESS_REL_MAX = 5.0e-4
ORACLE_ENERGY_REL_MAX = 1.0e-5
COVARIANCE_FORCE_REL_MAX = 5.0e-4
COVARIANCE_STRESS_REL_MAX = 5.0e-4
COVARIANCE_ENERGY_REL_MAX = 2.0e-5
TINY_STRAIN_FORCE_DIMENSIONLESS_MAX = 1.0e-4
TINY_STRAIN_FORCE_REL_MAX = 1.0e-2
TINY_STRAIN_ENERGY_REL_MAX = 5.0e-3


def _solid(nodes, elements, *, E, nu, rho=1000.0, kinematics="corotational"):
    return FemSolid(
        nodes,
        elements,
        E=E,
        nu=nu,
        rho=rho,
        device="cpu",
        global_damping=0.0,
        kinematics=kinematics,
    )


def _scales(nodes, elements, E, nu):
    _, volumes = tet4_geometry(nodes, elements)
    volume = float(np.sum(volumes))
    mu, _ = lame_parameters(E, nu)
    return {
        "stress_pa": mu,
        "force_n": mu * volume ** (2.0 / 3.0),
        "energy_j": mu * volume,
        "moment_nm": mu * volume,
    }


def _relative_error(actual, expected) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(
        np.linalg.norm(actual - expected)
        / max(float(np.linalg.norm(expected)), 1.0e-30)
    )


def _rigid_rotation_case(angle_deg: float) -> dict[str, float]:
    mesh = distorted_cube()
    E = 2.3e6
    nu = 0.27
    rotation = rotation_matrix((1.0, 2.0, -0.5), math.radians(angle_deg))
    current = mesh.nodes @ rotation.T + np.array([4.0, -3.0, 2.0])
    solid = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    solid.set_state(x=current)
    force = solid.internal_force().astype(np.float64)
    stress = solid.element_stresses().astype(np.float64)
    energy = float(solid.strain_energy())
    scales = _scales(mesh.nodes, mesh.elements, E, nu)
    return {
        "angle_deg": float(angle_deg),
        "force_dimensionless": float(np.linalg.norm(force) / scales["force_n"]),
        "stress_dimensionless": float(
            np.max(np.linalg.norm(stress, axis=(1, 2))) / scales["stress_pa"]),
        "energy_dimensionless": abs(energy) / scales["energy_j"],
        "resultant_force_dimensionless": float(
            np.linalg.norm(np.sum(force, axis=0)) / scales["force_n"]),
        "resultant_moment_dimensionless": float(
            np.linalg.norm(np.sum(np.cross(current, force), axis=0))
            / scales["moment_nm"]),
        "minimum_jacobian": solid.minimum_deformation_jacobian(),
        "jacobian_error": abs(solid.minimum_deformation_jacobian() - 1.0),
    }


def _rotated_strain_case() -> dict[str, float]:
    mesh = distorted_cube()
    E = 1.7e7
    nu = 0.21
    gradient = np.array([
        [1.2e-3, 2.0e-4, -1.0e-4],
        [2.0e-4, -7.0e-4, 1.5e-4],
        [-1.0e-4, 1.5e-4, 5.0e-4],
    ])
    unrotated = mesh.nodes + mesh.nodes @ gradient.T
    rotation = rotation_matrix((0.3, -0.7, 1.2), math.radians(123.0))
    rotated = unrotated @ rotation.T + np.array([-2.0, 1.5, 0.7])
    base = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    base.set_state(x=unrotated)
    rotated_solid = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    rotated_solid.set_state(x=rotated)
    oracle = corotational_tet4_response(
        mesh.nodes, mesh.elements, rotated, E=E, nu=nu)

    force = rotated_solid.internal_force().astype(np.float64)
    stress = rotated_solid.element_stresses().astype(np.float64)
    energy = float(rotated_solid.strain_energy())
    base_force = base.internal_force().astype(np.float64) @ rotation.T
    base_stress = np.einsum(
        "ij,ejk,lk->eil",
        rotation,
        base.element_stresses().astype(np.float64),
        rotation,
    )
    base_energy = float(base.strain_energy())
    oracle_energy = float(oracle["strain_energy"])
    return {
        "force_oracle_relative_error": _relative_error(force, oracle["nodal_force"]),
        "stress_oracle_relative_error": _relative_error(
            stress, oracle["cauchy_stress"]),
        "energy_oracle_relative_error": abs(energy - oracle_energy) / abs(oracle_energy),
        "force_covariance_relative_error": _relative_error(force, base_force),
        "stress_covariance_relative_error": _relative_error(stress, base_stress),
        "energy_covariance_relative_error": abs(energy - base_energy) / abs(base_energy),
        "minimum_jacobian": rotated_solid.minimum_deformation_jacobian(),
    }


def _tiny_strain_case() -> dict[str, float]:
    mesh = distorted_cube()
    E = 3.0e6
    nu = 0.19
    gradient = np.array([
        [8.0e-6, 2.0e-6, 0.0],
        [2.0e-6, -4.0e-6, 1.0e-6],
        [0.0, 1.0e-6, 3.0e-6],
    ])
    current = mesh.nodes + mesh.nodes @ gradient.T
    small = _solid(
        mesh.nodes, mesh.elements, E=E, nu=nu, kinematics="small_strain")
    corotated = _solid(mesh.nodes, mesh.elements, E=E, nu=nu)
    small.set_state(x=current)
    corotated.set_state(x=current)
    small_force = small.internal_force().astype(np.float64)
    corotated_force = corotated.internal_force().astype(np.float64)
    scales = _scales(mesh.nodes, mesh.elements, E, nu)
    small_energy = float(small.strain_energy())
    corotated_energy = float(corotated.strain_energy())
    return {
        "force_difference_dimensionless": float(
            np.linalg.norm(corotated_force - small_force) / scales["force_n"]),
        "force_relative_difference": _relative_error(corotated_force, small_force),
        "energy_relative_difference": abs(corotated_energy - small_energy) / abs(small_energy),
    }


def _manual_inversion_rejected() -> bool:
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    solid = _solid(nodes, elements, E=1.0e6, nu=0.25)
    inverted = nodes.copy()
    inverted[[1, 2]] = inverted[[2, 1]]
    try:
        solid.set_state(x=inverted)
    except ValueError:
        return True
    return False


def gate_failures(payload: dict[str, Any]) -> list[str]:
    failures = []
    for case in payload["rigid_rotation_cases"]:
        angle = int(case["angle_deg"])
        checks = {
            "force": (case["force_dimensionless"], RIGID_FORCE_MAX),
            "stress": (case["stress_dimensionless"], RIGID_STRESS_MAX),
            "energy": (case["energy_dimensionless"], RIGID_ENERGY_MAX),
            "force_balance": (case["resultant_force_dimensionless"], BALANCE_MAX),
            "moment_balance": (case["resultant_moment_dimensionless"], BALANCE_MAX),
            "jacobian": (case["jacobian_error"], JACOBIAN_ERROR_MAX),
        }
        failures.extend(
            f"rigid_{angle}_{name}_exceeds_gate"
            for name, (value, limit) in checks.items()
            if not np.isfinite(value) or value > limit
        )
    rotated = payload["rotated_strain_case"]
    rotated_checks = {
        "oracle_force": (rotated["force_oracle_relative_error"], ORACLE_FORCE_REL_MAX),
        "oracle_stress": (rotated["stress_oracle_relative_error"], ORACLE_STRESS_REL_MAX),
        "oracle_energy": (rotated["energy_oracle_relative_error"], ORACLE_ENERGY_REL_MAX),
        "covariance_force": (
            rotated["force_covariance_relative_error"], COVARIANCE_FORCE_REL_MAX),
        "covariance_stress": (
            rotated["stress_covariance_relative_error"], COVARIANCE_STRESS_REL_MAX),
        "covariance_energy": (
            rotated["energy_covariance_relative_error"], COVARIANCE_ENERGY_REL_MAX),
    }
    failures.extend(
        f"rotated_strain_{name}_exceeds_gate"
        for name, (value, limit) in rotated_checks.items()
        if not np.isfinite(value) or value > limit
    )
    tiny = payload["tiny_strain_case"]
    tiny_checks = {
        "force_dimensionless": (
            tiny["force_difference_dimensionless"], TINY_STRAIN_FORCE_DIMENSIONLESS_MAX),
        "force_relative": (tiny["force_relative_difference"], TINY_STRAIN_FORCE_REL_MAX),
        "energy_relative": (tiny["energy_relative_difference"], TINY_STRAIN_ENERGY_REL_MAX),
    }
    failures.extend(
        f"tiny_strain_{name}_exceeds_gate"
        for name, (value, limit) in tiny_checks.items()
        if not np.isfinite(value) or value > limit
    )
    if not payload["manual_inversion_rejected"]:
        failures.append("manual_inversion_not_rejected")
    return failures


def build_payload() -> dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "date": date.today().isoformat(),
        "purpose": (
            "R33 objective large-rotation/small-strain Tet4 verification against "
            "an independent fp64 NumPy polar-decomposition oracle."
        ),
        "claim_boundary": (
            "Validates static element response for proper large rigid rotation "
            "with small elastic strain. It does not validate finite-strain "
            "constitutive response, plasticity, fracture, dynamic inversion "
            "detection, contact accuracy, real CAD, or product accuracy."
        ),
        "thresholds": {
            "rigid_force_dimensionless_max": RIGID_FORCE_MAX,
            "rigid_stress_dimensionless_max": RIGID_STRESS_MAX,
            "rigid_energy_dimensionless_max": RIGID_ENERGY_MAX,
            "balance_dimensionless_max": BALANCE_MAX,
            "jacobian_error_max": JACOBIAN_ERROR_MAX,
            "oracle_force_relative_max": ORACLE_FORCE_REL_MAX,
            "oracle_stress_relative_max": ORACLE_STRESS_REL_MAX,
            "oracle_energy_relative_max": ORACLE_ENERGY_REL_MAX,
            "covariance_force_relative_max": COVARIANCE_FORCE_REL_MAX,
            "covariance_stress_relative_max": COVARIANCE_STRESS_REL_MAX,
            "covariance_energy_relative_max": COVARIANCE_ENERGY_REL_MAX,
            "tiny_strain_force_dimensionless_max": TINY_STRAIN_FORCE_DIMENSIONLESS_MAX,
            "tiny_strain_force_relative_max": TINY_STRAIN_FORCE_REL_MAX,
            "tiny_strain_energy_relative_max": TINY_STRAIN_ENERGY_REL_MAX,
        },
        "rigid_rotation_cases": [
            _rigid_rotation_case(angle) for angle in (30.0, 90.0, 150.0, 180.0)
        ],
        "rotated_strain_case": _rotated_strain_case(),
        "tiny_strain_case": _tiny_strain_case(),
        "manual_inversion_rejected": _manual_inversion_rejected(),
        "notes": ["dynamic_inversion_detection_not_implemented"],
    }
    failures = gate_failures(payload)
    payload["gate"] = {
        "passed": not failures,
        "gate": "REVISE" if failures else "PASS_WITH_NOTES",
        "failure_reasons": failures,
    }
    return payload


def write_markdown(out_dir: Path, payload: dict[str, Any]) -> Path:
    rotated = payload["rotated_strain_case"]
    path = out_dir / "fem_corotational_objectivity.md"
    lines = [
        "# FEM Corotational Tet4 Objectivity R33",
        "",
        f"- Gate: `{payload['gate']['gate']}`",
        f"- Independent oracle force error: `{rotated['force_oracle_relative_error']:.6e}`",
        f"- Independent oracle stress error: `{rotated['stress_oracle_relative_error']:.6e}`",
        f"- Independent oracle energy error: `{rotated['energy_oracle_relative_error']:.6e}`",
        f"- Force covariance error: `{rotated['force_covariance_relative_error']:.6e}`",
        f"- Stress covariance error: `{rotated['stress_covariance_relative_error']:.6e}`",
        f"- Energy covariance error: `{rotated['energy_covariance_relative_error']:.6e}`",
        "",
        "## Rigid Rotation",
        "",
        "| Angle | Force | Stress | Energy | Force balance | Moment balance | J error |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in payload["rigid_rotation_cases"]:
        lines.append(
            f"| {case['angle_deg']:.0f} deg | {case['force_dimensionless']:.3e} | "
            f"{case['stress_dimensionless']:.3e} | {case['energy_dimensionless']:.3e} | "
            f"{case['resultant_force_dimensionless']:.3e} | "
            f"{case['resultant_moment_dimensionless']:.3e} | "
            f"{case['jacobian_error']:.3e} |"
        )
    lines.extend([
        "",
        "## Boundary",
        "",
        payload["claim_boundary"],
        "",
        "The note `dynamic_inversion_detection_not_implemented` means manual "
        "corotational states reject non-positive `det(F)`, while a future "
        "runtime monitor is still required for long impact simulations.",
    ])
    if payload["gate"]["failure_reasons"]:
        lines.extend([
            "",
            "## Failure Reasons",
            "",
            *[f"- `{reason}`" for reason in payload["gate"]["failure_reasons"]],
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_outputs(out_dir: Path, payload: dict[str, Any]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "fem_corotational_objectivity.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown_path = write_markdown(out_dir, payload)
    return {"json": str(json_path), "markdown": str(markdown_path)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    payload = build_payload()
    outputs = write_outputs(args.out_dir, payload)
    print(f"Gate: {payload['gate']['gate']}")
    print(f"JSON: {outputs['json']}")
    print(f"Markdown: {outputs['markdown']}")
    return 0 if payload["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
