"""Minimal Agent loop for Lenovo-style electronic-product drop studies.

This script is intentionally small and deterministic.  It demonstrates the
workflow expected by the Lenovo PPT: expand a standard, run cases, inspect
simulation histories, and emit a report with risk proxies and suggestions.

The built-in geometry is a coarse proxy body for CI/demo.  Real delivery must
replace it with named regions from product CAD/mesh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.solid import FemSolid
from simtalks.solid.drop_study import (
    DropCase,
    RigidPlaneTarget,
    WeightDropContactCase,
    WeightDropEquivalentCase,
    concrete_vinyl_target,
    impact_velocity_from_height,
    lauan_wood_target,
    lenovo_h112_contact_cases,
    lenovo_h112_equivalent_cases,
    lenovo_h112_weight_drop_spec,
    lenovo_h117_bare_system_cases,
    run_equivalent_weight_drop,
    run_fem_drop_study,
    run_weight_drop_contact,
    steel_plate_target,
    von_mises_stress,
)


H112_REQUIRED_REGIONS = (
    "hard_block_front_edge",
    "hard_block_rear_edge",
    "lcd_panel",
    "battery_pack",
    "top_cover",
    "bottom_cover",
    "hinge",
    "io_left",
    "io_right",
    "structural_frame",
)

H112_CONTACT_VALIDATION_SCHEMA = "lenovo_h112_contact_validation_v1"
PUBLIC_VALIDATION_REPORT_SCHEMA = "lenovo_drop_public_validation_report_v1"
H112_REQUIRED_CONTACT_VALIDATION_LOCATIONS = (
    "front_edge",
    "rear_edge",
    "upside_down_front_edge",
    "upside_down_rear_edge",
)
H112_REQUIRED_CONTACT_VALIDATION_METRICS = (
    "sphere_block_force_time_history",
    "block_uut_force_time_history",
    "active_contact_area",
    "mean_contact_pressure",
    "max_nodal_contact_pressure",
    "block_rotation",
    "energy_balance",
)

H112_CONTACT_VALIDATION_HISTORY_KEYS = {
    "sphere_block_force_time_history": "sphere_block_force",
    "block_uut_force_time_history": "block_patch_force",
    "active_contact_area": "block_patch_active_contact_area_m2",
    "mean_contact_pressure": "block_patch_mean_pressure_Pa",
    "max_nodal_contact_pressure": "block_patch_max_pressure_Pa",
    "energy_balance": "total_tracked_energy",
}

DEFAULT_REGION_RISK_RULES = {
    "lcd_panel": {
        "max_displacement_m": 5.0e-3,
        "max_speed_mps": 15.0,
        "max_von_mises_Pa": 5.0e8,
        "suggestion": "inspect LCD glass support and add local sponge or adhesive support near high-response display regions",
    },
    "battery_pack": {
        "max_displacement_m": 3.0e-3,
        "max_speed_mps": 10.0,
        "max_von_mises_Pa": 3.0e8,
        "suggestion": "increase battery support stiffness or isolation to reduce battery mark and safety risk",
    },
    "top_cover": {
        "max_displacement_m": 6.0e-3,
        "max_speed_mps": 20.0,
        "max_von_mises_Pa": 4.0e8,
        "suggestion": "increase top-cover local stiffness or rib support near the impact path",
    },
    "bottom_cover": {
        "max_displacement_m": 6.0e-3,
        "max_speed_mps": 20.0,
        "max_von_mises_Pa": 4.0e8,
        "suggestion": "increase bottom-cover stiffness or add local support around contact load paths",
    },
    "hinge": {
        "max_displacement_m": 4.0e-3,
        "max_speed_mps": 12.0,
        "max_von_mises_Pa": 4.0e8,
        "suggestion": "review hinge reinforcement and local screw-boss support",
    },
    "io_left": {
        "max_displacement_m": 4.0e-3,
        "max_speed_mps": 12.0,
        "max_von_mises_Pa": 3.0e8,
        "suggestion": "review IO clearance and local cover support near left-side ports",
    },
    "io_right": {
        "max_displacement_m": 4.0e-3,
        "max_speed_mps": 12.0,
        "max_von_mises_Pa": 3.0e8,
        "suggestion": "review IO clearance and local cover support near right-side ports",
    },
    "structural_frame": {
        "max_displacement_m": 8.0e-3,
        "max_speed_mps": 25.0,
        "max_von_mises_Pa": 6.0e8,
        "suggestion": "review structural frame load path and add local reinforcement around high-response regions",
    },
}

DEFAULT_GLOBAL_STRESS_LIMIT = 1.0e30
DEFAULT_H112_SMALL_ANGLE_LIMIT_RAD = 0.25

AGENT_TARGET_CONTACT = {
    "steel_plate": {
        "preset_stiffness_Npm": 5.0e7,
        "agent_stiffness_Npm": 5.0e6,
        "preset_damping_NsPm": 1.0e3,
        "agent_damping_NsPm": 250.0,
    },
    "concrete_with_vinyl_carpet": {
        "preset_stiffness_Npm": 1.0e7,
        "agent_stiffness_Npm": 1.0e6,
        "preset_damping_NsPm": 1.2e3,
        "agent_damping_NsPm": 200.0,
    },
    "lauan_wood": {
        "preset_stiffness_Npm": 5.0e6,
        "agent_stiffness_Npm": 8.0e5,
        "preset_damping_NsPm": 8.0e2,
        "agent_damping_NsPm": 180.0,
    },
}


def proxy_laptop_mesh(length=0.30, width=0.20, thickness=0.018, nx=2, ny=2, nz=1):
    """Return a coarse hexahedral block split into Tet4s.

    This is a CI/demo proxy, not Lenovo geometry.
    """

    xs = np.linspace(-0.5 * length, 0.5 * length, nx + 1)
    ys = np.linspace(-0.5 * width, 0.5 * width, ny + 1)
    zs = np.linspace(0.0, thickness, nz + 1)

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    nodes = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                nodes.append([x, y, z])
    nodes = np.asarray(nodes, dtype=np.float64)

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
    elems = np.asarray(elems, dtype=np.int64)
    return nodes, elems


def _rotation_from_to(source, target):
    source = np.asarray(source, dtype=np.float64)
    source = source / np.linalg.norm(source)
    target = np.asarray(target, dtype=np.float64)
    target = target / np.linalg.norm(target)
    v = np.cross(source, target)
    c = float(np.dot(source, target))
    if c > 1.0 - 1.0e-12:
        return np.eye(3)
    if c < -1.0 + 1.0e-12:
        axis = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        v = np.cross(source, axis)
        v = v / np.linalg.norm(v)
        return -np.eye(3) + 2.0 * np.outer(v, v)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def orientation_vector(orientation: str):
    mapping = {
        "bottom": (0.0, 0.0, -1.0),
        "top": (0.0, 0.0, 1.0),
        "right": (1.0, 0.0, 0.0),
        "left": (-1.0, 0.0, 0.0),
        "front": (0.0, 1.0, 0.0),
        "rear": (0.0, -1.0, 0.0),
        "right_rear_corner": (1.0, -1.0, -1.0),
        "left_rear_corner": (-1.0, -1.0, -1.0),
        "right_front_corner": (1.0, 1.0, -1.0),
        "left_front_corner": (-1.0, 1.0, -1.0),
    }
    if orientation.startswith("corner_"):
        idx = int(orientation.split("_", 1)[1]) - 1
        signs = [
            (1.0, 1.0, 1.0),
            (1.0, 1.0, -1.0),
            (1.0, -1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, 1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (-1.0, -1.0, -1.0),
        ]
        if 0 <= idx < len(signs):
            return signs[idx]
    if orientation not in mapping:
        raise ValueError(f"unsupported orientation {orientation!r}")
    return mapping[orientation]


def orient_nodes_for_drop(nodes: np.ndarray, orientation: str) -> np.ndarray:
    """Rotate proxy geometry so the requested side/corner points downward."""

    centered = nodes - np.mean(nodes, axis=0)
    rot = _rotation_from_to(orientation_vector(orientation), (0.0, 0.0, -1.0))
    out = centered @ rot.T
    out[:, 2] -= np.min(out[:, 2])
    return out


def make_proxy_fem(orientation="bottom"):
    nodes, elems = proxy_laptop_mesh()
    nodes = orient_nodes_for_drop(nodes, orientation)
    return FemSolid(nodes, elems, E=2.0e9, nu=0.30, rho=1200.0, device="cpu",
                    global_damping=0.0)


def _validate_mesh_arrays(nodes, elems, *, source: str):
    nodes = np.asarray(nodes, dtype=np.float64)
    elems = np.asarray(elems, dtype=np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or nodes.shape[0] == 0:
        raise ValueError(f"{source} nodes must be a non-empty (n, 3) array")
    if elems.ndim != 2 or elems.shape[1] != 4 or elems.shape[0] == 0:
        raise ValueError(f"{source} elements must be a non-empty (m, 4) array")
    if not np.all(np.isfinite(nodes)):
        raise ValueError(f"{source} nodes must be finite")
    if elems.min() < 0 or elems.max() >= nodes.shape[0]:
        raise ValueError(f"{source} element node id out of range")
    return nodes, elems


def _read_mesh_json(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("mesh JSON must be an object")
    if "nodes" not in raw or "elements" not in raw:
        raise ValueError("mesh JSON must contain nodes and elements")
    nodes, elems = _validate_mesh_arrays(
        raw["nodes"], raw["elements"], source="mesh JSON")
    material = _read_json_material(raw, nodes, elems)
    material["_mesh_provenance"] = _read_json_mesh_provenance(raw)
    material["_material_failure_provenance"] = (
        _read_json_material_failure_provenance(raw))
    regions = raw.get("regions")
    if regions is not None and not isinstance(regions, dict):
        raise ValueError("mesh JSON regions must be an object")
    return nodes, elems, regions, material


def _validate_mesh_provenance(provenance, *, source: str):
    if provenance is None:
        return {
            "geometry_source": "unspecified_external_mesh",
            "certified_lenovo_geometry": False,
        }
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} provenance must be an object")
    provenance = dict(provenance)
    aliases = {
        "certified_lenovo_geometry": "geometry_certified_lenovo",
        "certification_id": "geometry_certification_id",
        "product_id": "geometry_product_id",
        "mesh_source": "geometry_mesh_source",
        "component_region_source": "geometry_component_region_source",
        "revision": "geometry_revision",
    }
    for canonical, alias in aliases.items():
        if canonical not in provenance and alias in provenance:
            provenance[canonical] = provenance[alias]
    out = {}
    certified = provenance.get("certified_lenovo_geometry", False)
    if isinstance(certified, bool):
        out["certified_lenovo_geometry"] = certified
    elif isinstance(certified, (int, np.integer)) and int(certified) in (0, 1):
        out["certified_lenovo_geometry"] = bool(certified)
    else:
        raise ValueError(
            f"{source} certified_lenovo_geometry must be a boolean")
    for key in (
        "geometry_source",
        "certification_id",
        "product_id",
        "mesh_source",
        "component_region_source",
        "revision",
    ):
        if key in provenance and provenance[key] is not None:
            value = str(provenance[key])
            if not value:
                raise ValueError(f"{source} {key} must not be empty")
            out[key] = value
    out.setdefault("geometry_source", "unspecified_external_mesh")
    if out["certified_lenovo_geometry"] and not out.get("certification_id"):
        raise ValueError(
            f"{source} certified Lenovo geometry requires certification_id")
    return out


def _read_json_mesh_provenance(raw):
    provenance = raw.get("provenance", raw.get("geometry_provenance"))
    return _validate_mesh_provenance(provenance, source="mesh JSON")


def _validate_material_failure_provenance(provenance, *, source: str):
    if provenance is None:
        return {
            "mode": "missing_material_failure_evidence",
            "certified_material_failure": False,
        }
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} material failure provenance must be an object")
    provenance = dict(provenance)
    aliases = {
        "certified_material_failure": (
            "material_failure_certified_lenovo",
            "certified_lenovo_material_failure",
            "certified_material_allowables_and_failure",
        ),
        "certification_id": (
            "material_failure_certification_id",
            "material_certification_id",
        ),
        "material_source": (
            "material_failure_source",
            "failure_source",
        ),
        "failure_model": (
            "failure_model_name",
            "material_failure_model",
        ),
        "calibration_dataset_id": (
            "dataset_id",
            "material_failure_calibration_dataset_id",
        ),
        "standard_reference": ("standard", "standard_refs"),
    }
    for canonical, alias_names in aliases.items():
        if canonical in provenance:
            continue
        for alias in alias_names:
            if alias in provenance:
                provenance[canonical] = provenance[alias]
                break

    certified = provenance.get("certified_material_failure", False)
    if isinstance(certified, bool):
        certified_bool = certified
    elif isinstance(certified, (int, np.integer)) and int(certified) in (0, 1):
        certified_bool = bool(certified)
    else:
        raise ValueError(
            f"{source} certified_material_failure must be a boolean")

    out = {
        "mode": (
            "certified_material_failure_v1"
            if certified_bool else "uncertified_material_failure_rules"
        ),
        "certified_material_failure": certified_bool,
    }
    for key in (
        "material_source",
        "failure_model",
        "calibration_dataset_id",
        "certification_id",
        "standard_reference",
        "owner",
        "revision",
        "approval_date",
    ):
        if key in provenance and provenance[key] is not None:
            value = str(provenance[key])
            if not value:
                raise ValueError(f"{source} {key} must not be empty")
            out[key] = value
    out.setdefault("material_source", "unspecified_material_failure_rules")
    if certified_bool:
        for required in ("certification_id", "failure_model",
                         "calibration_dataset_id"):
            if not out.get(required):
                raise ValueError(
                    f"{source} certified material failure evidence requires {required}")
    return out


def _read_json_material_failure_provenance(raw):
    provenance = raw.get(
        "material_failure_provenance",
        raw.get("failure_provenance", raw.get("material_provenance")),
    )
    return _validate_material_failure_provenance(
        provenance, source="mesh JSON")


def _validate_material(material, *, source: str):
    out = dict(material)
    if ("allowable_principal_stress_Pa" in out
            and "allowable_principal_tensile_stress_Pa" not in out):
        out["allowable_principal_tensile_stress_Pa"] = out[
            "allowable_principal_stress_Pa"]
    for key, predicate, message in (
        ("E", lambda v: v > 0.0, "E must be positive"),
        ("nu", lambda v: -1.0 < v < 0.5, "nu must be in (-1, 0.5)"),
        ("rho", lambda v: v > 0.0, "rho must be positive"),
        ("global_damping", lambda v: v >= 0.0, "global_damping must be non-negative"),
        ("allowable_von_mises_Pa", lambda v: v > 0.0,
         "allowable_von_mises_Pa must be positive"),
        ("allowable_principal_tensile_stress_Pa", lambda v: v > 0.0,
         "allowable_principal_tensile_stress_Pa must be positive"),
    ):
        if key not in out:
            continue
        value = float(out[key])
        if not np.isfinite(value):
            raise ValueError(f"{source} {key} must be finite")
        if not predicate(value):
            raise ValueError(f"{source} {message}")
        out[key] = value
    return out


def _validate_required_material(material, *, source: str):
    missing = [key for key in ("E", "nu", "rho") if key not in material]
    if missing:
        raise ValueError(f"{source} missing required material fields: {', '.join(missing)}")
    return _validate_material(material, source=source)


def _tet_volumes(nodes: np.ndarray, elems: np.ndarray, *, source: str):
    x0 = nodes[elems[:, 0]]
    x1 = nodes[elems[:, 1]]
    x2 = nodes[elems[:, 2]]
    x3 = nodes[elems[:, 3]]
    vols = np.abs(np.einsum("ij,ij->i", x1 - x0, np.cross(x2 - x0, x3 - x0))) / 6.0
    if not np.all(np.isfinite(vols)) or np.any(vols <= 0.0):
        raise ValueError(f"{source} contains degenerate Tet4 elements")
    return vols


def _prepare_element_materials(nodes: np.ndarray, elems: np.ndarray, *,
                               names, materials, element_ids, source: str):
    names = [str(name) for name in names]
    if not names:
        raise ValueError(f"{source} must define at least one material")
    elem_ids = np.asarray(element_ids, dtype=np.int64).reshape(-1)
    if elem_ids.size != elems.shape[0]:
        raise ValueError(f"{source} element_material_ids length must match element count")
    if elem_ids.min() < 0 or elem_ids.max() >= len(names):
        raise ValueError(f"{source} element_material_ids out of range")
    mats = [
        _validate_required_material(materials[name], source=f"{source} material {name}")
        for name in names
    ]
    vols = _tet_volumes(nodes, elems, source=source)
    total = float(np.sum(vols))
    fractions = []
    effective = {"E": 0.0, "nu": 0.0, "rho": 0.0, "global_damping": 0.0}
    for i, (name, mat) in enumerate(zip(names, mats)):
        mat_vol = float(np.sum(vols[elem_ids == i]))
        frac = mat_vol / total if total > 0.0 else 0.0
        fractions.append(frac)
        for key in ("E", "nu", "rho"):
            effective[key] += frac * float(mat[key])
        effective["global_damping"] += frac * float(mat.get("global_damping", 0.0))
    e_values = np.asarray([float(mat["E"]) for mat in mats], dtype=np.float64)
    fractions_arr = np.asarray(fractions, dtype=np.float64)
    material_risk_rules = {}
    for name, mat in zip(names, mats):
        rule = {}
        if "allowable_von_mises_Pa" in mat:
            rule["max_von_mises_Pa"] = float(mat["allowable_von_mises_Pa"])
        if "allowable_principal_tensile_stress_Pa" in mat:
            rule["max_principal_tensile_stress_Pa"] = float(
                mat["allowable_principal_tensile_stress_Pa"])
        if "suggestion" in mat:
            rule["suggestion"] = str(mat["suggestion"])
        if rule:
            material_risk_rules[name] = rule
    prepared = {
        "E": np.asarray([float(mats[i]["E"]) for i in elem_ids], dtype=np.float64),
        "nu": np.asarray([float(mats[i]["nu"]) for i in elem_ids], dtype=np.float64),
        "rho": np.asarray([float(mats[i]["rho"]) for i in elem_ids], dtype=np.float64),
        "global_damping": float(effective["global_damping"]),
        "_material_mode": "elementwise_isotropic_v1",
        "_material_names": names,
        "_element_material_ids": elem_ids.copy(),
        "_material_volume_fractions": fractions,
        "_material_count": len(names),
        "_material_risk_rules": material_risk_rules,
        "_effective_E": float(effective["E"]),
        "_effective_nu": float(effective["nu"]),
        "_effective_rho": float(effective["rho"]),
        "_material_E_voigt_bound": float(np.sum(fractions_arr * e_values)),
        "_material_E_reuss_bound": float(1.0 / np.sum(fractions_arr / e_values)),
        "_material_stiffness_contrast": float(np.max(e_values) / np.min(e_values)),
        "_material_solver_note": (
            "FemSolid uses element-wise isotropic E/nu/rho for this mesh; "
            "global_damping is still a volume-fraction averaged scalar."
        ),
    }
    return prepared


def _parse_json_materials(raw, *, source: str):
    materials = raw.get("materials")
    if isinstance(materials, dict):
        names = list(materials)
        records = {str(name): dict(materials[name]) for name in names}
        return [str(name) for name in names], records
    if isinstance(materials, list):
        names = []
        records = {}
        for item in materials:
            if not isinstance(item, dict) or "name" not in item:
                raise ValueError(f"{source} materials list entries must contain name")
            name = str(item["name"])
            record = dict(item)
            record.pop("name")
            names.append(name)
            records[name] = record
        return names, records
    raise ValueError(f"{source} materials must be an object or list")


def _read_json_material(raw, nodes, elems):
    if "materials" not in raw:
        material = raw.get("material", {})
        if not isinstance(material, dict):
            raise ValueError("mesh JSON material must be an object")
        return _validate_material(material, source="mesh JSON material")
    names, materials = _parse_json_materials(raw, source="mesh JSON")
    if "element_material_ids" in raw:
        elem_ids = np.asarray(raw["element_material_ids"], dtype=np.int64)
    elif "element_material_names" in raw:
        name_to_id = {name: i for i, name in enumerate(names)}
        try:
            elem_ids = np.asarray([name_to_id[str(name)]
                                   for name in raw["element_material_names"]],
                                  dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"mesh JSON unknown element material name: {exc}") from exc
    else:
        raise ValueError(
            "mesh JSON materials require element_material_ids or element_material_names")
    return _prepare_element_materials(
        nodes, elems, names=names, materials=materials, element_ids=elem_ids,
        source="mesh JSON")


def _read_npz_regions(data, *, n_node: int):
    names_key = "region_names"
    offsets_key = "region_offsets"
    ids_key = "region_node_ids"
    present = {key for key in (names_key, offsets_key, ids_key) if key in data.files}
    if not present:
        return None
    if present != {names_key, offsets_key, ids_key}:
        raise ValueError(
            "mesh NPZ regions require region_names, region_offsets, and region_node_ids")
    names = np.asarray(data[names_key]).astype(str).reshape(-1)
    offsets = np.asarray(data[offsets_key], dtype=np.int64).reshape(-1)
    node_ids = np.asarray(data[ids_key], dtype=np.int64).reshape(-1)
    if offsets.size != names.size + 1:
        raise ValueError("mesh NPZ region_offsets length must be len(region_names) + 1")
    if offsets.size == 0 or offsets[0] != 0 or offsets[-1] != node_ids.size:
        raise ValueError("mesh NPZ region_offsets must span region_node_ids")
    if np.any(np.diff(offsets) < 0):
        raise ValueError("mesh NPZ region_offsets must be nondecreasing")
    regions = {}
    for i, name in enumerate(names):
        if not name:
            raise ValueError("mesh NPZ region name must not be empty")
        ids = node_ids[offsets[i]:offsets[i + 1]]
        if ids.size and (ids.min() < 0 or ids.max() >= n_node):
            raise ValueError(f"mesh NPZ region node id out of range: {name}")
        regions[str(name)] = ids.copy()
    return regions


def _npz_scalar(data, field: str):
    value = np.asarray(data[field], dtype=np.float64)
    if value.size != 1:
        raise ValueError(f"mesh NPZ {field} must be a scalar")
    return float(value.reshape(-1)[0])


def _npz_optional_string(data, field: str):
    if field not in data.files:
        return None
    value = np.asarray(data[field]).astype(str).reshape(-1)
    if value.size != 1:
        raise ValueError(f"mesh NPZ {field} must be a scalar string")
    out = str(value[0])
    if not out:
        raise ValueError(f"mesh NPZ {field} must not be empty")
    return out


def _read_npz_mesh_provenance(data):
    keys = {
        "geometry_source": "geometry_source",
        "certification_id": "geometry_certification_id",
        "product_id": "geometry_product_id",
        "mesh_source": "geometry_mesh_source",
        "component_region_source": "geometry_component_region_source",
        "revision": "geometry_revision",
    }
    present = {field for field in keys.values() if field in data.files}
    certified_field = "geometry_certified_lenovo"
    if certified_field in data.files:
        present.add(certified_field)
    if not present:
        return _validate_mesh_provenance(None, source="mesh NPZ")
    provenance = {}
    if certified_field in data.files:
        certified = np.asarray(data[certified_field]).reshape(-1)
        if certified.size != 1:
            raise ValueError("mesh NPZ geometry_certified_lenovo must be scalar")
        certified_int = int(certified[0])
        if certified_int not in (0, 1):
            raise ValueError("mesh NPZ geometry_certified_lenovo must be 0 or 1")
        provenance["certified_lenovo_geometry"] = bool(certified_int)
    for key, field in keys.items():
        value = _npz_optional_string(data, field)
        if value is not None:
            provenance[key] = value
    return _validate_mesh_provenance(provenance, source="mesh NPZ")


def _read_npz_material_failure_provenance(data):
    keys = {
        "material_source": "material_failure_source",
        "failure_model": "material_failure_model",
        "calibration_dataset_id": "material_failure_calibration_dataset_id",
        "certification_id": "material_failure_certification_id",
        "standard_reference": "material_failure_standard_reference",
        "owner": "material_failure_owner",
        "revision": "material_failure_revision",
        "approval_date": "material_failure_approval_date",
    }
    present = {field for field in keys.values() if field in data.files}
    certified_field = "material_failure_certified_lenovo"
    if certified_field in data.files:
        present.add(certified_field)
    if not present:
        return _validate_material_failure_provenance(
            None, source="mesh NPZ")
    provenance = {}
    if certified_field in data.files:
        certified = np.asarray(data[certified_field]).reshape(-1)
        if certified.size != 1:
            raise ValueError(
                "mesh NPZ material_failure_certified_lenovo must be scalar")
        certified_int = int(certified[0])
        if certified_int not in (0, 1):
            raise ValueError(
                "mesh NPZ material_failure_certified_lenovo must be 0 or 1")
        provenance["certified_material_failure"] = bool(certified_int)
    for key, field in keys.items():
        value = _npz_optional_string(data, field)
        if value is not None:
            provenance[key] = value
    return _validate_material_failure_provenance(
        provenance, source="mesh NPZ")


def _npz_material_array(data, field: str, count: int, *, required: bool):
    if field not in data.files:
        if required:
            raise ValueError(f"mesh NPZ multi-material input requires {field}")
        return np.zeros(count, dtype=np.float64)
    value = np.asarray(data[field], dtype=np.float64).reshape(-1)
    if value.size != count:
        raise ValueError(f"mesh NPZ {field} length must match material_names")
    return value


def _npz_optional_material_array(data, fields, count: int):
    for field in fields:
        if field in data.files:
            return _npz_material_array(data, field, count, required=True)
    return None


def _read_npz_material(data, nodes, elems):
    if "material_names" in data.files:
        names = np.asarray(data["material_names"]).astype(str).reshape(-1)
        if names.size == 0:
            raise ValueError("mesh NPZ material_names must not be empty")
        if "element_material_ids" not in data.files:
            raise ValueError("mesh NPZ multi-material input requires element_material_ids")
        e_values = _npz_material_array(data, "material_E", names.size, required=True)
        nu_values = _npz_material_array(data, "material_nu", names.size, required=True)
        rho_values = _npz_material_array(data, "material_rho", names.size, required=True)
        damping_values = _npz_material_array(
            data, "material_global_damping", names.size, required=False)
        allowable_vm = _npz_optional_material_array(
            data, ("material_allowable_von_mises_Pa",), names.size)
        allowable_principal = _npz_optional_material_array(data, (
            "material_allowable_principal_tensile_stress_Pa",
            "material_allowable_principal_stress_Pa",
        ), names.size)
        materials = {}
        for i, name in enumerate(names):
            record = {
                "E": e_values[i],
                "nu": nu_values[i],
                "rho": rho_values[i],
                "global_damping": damping_values[i],
            }
            if allowable_vm is not None:
                record["allowable_von_mises_Pa"] = allowable_vm[i]
            if allowable_principal is not None:
                record["allowable_principal_tensile_stress_Pa"] = allowable_principal[i]
            materials[str(name)] = record
        return _prepare_element_materials(
            nodes,
            elems,
            names=[str(name) for name in names],
            materials=materials,
            element_ids=np.asarray(data["element_material_ids"], dtype=np.int64),
            source="mesh NPZ",
        )

    material = {}
    for field, key in (
        ("material_E", "E"),
        ("material_nu", "nu"),
        ("material_rho", "rho"),
        ("material_global_damping", "global_damping"),
        ("material_allowable_von_mises_Pa", "allowable_von_mises_Pa"),
        ("material_allowable_principal_tensile_stress_Pa",
         "allowable_principal_tensile_stress_Pa"),
        ("material_allowable_principal_stress_Pa",
         "allowable_principal_stress_Pa"),
    ):
        if field not in data.files:
            continue
        material[key] = _npz_scalar(data, field)
    return _validate_material(material, source="mesh NPZ material")


def _read_mesh_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if "nodes" not in data.files or "elements" not in data.files:
            raise ValueError("mesh NPZ must contain nodes and elements")
        nodes, elems = _validate_mesh_arrays(
            data["nodes"], data["elements"], source="mesh NPZ")
        regions = _read_npz_regions(data, n_node=nodes.shape[0])
        material = _read_npz_material(data, nodes, elems)
        material["_mesh_provenance"] = _read_npz_mesh_provenance(data)
        material["_material_failure_provenance"] = (
            _read_npz_material_failure_provenance(data))
    return nodes, elems, regions, material


def _read_mesh_input(mesh_json: Path | None = None,
                     mesh_npz: Path | None = None):
    if mesh_json is not None and mesh_npz is not None:
        raise ValueError("use only one of --mesh-json or --mesh-npz")
    if mesh_npz is not None:
        return _read_mesh_npz(mesh_npz)
    if mesh_json is not None:
        return _read_mesh_json(mesh_json)
    return None


def make_mesh_fem(mesh_json: Path | None = None, mesh_npz: Path | None = None,
                  orientation="bottom", *, mesh_data=None):
    if mesh_data is None:
        mesh_data = _read_mesh_input(mesh_json=mesh_json, mesh_npz=mesh_npz)
        if mesh_data is None:
            raise ValueError("mesh_json, mesh_npz, or mesh_data is required")
    nodes, elems, _, material = mesh_data
    nodes = orient_nodes_for_drop(nodes, orientation)
    return FemSolid(
        nodes,
        elems,
        E=material.get("E", 2.0e9),
        nu=material.get("nu", 0.30),
        rho=material.get("rho", 1200.0),
        device=str(material.get("device", "cpu")),
        global_damping=float(material.get("global_damping", 0.0)),
    )


def _select_nodes(nodes, *, x=None, y=None, z=None):
    mask = np.ones(nodes.shape[0], dtype=bool)
    for axis, limits in enumerate((x, y, z)):
        if limits is None:
            continue
        lo, hi = limits
        if lo is not None:
            mask &= nodes[:, axis] >= lo
        if hi is not None:
            mask &= nodes[:, axis] <= hi
    return np.flatnonzero(mask)


def proxy_named_regions(nodes: np.ndarray) -> dict[str, list[int]]:
    """Create deterministic named regions for the coarse proxy laptop body."""

    pts = np.asarray(nodes, dtype=np.float64)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    span = np.maximum(hi - lo, 1.0e-12)
    tol = 1.0e-9
    x_mid = 0.5 * (lo[0] + hi[0])
    y_mid = 0.5 * (lo[1] + hi[1])
    x_band = 0.35 * span[0]
    y_band = 0.35 * span[1]

    top = _select_nodes(pts, z=(hi[2] - tol, None))
    bottom = _select_nodes(pts, z=(None, lo[2] + tol))
    left = _select_nodes(pts, x=(None, lo[0] + tol))
    right = _select_nodes(pts, x=(hi[0] - tol, None))
    front_top = _select_nodes(pts, y=(hi[1] - tol, None), z=(hi[2] - tol, None))
    rear_top = _select_nodes(pts, y=(None, lo[1] + tol), z=(hi[2] - tol, None))
    rear = _select_nodes(pts, y=(None, lo[1] + tol))

    central_top = _select_nodes(
        pts,
        x=(x_mid - x_band, x_mid + x_band),
        y=(y_mid - y_band, y_mid + y_band),
        z=(hi[2] - tol, None),
    )
    central_bottom = _select_nodes(
        pts,
        x=(x_mid - x_band, x_mid + x_band),
        y=(y_mid - y_band, y_mid + y_band),
        z=(None, lo[2] + tol),
    )
    perimeter = np.unique(np.concatenate([left, right, rear, front_top]))

    return {
        "hard_block_front_edge": front_top.tolist(),
        "hard_block_rear_edge": rear_top.tolist(),
        "lcd_panel": top.tolist(),
        "battery_pack": central_bottom.tolist(),
        "top_cover": top.tolist(),
        "bottom_cover": bottom.tolist(),
        "hinge": rear.tolist(),
        "io_left": left.tolist(),
        "io_right": right.tolist(),
        "structural_frame": perimeter.tolist(),
    }


def validate_named_regions(regions, *, n_node: int,
                           required=H112_REQUIRED_REGIONS) -> dict[str, np.ndarray]:
    missing = [name for name in required if name not in regions]
    if missing:
        raise ValueError(f"missing_named_regions: {', '.join(missing)}")
    normalized: dict[str, np.ndarray] = {}
    for name, ids in regions.items():
        arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"empty_named_region: {name}")
        if arr.min() < 0 or arr.max() >= n_node:
            raise ValueError(f"named_region_node_out_of_range: {name}")
        normalized[str(name)] = np.unique(arr)
    return normalized


def normalize_named_regions(regions, *, n_node: int) -> dict[str, np.ndarray]:
    normalized: dict[str, np.ndarray] = {}
    for name, ids in regions.items():
        arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"empty_named_region: {name}")
        if arr.min() < 0 or arr.max() >= n_node:
            raise ValueError(f"named_region_node_out_of_range: {name}")
        normalized[str(name)] = np.unique(arr)
    return normalized


def load_named_regions(path: Path, *, n_node: int) -> dict[str, np.ndarray]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    regions = raw.get("regions", raw)
    if not isinstance(regions, dict):
        raise ValueError("named region file must be a JSON object or contain a regions object")
    return validate_named_regions(regions, n_node=n_node)


def make_model(orientation="bottom", *, mesh_json: Path | None = None,
               mesh_npz: Path | None = None,
               mesh_data=None,
               regions_json: Path | None = None,
               require_regions: bool = True):
    mesh_regions = None
    if mesh_json is None and mesh_npz is None:
        fem = make_proxy_fem(orientation)
        canonical_nodes, _ = proxy_laptop_mesh()
        regions = proxy_named_regions(canonical_nodes)
    else:
        if mesh_data is None:
            mesh_data = _read_mesh_input(mesh_json=mesh_json, mesh_npz=mesh_npz)
        _, _, mesh_regions, _ = mesh_data
        fem = make_mesh_fem(
            mesh_json=mesh_json,
            mesh_npz=mesh_npz,
            orientation=orientation,
            mesh_data=mesh_data,
        )
        regions = mesh_regions

    if regions_json is not None:
        regions = load_named_regions(regions_json, n_node=fem.n_node)
    elif regions is not None:
        if require_regions:
            regions = validate_named_regions(regions, n_node=fem.n_node)
        else:
            regions = normalize_named_regions(regions, n_node=fem.n_node)
    elif require_regions:
        source = str(mesh_npz or mesh_json) if (
            mesh_json is not None or mesh_npz is not None) else "proxy model"
        raise ValueError(f"missing_named_regions: {source}")
    else:
        regions = {}
    return fem, regions


def make_proxy_model(orientation="bottom", *, regions_json: Path | None = None):
    return make_model(orientation, regions_json=regions_json, require_regions=True)


def region_response_summary(fem, regions, initial_positions):
    pos = fem.positions().astype(np.float64)
    vel = fem.velocities().astype(np.float64)
    initial = np.asarray(initial_positions, dtype=np.float64)
    conn = fem.conn.numpy().astype(np.int64).reshape(fem.n_elem, 4)
    elem_vm = von_mises_stress(fem.element_stresses()).astype(np.float64)
    summary = {}
    for name, ids in regions.items():
        arr = np.asarray(ids, dtype=np.int64)
        disp = np.linalg.norm(pos[arr] - initial[arr], axis=1)
        speed = np.linalg.norm(vel[arr], axis=1)
        elem_mask = np.any(np.isin(conn, arr), axis=1)
        region_vm = elem_vm[elem_mask]
        if region_vm.size == 0:
            max_vm = 0.0
            mean_vm = 0.0
        else:
            max_vm = float(np.max(region_vm))
            mean_vm = float(np.mean(region_vm))
        summary[name] = {
            "node_count": int(arr.size),
            "max_displacement_m": float(np.max(disp)),
            "mean_displacement_m": float(np.mean(disp)),
            "max_speed_mps": float(np.max(speed)),
            "mean_speed_mps": float(np.mean(speed)),
            "max_von_mises_Pa": max_vm,
            "mean_von_mises_Pa": mean_vm,
        }
    return summary


def region_response_for_report(result, fem, regions, initial_positions):
    temporal = result.histories.get("region_response_peak")
    if isinstance(temporal, dict):
        return temporal
    return region_response_summary(fem, regions, initial_positions)


_REGION_RULE_METADATA_KEYS = {
    "regions",
    "acceptance_provenance",
    "criteria_provenance",
}


def _region_rules_payload(overrides):
    if not isinstance(overrides, dict):
        raise ValueError("region risk rules must be a JSON object")
    raw = overrides.get("regions")
    if raw is None:
        raw = {
            key: value for key, value in overrides.items()
            if key not in _REGION_RULE_METADATA_KEYS
        }
    if not isinstance(raw, dict):
        raise ValueError("region risk rules must be an object or contain a regions object")
    return raw


def _validate_acceptance_provenance(provenance, *, source: str,
                                    default_mode: str):
    if provenance is None:
        return {
            "mode": default_mode,
            "certified_lenovo_acceptance": False,
        }
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} acceptance provenance must be an object")
    provenance = dict(provenance)
    aliases = {
        "certified_lenovo_acceptance": (
            "acceptance_certified_lenovo",
            "certified_acceptance_criteria",
        ),
        "certification_id": (
            "acceptance_certification_id",
            "criteria_certification_id",
        ),
        "criteria_source": ("acceptance_source",),
        "standard_reference": ("standard", "standard_refs"),
        "calibration_dataset_id": ("dataset_id",),
    }
    for canonical, alias_names in aliases.items():
        if canonical in provenance:
            continue
        for alias in alias_names:
            if alias in provenance:
                provenance[canonical] = provenance[alias]
                break

    certified = provenance.get("certified_lenovo_acceptance", False)
    if isinstance(certified, bool):
        certified_bool = certified
    elif isinstance(certified, (int, np.integer)) and int(certified) in (0, 1):
        certified_bool = bool(certified)
    else:
        raise ValueError(
            f"{source} certified_lenovo_acceptance must be a boolean")

    out = {
        "mode": (
            "certified_lenovo_acceptance_v1"
            if certified_bool else "custom_uncertified_region_rules"
        ),
        "certified_lenovo_acceptance": certified_bool,
    }
    for key in (
        "criteria_source",
        "certification_id",
        "standard_reference",
        "owner",
        "revision",
        "approval_date",
        "calibration_dataset_id",
    ):
        if key in provenance and provenance[key] is not None:
            value = str(provenance[key])
            if not value:
                raise ValueError(f"{source} {key} must not be empty")
            out[key] = value
    out.setdefault("criteria_source", "unspecified_custom_region_rules")
    if certified_bool and not out.get("certification_id"):
        raise ValueError(
            f"{source} certified Lenovo acceptance criteria requires certification_id")
    return out


def acceptance_scope_from_region_rules(path: Path | None):
    if path is None:
        return {
            "mode": "default_uncalibrated_proxy_limits",
            "certified_lenovo_acceptance": False,
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("region risk rules must be a JSON object")
    provenance = raw.get("acceptance_provenance", raw.get("criteria_provenance"))
    return _validate_acceptance_provenance(
        provenance,
        source="region rules JSON",
        default_mode="custom_uncertified_region_rules",
    )


def _canonical_correlation_standard(value):
    text = str(value).strip()
    if not text:
        raise ValueError("correlation standard must not be empty")
    normalized = text.lower().replace("_", "-")
    if "h1-12" in normalized or "h112" in normalized:
        return "H1-12 Weight Drop Test"
    if "h1-17" in normalized or "h117" in normalized:
        return "H1-17 Bare System Drop Test"
    return text


def _required_correlation_standards(case_manifest):
    standards = []
    for case in case_manifest.get("cases", []):
        standard = _canonical_correlation_standard(case.get("standard", "unknown"))
        if standard not in standards:
            standards.append(standard)
    return standards


def _validate_correlation_provenance(provenance, *, source: str):
    if provenance is None:
        return {
            "mode": "missing_experimental_correlation",
            "certified_lenovo_correlation": False,
        }
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} correlation provenance must be an object")
    provenance = dict(provenance)
    aliases = {
        "certified_lenovo_correlation": (
            "correlation_certified_lenovo",
            "certified_experimental_correlation",
            "certified_correlation",
        ),
        "certification_id": (
            "correlation_certification_id",
            "experimental_correlation_certification_id",
        ),
        "dataset_id": (
            "correlation_dataset_id",
            "experimental_correlation_dataset_id",
            "calibration_dataset_id",
        ),
        "correlation_source": (
            "source",
            "experimental_correlation_source",
        ),
        "standard_reference": ("standard", "standard_refs"),
    }
    for canonical, alias_names in aliases.items():
        if canonical in provenance:
            continue
        for alias in alias_names:
            if alias in provenance:
                provenance[canonical] = provenance[alias]
                break

    certified = provenance.get("certified_lenovo_correlation", False)
    if isinstance(certified, bool):
        certified_bool = certified
    elif isinstance(certified, (int, np.integer)) and int(certified) in (0, 1):
        certified_bool = bool(certified)
    else:
        raise ValueError(
            f"{source} certified_lenovo_correlation must be a boolean")

    out = {
        "mode": (
            "certified_correlation_provenance_v1"
            if certified_bool else "uncertified_correlation_provenance"
        ),
        "certified_lenovo_correlation": certified_bool,
    }
    for key in (
        "correlation_source",
        "certification_id",
        "dataset_id",
        "standard_reference",
        "owner",
        "revision",
        "approval_date",
    ):
        if key in provenance and provenance[key] is not None:
            value = str(provenance[key])
            if not value:
                raise ValueError(f"{source} {key} must not be empty")
            out[key] = value
    if certified_bool:
        for required in ("certification_id", "dataset_id", "correlation_source"):
            if not out.get(required):
                raise ValueError(
                    f"{source} certified correlation evidence requires {required}")
    out.setdefault("correlation_source", "unspecified_experimental_correlation")
    return out


def _read_correlation_coverage(raw, *, source: str):
    coverage = raw.get("standards", raw.get("standard_coverage", []))
    if coverage is None:
        coverage = []
    if isinstance(coverage, dict):
        coverage = [
            dict(value, standard=standard) if isinstance(value, dict)
            else {"standard": standard, "evidence": value}
            for standard, value in coverage.items()
        ]
    if not isinstance(coverage, list):
        raise ValueError(f"{source} standard coverage must be a list or object")

    out = []
    for index, item in enumerate(coverage):
        item_source = f"{source} standard coverage[{index}]"
        if isinstance(item, str):
            raw_standard = item
            entry = {}
        elif isinstance(item, dict):
            entry = dict(item)
            raw_standard = entry.get(
                "standard",
                entry.get("standard_name", entry.get("name")),
            )
        else:
            raise ValueError(f"{item_source} must be a string or object")
        if raw_standard is None:
            raise ValueError(f"{item_source} requires standard")
        standard = _canonical_correlation_standard(raw_standard)
        normalized = {"standard": standard}
        if "test_count" in entry and entry["test_count"] is not None:
            test_count = int(entry["test_count"])
            if test_count < 0:
                raise ValueError(f"{item_source} test_count must be non-negative")
            normalized["test_count"] = test_count
        if ("max_response_error_pct" in entry
                and entry["max_response_error_pct"] is not None):
            error_pct = float(entry["max_response_error_pct"])
            if error_pct < 0.0:
                raise ValueError(
                    f"{item_source} max_response_error_pct must be non-negative")
            normalized["max_response_error_pct"] = error_pct
        if "correlation_rating" in entry and entry["correlation_rating"] is not None:
            rating = str(entry["correlation_rating"])
            if not rating:
                raise ValueError(f"{item_source} correlation_rating must not be empty")
            normalized["correlation_rating"] = rating
        for key in (
            "dataset_id",
            "evidence_id",
            "response_quantity",
            "notes",
        ):
            if key in entry and entry[key] is not None:
                value = str(entry[key])
                if not value:
                    raise ValueError(f"{item_source} {key} must not be empty")
                normalized[key] = value
        out.append(normalized)
    return out


def correlation_scope_from_json(path: Path | None, case_manifest):
    required_standards = _required_correlation_standards(case_manifest)
    if path is None:
        return {
            "mode": "missing_experimental_correlation",
            "certified_lenovo_correlation": False,
            "required_standards": required_standards,
            "covered_standards": [],
            "missing_standards": required_standards,
            "adequate_standard_coverage": False,
        }

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("correlation evidence must be a JSON object")
    schema_version = raw.get("schema_version", "lenovo_drop_correlation_v1")
    if schema_version != "lenovo_drop_correlation_v1":
        raise ValueError(
            "correlation evidence schema_version must be lenovo_drop_correlation_v1")
    provenance = raw.get(
        "provenance",
        raw.get("correlation_provenance",
                raw.get("experimental_correlation_provenance")),
    )
    provenance_scope = _validate_correlation_provenance(
        provenance, source="correlation JSON")
    coverage = _read_correlation_coverage(raw, source="correlation JSON")
    covered_standards = []
    for item in coverage:
        standard = item["standard"]
        if standard not in covered_standards:
            covered_standards.append(standard)
    missing_standards = [
        standard for standard in required_standards
        if standard not in covered_standards
    ]
    adequate_coverage = bool(required_standards) and not missing_standards
    certified = bool(provenance_scope.get("certified_lenovo_correlation", False))
    delivery_ready = certified and adequate_coverage
    mode = (
        "certified_experimental_correlation_v1"
        if delivery_ready else "partial_experimental_correlation_v1"
    )
    return {
        "mode": mode,
        "schema_version": schema_version,
        "source_file": str(path),
        "certified_lenovo_correlation": certified,
        "provenance": provenance_scope,
        "required_standards": required_standards,
        "covered_standards": covered_standards,
        "missing_standards": missing_standards,
        "adequate_standard_coverage": adequate_coverage,
        "standard_coverage": coverage,
    }


def _canonical_h112_validation_location(value):
    text = str(value).strip()
    if not text:
        raise ValueError("H1-12 contact validation location must not be empty")
    normalized = text.lower().replace("-", "_").replace(" ", "_")
    for prefix in ("h112_weight_drop_contact_", "h112_weight_drop_"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
    if normalized not in H112_REQUIRED_CONTACT_VALIDATION_LOCATIONS:
        raise ValueError(f"unsupported H1-12 contact validation location {value!r}")
    return normalized


def _canonical_h112_validation_metric(value):
    text = str(value).strip()
    if not text:
        raise ValueError("H1-12 contact validation metric must not be empty")
    return text.lower().replace("-", "_").replace(" ", "_")


def _required_h112_contact_validation_locations(case_manifest):
    locations = []
    for case in case_manifest.get("cases", []):
        if case.get("standard") != "H1-12 Weight Drop Test":
            continue
        if case.get("run_path") != "run_weight_drop_contact":
            continue
        location = _canonical_h112_validation_location(case.get("location"))
        if location not in locations:
            locations.append(location)
    return locations


def _validate_h112_contact_validation_provenance(provenance, *, source: str):
    if provenance is None:
        return {
            "mode": "missing_h112_contact_validation",
            "certified_h112_contact_validation": False,
        }
    if not isinstance(provenance, dict):
        raise ValueError(f"{source} provenance must be an object")
    provenance = dict(provenance)
    aliases = {
        "certified_h112_contact_validation": (
            "contact_validation_certified_lenovo",
            "certified_contact_validation",
            "certified_h112_validation",
        ),
        "certification_id": (
            "contact_validation_certification_id",
            "h112_contact_validation_certification_id",
        ),
        "dataset_id": (
            "contact_validation_dataset_id",
            "h112_contact_validation_dataset_id",
        ),
        "validation_source": (
            "source",
            "contact_validation_source",
            "h112_contact_validation_source",
        ),
    }
    for canonical, alias_names in aliases.items():
        if canonical in provenance:
            continue
        for alias in alias_names:
            if alias in provenance:
                provenance[canonical] = provenance[alias]
                break

    certified = provenance.get("certified_h112_contact_validation", False)
    if isinstance(certified, bool):
        certified_bool = certified
    elif isinstance(certified, (int, np.integer)) and int(certified) in (0, 1):
        certified_bool = bool(certified)
    else:
        raise ValueError(
            f"{source} certified_h112_contact_validation must be a boolean")

    out = {
        "mode": (
            "certified_h112_contact_validation_provenance_v1"
            if certified_bool else "uncertified_h112_contact_validation_provenance"
        ),
        "certified_h112_contact_validation": certified_bool,
    }
    for key in (
        "certification_id",
        "dataset_id",
        "validation_source",
        "owner",
        "revision",
        "approval_date",
    ):
        if key in provenance and provenance[key] is not None:
            value = str(provenance[key])
            if not value:
                raise ValueError(f"{source} {key} must not be empty")
            out[key] = value
    if certified_bool:
        for required in ("certification_id", "dataset_id", "validation_source"):
            if not out.get(required):
                raise ValueError(
                    f"{source} certified H1-12 contact validation requires {required}")
    out.setdefault("validation_source", "unspecified_h112_contact_validation")
    return out


def _read_h112_contact_validation_metrics(raw, *, source: str):
    raw_metrics = raw.get("metrics", raw.get("required_metrics", []))
    if raw_metrics is None:
        raw_metrics = []
    if isinstance(raw_metrics, dict):
        raw_metrics = list(raw_metrics)
    if not isinstance(raw_metrics, list):
        raise ValueError(f"{source} metrics must be a list or object")
    metrics = []
    for index, item in enumerate(raw_metrics):
        item_source = f"{source} metrics[{index}]"
        raw_metric = item.get("metric") if isinstance(item, dict) else item
        if raw_metric is None:
            raise ValueError(f"{item_source} requires metric")
        metric = _canonical_h112_validation_metric(raw_metric)
        if metric not in metrics:
            metrics.append(metric)
    return metrics


def _read_h112_contact_validation_cases(raw, *, source: str):
    raw_cases = raw.get("cases", raw.get("case_coverage", []))
    if raw_cases is None:
        raw_cases = []
    if isinstance(raw_cases, dict):
        raw_cases = [
            dict(value, location=location) if isinstance(value, dict)
            else {"location": location, "evidence": value}
            for location, value in raw_cases.items()
        ]
    if not isinstance(raw_cases, list):
        raise ValueError(f"{source} case coverage must be a list or object")
    out = []
    for index, item in enumerate(raw_cases):
        item_source = f"{source} case coverage[{index}]"
        if isinstance(item, str):
            location = _canonical_h112_validation_location(item)
            entry = {}
        elif isinstance(item, dict):
            entry = dict(item)
            raw_location = entry.get(
                "location", entry.get("h112_location", entry.get("name")))
            if raw_location is None:
                raise ValueError(f"{item_source} requires location")
            location = _canonical_h112_validation_location(raw_location)
        else:
            raise ValueError(f"{item_source} must be a string or object")
        normalized = {"location": location}
        case_metrics = entry.get("metrics", entry.get("validated_metrics", []))
        if case_metrics is not None:
            if isinstance(case_metrics, dict):
                case_metrics = list(case_metrics)
            if not isinstance(case_metrics, list):
                raise ValueError(f"{item_source} metrics must be a list or object")
            normalized_metrics = []
            for metric_index, metric in enumerate(case_metrics):
                raw_metric = (
                    metric.get("metric") if isinstance(metric, dict) else metric)
                if raw_metric is None:
                    raise ValueError(
                        f"{item_source} metrics[{metric_index}] requires metric")
                normalized_metrics.append(
                    _canonical_h112_validation_metric(raw_metric))
            normalized["metrics"] = normalized_metrics
        for key in (
            "evidence_id",
            "dataset_id",
            "baseline_model",
            "max_force_error_pct",
            "max_pressure_error_pct",
            "notes",
        ):
            if key in entry and entry[key] is not None:
                value = entry[key]
                if key.endswith("_pct"):
                    value = float(value)
                    if value < 0.0:
                        raise ValueError(f"{item_source} {key} must be non-negative")
                else:
                    value = str(value)
                    if not value:
                        raise ValueError(f"{item_source} {key} must not be empty")
                normalized[key] = value
        for key in ("reference_histories", "reference_response", "tolerances"):
            if key in entry and entry[key] is not None:
                if not isinstance(entry[key], dict):
                    raise ValueError(f"{item_source} {key} must be an object")
                normalized[key] = dict(entry[key])
        out.append(normalized)
    return out


def h112_contact_validation_scope_from_json(
    path: Path | None,
    case_manifest,
):
    h112_model = case_manifest.get("h112_model")
    expected_solver_model = (
        h112_solver_model_name(h112_model) if h112_model is not None else None)
    required_locations = _required_h112_contact_validation_locations(case_manifest)
    required_metrics = list(H112_REQUIRED_CONTACT_VALIDATION_METRICS)
    if path is None:
        return {
            "mode": "missing_h112_contact_validation",
            "certified_h112_contact_validation": False,
            "required_locations": required_locations,
            "covered_locations": [],
            "missing_locations": required_locations,
            "adequate_case_coverage": False,
            "required_metrics": required_metrics,
            "covered_metrics": [],
            "missing_metrics": required_metrics,
            "adequate_metric_coverage": False,
            "h112_model_matches_current": False,
            "solver_model_matches_current": False,
            "delivery_ready": False,
        }

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("H1-12 contact validation evidence must be a JSON object")
    schema_version = raw.get("schema_version", H112_CONTACT_VALIDATION_SCHEMA)
    if schema_version != H112_CONTACT_VALIDATION_SCHEMA:
        raise ValueError(
            "H1-12 contact validation schema_version must be "
            f"{H112_CONTACT_VALIDATION_SCHEMA}")
    provenance = raw.get(
        "provenance",
        raw.get("contact_validation_provenance",
                raw.get("h112_contact_validation_provenance")),
    )
    provenance_scope = _validate_h112_contact_validation_provenance(
        provenance, source="H1-12 contact validation JSON")
    model_reference = dict(raw.get("model_reference", {}))
    if not isinstance(model_reference, dict):
        raise ValueError(
            "H1-12 contact validation JSON model_reference must be an object")
    reference_h112_model = model_reference.get("h112_model", raw.get("h112_model"))
    reference_solver_model = model_reference.get(
        "solver_model", raw.get("solver_model"))
    if reference_h112_model is not None:
        reference_h112_model = str(reference_h112_model)
    if reference_solver_model is not None:
        reference_solver_model = str(reference_solver_model)
    h112_model_matches = (
        reference_h112_model == h112_model if reference_h112_model is not None
        else False
    )
    solver_model_matches = (
        reference_solver_model == expected_solver_model
        if reference_solver_model is not None else False
    )

    metric_coverage = _read_h112_contact_validation_metrics(
        raw, source="H1-12 contact validation JSON")
    case_coverage = _read_h112_contact_validation_cases(
        raw, source="H1-12 contact validation JSON")
    covered_locations = []
    covered_metrics = list(metric_coverage)
    for item in case_coverage:
        location = item["location"]
        if location not in covered_locations:
            covered_locations.append(location)
        for metric in item.get("metrics", []):
            if metric not in covered_metrics:
                covered_metrics.append(metric)

    missing_locations = [
        location for location in required_locations
        if location not in covered_locations
    ]
    missing_metrics = [
        metric for metric in required_metrics
        if metric not in covered_metrics
    ]
    adequate_case_coverage = bool(required_locations) and not missing_locations
    adequate_metric_coverage = bool(required_metrics) and not missing_metrics
    certified = bool(provenance_scope.get(
        "certified_h112_contact_validation", False))
    metadata_ready = (
        certified
        and adequate_case_coverage
        and adequate_metric_coverage
        and h112_model_matches
        and solver_model_matches
    )
    return {
        "mode": "partial_h112_contact_validation_v1",
        "schema_version": schema_version,
        "source_file": str(path),
        "certified_h112_contact_validation": certified,
        "provenance": provenance_scope,
        "model_reference": {
            "h112_model": reference_h112_model,
            "solver_model": reference_solver_model,
        },
        "expected_model_reference": {
            "h112_model": h112_model,
            "solver_model": expected_solver_model,
        },
        "h112_model_matches_current": h112_model_matches,
        "solver_model_matches_current": solver_model_matches,
        "required_locations": required_locations,
        "covered_locations": covered_locations,
        "missing_locations": missing_locations,
        "adequate_case_coverage": adequate_case_coverage,
        "required_metrics": required_metrics,
        "covered_metrics": covered_metrics,
        "missing_metrics": missing_metrics,
        "adequate_metric_coverage": adequate_metric_coverage,
        "metric_coverage": metric_coverage,
        "case_coverage": case_coverage,
        "metadata_ready": metadata_ready,
        "delivery_ready": False,
    }


def merge_region_risk_rules(overrides=None):
    rules = {name: dict(rule) for name, rule in DEFAULT_REGION_RISK_RULES.items()}
    if overrides is None:
        return rules
    raw = _region_rules_payload(overrides)
    for name, rule in raw.items():
        if not isinstance(rule, dict):
            raise ValueError(f"region risk rule must be an object: {name}")
        current = dict(rules.get(str(name), {}))
        for key, value in rule.items():
            if key in {"max_displacement_m", "max_speed_mps", "max_von_mises_Pa"}:
                value = float(value)
                if value < 0.0:
                    raise ValueError(f"{key} must be non-negative for region {name}")
            current[str(key)] = value
        rules[str(name)] = current
    return rules


def load_region_risk_rules(path: Path | None):
    if path is None:
        return merge_region_risk_rules()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return merge_region_risk_rules(raw)


def region_risk_diagnostics(region_response, rules):
    if not region_response:
        return {"available": False, "risk_count": 0, "risks": []}
    risks = []
    for region, response in region_response.items():
        rule = rules.get(region)
        if not rule:
            continue
        for metric, reason in (
            ("max_displacement_m", "region_displacement_proxy_exceeds_limit"),
            ("max_speed_mps", "region_speed_proxy_exceeds_limit"),
            ("max_von_mises_Pa", "region_stress_proxy_exceeds_limit"),
        ):
            if metric not in rule or metric not in response:
                continue
            value = float(response[metric])
            limit = float(rule[metric])
            if value > limit:
                risks.append({
                    "region": region,
                    "metric": metric,
                    "value": value,
                    "limit": limit,
                    "reason": reason,
                    "suggestion": str(rule.get(
                        "suggestion",
                        f"inspect {region} response and local support path")),
                })
    return {"available": True, "risk_count": len(risks), "risks": risks}


def element_group_response_for_report(result):
    temporal = result.histories.get("element_group_response_peak")
    if isinstance(temporal, dict):
        return temporal
    return {}


def material_element_groups(mesh_data):
    if mesh_data is None:
        return {}
    _, elems, _, material = mesh_data
    if "_element_material_ids" in material:
        elem_ids = np.asarray(material["_element_material_ids"], dtype=np.int64)
        names = [str(name) for name in material.get("_material_names", [])]
        groups = {}
        for i, name in enumerate(names):
            ids = np.flatnonzero(elem_ids == i)
            if ids.size:
                groups[name] = ids
        return groups
    rules = material_risk_rules_from_mesh(mesh_data)
    if rules:
        return {"global_material": np.arange(elems.shape[0], dtype=np.int64)}
    return {}


def _single_material_risk_rule(material):
    rule = {}
    if "allowable_von_mises_Pa" in material:
        rule["max_von_mises_Pa"] = float(material["allowable_von_mises_Pa"])
    if "allowable_principal_tensile_stress_Pa" in material:
        rule["max_principal_tensile_stress_Pa"] = float(
            material["allowable_principal_tensile_stress_Pa"])
    if "suggestion" in material:
        rule["suggestion"] = str(material["suggestion"])
    return rule


def material_risk_rules_from_mesh(mesh_data):
    if mesh_data is None:
        return {}
    material = mesh_data[3]
    if "_material_risk_rules" in material:
        return {
            str(name): dict(rule)
            for name, rule in material["_material_risk_rules"].items()
        }
    rule = _single_material_risk_rule(material)
    if rule:
        return {"global_material": rule}
    return {}


def material_risk_diagnostics(material_response, rules):
    if not material_response:
        return {"available": False, "risk_count": 0, "risks": [], "rule_count": 0}
    rules = rules or {}
    risks = []
    metric_reasons = (
        ("max_von_mises_Pa", "material_von_mises_proxy_exceeds_allowable"),
        ("max_principal_tensile_stress_Pa",
         "material_principal_tensile_proxy_exceeds_allowable"),
    )
    for material_name, response in material_response.items():
        rule = rules.get(material_name)
        if not rule:
            continue
        for metric, reason in metric_reasons:
            if metric not in rule or metric not in response:
                continue
            value = float(response[metric])
            limit = float(rule[metric])
            if value > limit:
                risks.append({
                    "material": material_name,
                    "metric": metric,
                    "value": value,
                    "limit": limit,
                    "reason": reason,
                    "suggestion": str(rule.get(
                        "suggestion",
                        f"inspect {material_name} material allowable and local load path")),
                })
    return {
        "available": True,
        "rule_count": len(rules),
        "risk_count": len(risks),
        "risks": risks,
    }


def target_from_surface(surface: str) -> RigidPlaneTarget:
    contact = AGENT_TARGET_CONTACT.get(surface)
    if surface == "steel_plate":
        return steel_plate_target(stiffness=contact["agent_stiffness_Npm"],
                                  damping=contact["agent_damping_NsPm"],
                                  friction=0.25)
    if surface == "concrete_with_vinyl_carpet":
        return concrete_vinyl_target(stiffness=contact["agent_stiffness_Npm"],
                                     damping=contact["agent_damping_NsPm"],
                                     friction=0.45)
    if surface == "lauan_wood":
        return lauan_wood_target(stiffness=contact["agent_stiffness_Npm"],
                                 damping=contact["agent_damping_NsPm"],
                                 friction=0.40)
    raise ValueError(f"unknown surface preset {surface!r}")


def softened_target_contact_warning(used_surfaces):
    surfaces = []
    for surface in sorted(set(used_surfaces)):
        if surface not in AGENT_TARGET_CONTACT:
            continue
        data = AGENT_TARGET_CONTACT[surface]
        surfaces.append({
            "surface": surface,
            "preset_stiffness_Npm": data["preset_stiffness_Npm"],
            "agent_stiffness_Npm": data["agent_stiffness_Npm"],
            "preset_damping_NsPm": data["preset_damping_NsPm"],
            "agent_damping_NsPm": data["agent_damping_NsPm"],
        })
    if not surfaces:
        return None
    return {
        "code": "softened_target_contact_stiffness",
        "message": (
            "Rigid target contact stiffness and damping are softened proxy "
            "values for the current explicit demo. Peak force, acceleration, "
            "and stress must not be interpreted as calibrated Lenovo floor "
            "or steel-plate acceptance values."
        ),
        "surfaces": surfaces,
    }


def h112_contact_model_warning(h112_model: str):
    if h112_model == "contact-v6":
        return {
            "code": "h112_contact_v6_unvalidated_six_dof_contact",
            "message": (
                "H1-12 contact-v6 advances the hard block as a six-DOF rigid "
                "body with finite bottom-face normal/tangential contact and "
                "explicit spherical impactor geometry, but it is still not a "
                "validated general 3D body-body contact solver."
            ),
        }
    if h112_model == "contact-v5":
        return {
            "code": "h112_contact_v5_reduced_body_contact",
            "message": (
                "H1-12 contact-v5 adds explicit spherical impactor geometry "
                "and separate sphere/block plus block/UUT contact histories, "
                "but the block/UUT side is still a reduced surface-footprint "
                "model. It is not yet validated full 3D body-body contact."
            ),
        }
    if h112_model == "contact-v4":
        return {
            "code": "h112_contact_v4_limited_surface_proxy",
            "message": (
                "H1-12 contact-v4 uses boundary-surface tributary areas for "
                "the hard-block footprint and two small-angle tilt DOFs, but "
                "it is still a proxy model without steel-ball geometry, yaw/"
                "slip, large block rotation, or full 3D body-body contact."
            ),
        }
    if h112_model == "contact-v2":
        return {
            "code": "h112_rigid_block_no_rotation",
            "message": (
                "H1-12 contact-v2 uses a spatial rectangular footprint, but the "
                "hard block is still a one-dimensional translational rigid body. "
                "Block tilt, rotation, edge/corner gouging, and full 3D ball/block/"
                "UUT contact are not represented."
            ),
        }
    if h112_model == "contact-v3":
        return {
            "code": "h112_contact_v3_limited_rigid_body",
            "message": (
                "H1-12 contact-v3 adds two small-angle hard-block tilt DOFs, "
                "but it is still a proxy model without steel-ball geometry, "
                "yaw/slip, large block rotation, or full 3D body-body contact."
            ),
        }
    return None


def drop_case_from_spec(spec, duration_s: float, record_interval: int) -> DropCase:
    return DropCase(
        name=f"{spec.standard}:{spec.mode}:{spec.orientation}:{spec.product_mode}",
        target=target_from_surface(spec.surface),
        drop_height_m=spec.height_m,
        gravity=(0.0, 0.0, -9.81),
        duration_s=duration_s,
        safety=0.25,
        record_interval=record_interval,
    )


def h112_location(case_name: str) -> str:
    prefix = "h112_weight_drop_contact_"
    fallback = "h112_weight_drop_"
    if case_name.startswith(prefix):
        return case_name[len(prefix):]
    if case_name.startswith(fallback):
        return case_name[len(fallback):]
    return case_name


def h112_orientation_for_location(location: str) -> str:
    return "top" if location.startswith("upside_down") else "bottom"


def h112_load_region_for_location(location: str) -> str:
    return "hard_block_rear_edge" if "rear_edge" in location else "hard_block_front_edge"


def energy_diagnostics(result):
    energy = result.histories.get("total_tracked_energy")
    if energy is None:
        return {"available": False}
    energy = np.asarray(energy, dtype=np.float64)
    finite = bool(energy.size > 0 and np.all(np.isfinite(energy)))
    if not finite:
        return {"available": True, "finite": False}
    initial = float(energy[0])
    final = float(energy[-1])
    scale = max(abs(initial), 1.0e-12)
    return {
        "available": True,
        "finite": True,
        "initial_total_tracked_energy_J": initial,
        "final_total_tracked_energy_J": final,
        "final_relative_change": (final - initial) / scale,
        "max_relative_change": float(np.max(np.abs(energy - initial)) / scale),
        "max_positive_relative_growth": float(np.max(energy - initial) / scale),
    }


def h112_contact_assumption_diagnostics(
    result, *,
    small_angle_limit_rad: float = DEFAULT_H112_SMALL_ANGLE_LIMIT_RAD,
):
    histories = result.histories
    if not histories.get("block_six_dof_enabled", False):
        return {"available": False}

    rotation = histories.get("block_rotation_vector_rad")
    if rotation is None:
        return {
            "available": True,
            "finite": False,
            "reason": "missing_block_rotation_vector",
        }
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.ndim != 2 or rotation.shape[1] != 3:
        return {
            "available": True,
            "finite": False,
            "reason": "invalid_block_rotation_vector_shape",
        }

    arrays = [rotation]
    for key in (
        "block_patch_normal_force",
        "block_patch_tangential_force",
        "block_patch_normal_spring_energy",
        "block_patch_tangential_spring_energy",
    ):
        value = histories.get(key)
        if value is not None:
            arrays.append(np.asarray(value, dtype=np.float64))
    finite = bool(all(np.all(np.isfinite(arr)) for arr in arrays))
    if not finite:
        return {"available": True, "finite": False}

    rotation_norm = np.linalg.norm(rotation, axis=1)
    max_rotation = float(np.max(rotation_norm)) if rotation_norm.size else 0.0
    normal_force = np.asarray(
        histories.get("block_patch_normal_force", []), dtype=np.float64)
    tangential_force = np.asarray(
        histories.get("block_patch_tangential_force", []), dtype=np.float64)
    if normal_force.size and tangential_force.size:
        denom = np.maximum(np.abs(normal_force), 1.0e-30)
        max_force_ratio = float(np.max(np.abs(tangential_force) / denom))
    else:
        max_force_ratio = 0.0

    normal_energy = np.asarray(
        histories.get("block_patch_normal_spring_energy", []),
        dtype=np.float64,
    )
    tangential_energy = np.asarray(
        histories.get("block_patch_tangential_spring_energy", []),
        dtype=np.float64,
    )
    if normal_energy.size and tangential_energy.size:
        total = normal_energy + tangential_energy
        active = total > 1.0e-30
        max_energy_fraction = (
            float(np.max(tangential_energy[active] / total[active]))
            if np.any(active) else 0.0
        )
        penalty_energy_components_available = True
    else:
        max_energy_fraction = 0.0
        penalty_energy_components_available = False

    return {
        "available": True,
        "finite": True,
        "block_six_dof_enabled": True,
        "small_angle_limit_rad": float(small_angle_limit_rad),
        "max_block_rotation_norm_rad": max_rotation,
        "small_angle_assumption_ok": max_rotation <= float(small_angle_limit_rad),
        "max_tangential_to_normal_force_ratio": max_force_ratio,
        "penalty_energy_components_available": penalty_energy_components_available,
        "max_tangential_spring_energy_fraction": max_energy_fraction,
    }


def h112_contact_pressure_diagnostics(result):
    histories = result.histories
    if not histories.get("block_six_dof_enabled", False):
        return {"available": False}

    pressure_available = bool(histories.get("block_patch_pressure_available", False))
    arrays = []
    for key in (
        "block_patch_active_contact_area_m2",
        "block_patch_mean_pressure_Pa",
        "block_patch_max_pressure_Pa",
    ):
        value = histories.get(key)
        if value is not None:
            arrays.append(np.asarray(value, dtype=np.float64))
    if len(arrays) != 3:
        return {
            "available": True,
            "finite": False,
            "pressure_area_available": False,
            "reason": "missing_pressure_area_history",
        }
    finite = bool(all(np.all(np.isfinite(arr)) for arr in arrays))
    if not finite:
        return {
            "available": True,
            "finite": False,
            "pressure_area_available": pressure_available,
        }

    active_area = arrays[0]
    mean_pressure = arrays[1]
    max_pressure = arrays[2]
    positive_area = active_area[active_area > 0.0]
    area_total = float(histories.get("block_patch_contact_area_total_m2", 0.0))
    contact_weighting = str(histories.get("block_patch_contact_weighting", "unknown"))
    return {
        "available": True,
        "finite": True,
        "pressure_area_available": pressure_available,
        "pressure_area_model": (
            "surface_tributary_area_pressure_v1"
            if pressure_available else "unavailable_without_surface_area"
        ),
        "contact_weighting": contact_weighting,
        "contact_area_total_m2": area_total,
        "max_active_contact_area_m2": (
            float(np.max(active_area)) if active_area.size else 0.0
        ),
        "min_positive_active_contact_area_m2": (
            float(np.min(positive_area)) if positive_area.size else 0.0
        ),
        "max_mean_contact_pressure_Pa": (
            float(np.max(mean_pressure)) if mean_pressure.size else 0.0
        ),
        "max_nodal_contact_pressure_Pa": (
            float(np.max(max_pressure)) if max_pressure.size else 0.0
        ),
    }


def h112_contact_validation_response(result):
    histories = result.histories
    if not histories.get("block_six_dof_enabled", False):
        return {"available": False}
    time = histories.get("time")
    if time is None:
        return {
            "available": True,
            "finite": False,
            "reason": "missing_time_history",
        }
    time = np.asarray(time, dtype=np.float64)
    response = {
        "available": True,
        "finite": bool(time.ndim == 1 and time.size > 0
                       and np.all(np.isfinite(time))),
        "time_s": time.tolist(),
        "metrics": {},
        "missing_metrics": [],
    }
    if not response["finite"]:
        response["reason"] = "invalid_time_history"
        return response

    for metric, history_key in H112_CONTACT_VALIDATION_HISTORY_KEYS.items():
        value = histories.get(history_key)
        if value is None:
            response["missing_metrics"].append(metric)
            continue
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size != time.size or not np.all(np.isfinite(arr)):
            response["finite"] = False
            response["missing_metrics"].append(metric)
            continue
        response["metrics"][metric] = arr.tolist()

    rotation = histories.get("block_rotation_vector_rad")
    if rotation is None:
        response["missing_metrics"].append("block_rotation")
    else:
        rotation = np.asarray(rotation, dtype=np.float64)
        if (rotation.ndim != 2 or rotation.shape[1] != 3
                or rotation.shape[0] != time.size
                or not np.all(np.isfinite(rotation))):
            response["finite"] = False
            response["missing_metrics"].append("block_rotation")
        else:
            response["metrics"]["block_rotation"] = (
                np.linalg.norm(rotation, axis=1).tolist())

    response["metric_count"] = len(response["metrics"])
    response["finite"] = bool(response["finite"] and not response["missing_metrics"])
    return response


def _h112_contact_validation_tolerance(case_entry, metric):
    tolerances = dict(case_entry.get("tolerances", {}))
    metric_tol = tolerances.get(metric, tolerances.get("default", {}))
    if metric_tol is None:
        metric_tol = {}
    if not isinstance(metric_tol, dict):
        raise ValueError(f"H1-12 contact validation tolerance for {metric} must be an object")
    out = {}
    if "max_relative_error" in metric_tol and metric_tol["max_relative_error"] is not None:
        value = float(metric_tol["max_relative_error"])
        if value < 0.0:
            raise ValueError(f"H1-12 contact validation {metric} max_relative_error must be non-negative")
        out["max_relative_error"] = value
    if "max_absolute_error" in metric_tol and metric_tol["max_absolute_error"] is not None:
        value = float(metric_tol["max_absolute_error"])
        if value < 0.0:
            raise ValueError(f"H1-12 contact validation {metric} max_absolute_error must be non-negative")
        out["max_absolute_error"] = value
    return out


def _compare_h112_reference_history(reference_time, reference_values,
                                    simulation_time, simulation_values,
                                    tolerance):
    reference_time = np.asarray(reference_time, dtype=np.float64).reshape(-1)
    reference_values = np.asarray(reference_values, dtype=np.float64).reshape(-1)
    simulation_time = np.asarray(simulation_time, dtype=np.float64).reshape(-1)
    simulation_values = np.asarray(simulation_values, dtype=np.float64).reshape(-1)
    arrays_ok = (
        reference_time.size > 0
        and reference_time.size == reference_values.size
        and simulation_time.size > 0
        and simulation_time.size == simulation_values.size
        and np.all(np.isfinite(reference_time))
        and np.all(np.isfinite(reference_values))
        and np.all(np.isfinite(simulation_time))
        and np.all(np.isfinite(simulation_values))
    )
    if not arrays_ok:
        return {
            "status": "fail",
            "reason": "invalid_reference_or_simulation_history",
        }
    if np.any(np.diff(reference_time) < 0.0) or np.any(np.diff(simulation_time) < 0.0):
        return {
            "status": "fail",
            "reason": "non_monotonic_time_history",
        }
    interpolated = np.interp(reference_time, simulation_time, simulation_values)
    abs_error = np.abs(interpolated - reference_values)
    max_abs_error = float(np.max(abs_error)) if abs_error.size else 0.0
    scale = max(float(np.max(np.abs(reference_values))), 1.0e-30)
    max_relative_error = max_abs_error / scale
    max_abs_allowed = tolerance.get("max_absolute_error")
    max_rel_allowed = tolerance.get("max_relative_error")
    if max_abs_allowed is None and max_rel_allowed is None:
        return {
            "status": "fail",
            "reason": "missing_metric_tolerance",
            "max_absolute_error": max_abs_error,
            "max_relative_error": max_relative_error,
        }
    abs_pass = (
        max_abs_allowed is not None and max_abs_error <= float(max_abs_allowed))
    rel_pass = (
        max_rel_allowed is not None
        and max_relative_error <= float(max_rel_allowed))
    return {
        "status": "pass" if (abs_pass or rel_pass) else "fail",
        "reference_sample_count": int(reference_time.size),
        "simulation_sample_count": int(simulation_time.size),
        "max_absolute_error": max_abs_error,
        "max_relative_error": float(max_relative_error),
        "max_absolute_error_limit": max_abs_allowed,
        "max_relative_error_limit": max_rel_allowed,
    }


def h112_contact_validation_scope_with_response_comparison(scope, results):
    scope = dict(scope)
    metadata_ready = bool(
        scope.get("certified_h112_contact_validation", False)
        and scope.get("adequate_case_coverage", False)
        and scope.get("adequate_metric_coverage", False)
        and scope.get("h112_model_matches_current", False)
        and scope.get("solver_model_matches_current", False)
    )
    required_locations = list(scope.get("required_locations", []))
    required_metrics = list(scope.get("required_metrics", []))
    case_by_location = {
        item.get("location"): dict(item)
        for item in scope.get("case_coverage", [])
        if isinstance(item, dict)
    }
    result_by_location = {
        result.get("standard_meta", {}).get("location"): result
        for result in results
        if result.get("standard_meta", {}).get("standard")
        == "H1-12 Weight Drop Test"
    }
    comparisons = []
    missing_response_cases = []
    failed_metric_count = 0
    compared_metric_count = 0
    for location in required_locations:
        case_entry = case_by_location.get(location, {})
        reference = case_entry.get(
            "reference_histories", case_entry.get("reference_response"))
        result = result_by_location.get(location)
        if not reference or result is None:
            missing_response_cases.append(location)
            continue
        sim_response = result.get("h112_contact_validation_response", {})
        if not sim_response.get("available") or not sim_response.get("finite"):
            missing_response_cases.append(location)
            continue
        reference_time = reference.get("time_s", reference.get("time"))
        simulation_time = sim_response.get("time_s")
        if reference_time is None or simulation_time is None:
            missing_response_cases.append(location)
            continue
        for metric in required_metrics:
            ref_values = reference.get(metric)
            sim_values = sim_response.get("metrics", {}).get(metric)
            if ref_values is None or sim_values is None:
                comparisons.append({
                    "location": location,
                    "metric": metric,
                    "status": "fail",
                    "reason": "missing_metric_history",
                })
                failed_metric_count += 1
                continue
            tolerance = _h112_contact_validation_tolerance(case_entry, metric)
            comparison = _compare_h112_reference_history(
                reference_time, ref_values, simulation_time, sim_values, tolerance)
            comparison.update({
                "location": location,
                "metric": metric,
            })
            comparisons.append(comparison)
            compared_metric_count += 1
            if comparison.get("status") != "pass":
                failed_metric_count += 1

    adequate_response_comparison = (
        metadata_ready
        and bool(required_locations)
        and not missing_response_cases
        and compared_metric_count == len(required_locations) * len(required_metrics)
        and failed_metric_count == 0
    )
    scope["metadata_ready"] = metadata_ready
    scope["response_comparison"] = {
        "available": bool(comparisons),
        "required_locations": required_locations,
        "missing_response_locations": missing_response_cases,
        "required_metrics": required_metrics,
        "compared_metric_count": compared_metric_count,
        "failed_metric_count": failed_metric_count,
        "adequate_response_comparison": adequate_response_comparison,
        "comparisons": comparisons,
    }
    scope["delivery_ready"] = bool(metadata_ready and adequate_response_comparison)
    scope["mode"] = (
        "certified_h112_contact_validation_v1"
        if scope["delivery_ready"] else "partial_h112_contact_validation_v1"
        if scope.get("source_file") else "missing_h112_contact_validation"
    )
    return scope


def public_validation_scope_from_reports(paths):
    if not paths:
        return {
            "mode": "missing_public_analog_validation",
            "schema_version": PUBLIC_VALIDATION_REPORT_SCHEMA,
            "report_count": 0,
            "passed_report_count": 0,
            "all_public_analog_reports_passed": False,
            "final_h112_delivery_ready": False,
            "delivery_ready": False,
            "reports": [],
        }

    reports = []
    for path in paths:
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("public validation report must be a JSON object")
        schema_version = raw.get("schema_version", PUBLIC_VALIDATION_REPORT_SCHEMA)
        if schema_version != PUBLIC_VALIDATION_REPORT_SCHEMA:
            raise ValueError(
                "public validation report schema_version must be "
                f"{PUBLIC_VALIDATION_REPORT_SCHEMA}")
        if bool(raw.get("final_h112_delivery_ready", False)):
            raise ValueError(
                "public analog validation cannot claim final H1-12 delivery readiness")
        provenance = raw.get("provenance", {})
        if not isinstance(provenance, dict):
            raise ValueError("public validation report provenance must be an object")
        if bool(provenance.get("certified_h112_contact_validation", False)):
            raise ValueError(
                "public analog validation cannot claim certified H1-12 contact validation")
        metric_warnings = []
        for metric in raw.get("metrics", []):
            if isinstance(metric, dict):
                metric_warnings.extend(metric.get("warnings", []) or [])
        reports.append({
            "source_file": str(path),
            "case_id": raw.get("case_id"),
            "source_url": raw.get("source_url"),
            "provenance_label": provenance.get("label"),
            "passed": bool(raw.get("passed", False)),
            "metric_count": int(raw.get("metric_count", 0)),
            "validation_usage": raw.get(
                "validation_usage", "public_analog_validation_only"),
            "warnings": metric_warnings,
            "limitations": raw.get("limitations", []),
        })

    passed_count = sum(1 for report in reports if report["passed"])
    warning_count = sum(len(report["warnings"]) for report in reports)
    failed_case_ids = [
        report["case_id"] for report in reports if not report["passed"]
    ]
    return {
        "mode": "public_analog_validation_v1",
        "schema_version": PUBLIC_VALIDATION_REPORT_SCHEMA,
        "report_count": len(reports),
        "passed_report_count": passed_count,
        "failed_case_ids": failed_case_ids,
        "warning_count": warning_count,
        "all_public_analog_reports_passed": passed_count == len(reports),
        "final_h112_delivery_ready": False,
        "delivery_ready": False,
        "reports": reports,
        "delivery_boundary": (
            "Public analog validation supports regression/submodel confidence "
            "but cannot close Lenovo/HWPA H1-12 final delivery readiness."
        ),
    }


def classify_risk(result, *, stress_limit: float, acceleration_limit: float,
                  energy_growth_limit: float):
    reasons = []
    if not result.finite:
        reasons.append("non_finite_result")
    if result.peak_von_mises > stress_limit:
        reasons.append("stress_proxy_exceeds_limit")
    if result.peak_acceleration > acceleration_limit:
        reasons.append("acceleration_proxy_exceeds_limit")
    if result.peak_contact_force <= 0.0:
        reasons.append("no_contact_detected")
    energy = energy_diagnostics(result)
    if energy.get("available"):
        if not energy.get("finite", False):
            reasons.append("non_finite_energy_history")
        elif energy["max_positive_relative_growth"] > energy_growth_limit:
            reasons.append("energy_growth_proxy_exceeds_limit")
    assumptions = h112_contact_assumption_diagnostics(result)
    if assumptions.get("available"):
        if not assumptions.get("finite", False):
            reasons.append("non_finite_h112_contact_assumption_history")
        elif not assumptions.get("small_angle_assumption_ok", True):
            reasons.append("h112_small_angle_assumption_exceeded")
    pressure = h112_contact_pressure_diagnostics(result)
    if pressure.get("available"):
        if not pressure.get("finite", False):
            reasons.append("non_finite_h112_contact_pressure_history")
        elif not pressure.get("pressure_area_available", False):
            reasons.append("h112_contact_pressure_area_unavailable")
    status = "pass" if not reasons else "risk"
    suggestions = []
    if "stress_proxy_exceeds_limit" in reasons:
        suggestions.append("increase local cover stiffness or add ribs/sponge near the high-stress region")
    if "acceleration_proxy_exceeds_limit" in reasons:
        suggestions.append("increase damping/compliance at impact path or add isolation support")
    if "no_contact_detected" in reasons:
        suggestions.append("check orientation, initial placement, and target plane mapping")
    if "non_finite_energy_history" in reasons:
        suggestions.append("reduce timestep or contact stiffness and inspect energy histories")
    if "energy_growth_proxy_exceeds_limit" in reasons:
        suggestions.append("inspect contact stiffness, damping, and support mapping for artificial energy injection")
    if "non_finite_h112_contact_assumption_history" in reasons:
        suggestions.append("inspect H1-12 six-DOF contact histories for non-finite rotation or penalty-energy values")
    if "h112_small_angle_assumption_exceeded" in reasons:
        suggestions.append("switch H1-12 hard-block kinematics from small-angle rotation to finite-rotation rigid body integration")
    if "non_finite_h112_contact_pressure_history" in reasons:
        suggestions.append("inspect H1-12 contact area and pressure histories for non-finite values")
    if "h112_contact_pressure_area_unavailable" in reasons:
        suggestions.append("improve H1-12 hard-block surface-area recovery before using contact pressure as V&V evidence")
    return status, reasons, suggestions


def result_summary(result, *, standard_meta, stress_limit, acceleration_limit,
                   energy_growth_limit, case_id=None, region_response=None,
                   region_rules=None, material_response=None,
                   material_rules=None):
    status, reasons, suggestions = classify_risk(
        result, stress_limit=stress_limit,
        acceleration_limit=acceleration_limit,
        energy_growth_limit=energy_growth_limit)
    region_diagnostics = region_risk_diagnostics(
        region_response or {}, region_rules or merge_region_risk_rules())
    if region_diagnostics["risk_count"] > 0:
        if "region_proxy_exceeds_limit" not in reasons:
            reasons.append("region_proxy_exceeds_limit")
        for risk in region_diagnostics["risks"]:
            suggestion = risk["suggestion"]
            if suggestion not in suggestions:
                suggestions.append(suggestion)
        status = "risk"
    material_diagnostics = material_risk_diagnostics(
        material_response or {}, material_rules or {})
    if material_diagnostics["risk_count"] > 0:
        if "material_allowable_proxy_exceeds_limit" not in reasons:
            reasons.append("material_allowable_proxy_exceeds_limit")
        for risk in material_diagnostics["risks"]:
            suggestion = risk["suggestion"]
            if suggestion not in suggestions:
                suggestions.append(suggestion)
        status = "risk"
    return {
        "case_id": str(case_id) if case_id is not None else result.case_name,
        "case": result.case_name,
        "standard_meta": standard_meta,
        "status": status,
        "reasons": reasons,
        "suggestions": suggestions,
        "energy_diagnostics": energy_diagnostics(result),
        "h112_contact_assumption_diagnostics": (
            h112_contact_assumption_diagnostics(result)),
        "h112_contact_pressure_diagnostics": (
            h112_contact_pressure_diagnostics(result)),
        "h112_contact_validation_response": (
            h112_contact_validation_response(result)),
        "region_risk_diagnostics": region_diagnostics,
        "region_response": region_response or {},
        "material_risk_diagnostics": material_diagnostics,
        "material_response": material_response or {},
        "dt": result.dt,
        "steps": result.steps,
        "peak_contact_force_N": result.peak_contact_force,
        "max_penetration_m": result.max_penetration,
        "peak_acceleration_mps2": result.peak_acceleration,
        "peak_von_mises_Pa": result.peak_von_mises,
        "final_kinetic_energy_J": result.final_kinetic_energy,
        "final_strain_energy_J": result.final_strain_energy,
    }


def material_scope_from_mesh(mesh_data):
    if mesh_data is None:
        return {
            "mode": "proxy_single_material",
            "E": 2.0e9,
            "nu": 0.30,
            "rho": 1200.0,
            "failure_scope": _validate_material_failure_provenance(
                None, source="proxy material"),
        }
    material = mesh_data[3]
    mode = material.get("_material_mode", "global_single_material")
    out = {
        "mode": mode,
        "E": float(material.get("_effective_E", material.get("E", 2.0e9))),
        "nu": float(material.get("_effective_nu", material.get("nu", 0.30))),
        "rho": float(material.get("_effective_rho", material.get("rho", 1200.0))),
        "global_damping": float(material.get("global_damping", 0.0)),
    }
    if "_material_count" in material:
        out["material_count"] = int(material["_material_count"])
        out["material_names"] = list(material.get("_material_names", []))
        out["material_volume_fractions"] = [
            float(v) for v in material.get("_material_volume_fractions", [])
        ]
        out["E_voigt_bound"] = float(material.get("_material_E_voigt_bound", out["E"]))
        out["E_reuss_bound"] = float(material.get("_material_E_reuss_bound", out["E"]))
        out["stiffness_contrast"] = float(
            material.get("_material_stiffness_contrast", 1.0))
        out["solver_material_note"] = str(material.get(
            "_material_solver_note",
            "Current FemSolid material handling metadata is incomplete.",
        ))
    rules = material_risk_rules_from_mesh(mesh_data)
    if rules:
        out["material_risk_rules"] = rules
    out["failure_scope"] = dict(material.get(
        "_material_failure_provenance",
        _validate_material_failure_provenance(None, source="mesh material"),
    ))
    return out


def geometry_scope_from_mesh(mesh_data):
    if mesh_data is None:
        return {
            "mode": "built_in_proxy_geometry",
            "geometry_source": "simtalks_proxy_laptop_mesh",
            "certified_lenovo_geometry": False,
        }
    material = mesh_data[3]
    provenance = dict(material.get("_mesh_provenance", {}))
    return {
        "mode": "external_tet4_mesh",
        "geometry_source": str(provenance.get(
            "geometry_source", "unspecified_external_mesh")),
        "certified_lenovo_geometry": bool(provenance.get(
            "certified_lenovo_geometry", False)),
        "certification_id": provenance.get("certification_id"),
        "product_id": provenance.get("product_id"),
        "mesh_source": provenance.get("mesh_source"),
        "component_region_source": provenance.get("component_region_source"),
        "revision": provenance.get("revision"),
    }


def select_h117_cases(limit: int, include_convertible: bool):
    modes = ("notebook", "stand", "tent", "tablet") if include_convertible else ("notebook",)
    cases = lenovo_h117_bare_system_cases(product_modes=modes)
    if limit > 0:
        return cases[:limit]
    return cases


def h112_solver_model_name(h112_model: str) -> str:
    if h112_model == "contact-v6":
        return "rigid_sphere_block_six_dof_finite_face_contact_v6"
    if h112_model == "contact-v5":
        return "rigid_sphere_block_surface_area_rotation_contact_v5"
    if h112_model == "contact-v4":
        return "rigid_impactor_block_surface_area_rotation_contact_v4"
    if h112_model == "contact-v3":
        return "rigid_impactor_block_spatial_rotation_contact_v3"
    if h112_model == "contact-v2":
        return "rigid_impactor_block_spatial_footprint_contact_v2"
    if h112_model == "contact-v1":
        return "rigid_impactor_block_patch_contact_v1"
    if h112_model == "equivalent":
        return "equivalent_half_sine_force_v0"
    raise ValueError(f"unsupported H1-12 model: {h112_model}")


def _contact_weighting_contract(h112_model: str) -> str | None:
    if h112_model == "contact-v6":
        return "six_dof_surface_tributary_area_v6_or_uniform_node_area_fallback_v6"
    if h112_model == "contact-v5":
        return "sphere_point_plus_surface_tributary_area_v5_or_uniform_node_area_fallback_v5"
    if h112_model == "contact-v4":
        return "surface_tributary_area_v4_or_uniform_node_area_fallback_v4"
    if h112_model == "contact-v3":
        return "uniform_node_footprint_v2"
    if h112_model == "contact-v2":
        return "uniform_node_footprint_v2"
    if h112_model == "contact-v1":
        return "uniform_node_patch_v1"
    return None


def _case_counts_by_standard(cases):
    counts = {}
    for case in cases:
        standard = str(case["standard"])
        counts[standard] = counts.get(standard, 0) + 1
    return counts


def _case_counts_by_run_path(cases):
    counts = {}
    for case in cases:
        path = str(case["run_path"])
        counts[path] = counts.get(path, 0) + 1
    return counts


def build_lenovo_case_manifest(
    h117_specs,
    *,
    run_h112: bool,
    h112_model: str,
    duration_s: float,
    record_interval: int,
    h112_block_mass: float = 0.10,
    h112_contact_stiffness: float = 5.0e6,
    h112_contact_damping: float = 250.0,
    h112_pulse_duration: float = 2.0e-3,
):
    """Build a machine-readable Lenovo drop test case manifest.

    The manifest is intentionally generated from the same standard expansion
    functions used by the solver loop, so delivery test planning and executed
    cases cannot silently diverge.
    """

    cases = []
    for index, spec in enumerate(h117_specs, start=1):
        cases.append({
            "case_id": (
                f"h117_{index:03d}_{spec.product_mode}_{spec.mode}_"
                f"{spec.orientation}"
            ),
            "execution_case_name": (
                f"{spec.standard}:{spec.mode}:{spec.orientation}:"
                f"{spec.product_mode}"
            ),
            "standard": spec.standard,
            "mode": spec.mode,
            "run_path": "run_fem_drop_study",
            "solver_model": "rigid_plane_explicit_fem_v1",
            "orientation": spec.orientation,
            "height_m": float(spec.height_m),
            "surface": spec.surface,
            "cycles": int(spec.cycles),
            "power_state": spec.power_state,
            "lcd_state": spec.lcd_state,
            "product_mode": spec.product_mode,
            "reference_only": bool(spec.reference_only),
            "impact_velocity_mps": impact_velocity_from_height(spec.height_m),
            "expected_outputs": [
                "peak_contact_force_N",
                "max_penetration_m",
                "peak_acceleration_mps2",
                "peak_von_mises_Pa",
                "region_response",
                "energy_diagnostics",
            ],
        })

    if run_h112:
        h112_spec = lenovo_h112_weight_drop_spec()
        h112_cases = (
            lenovo_h112_equivalent_cases()
            if h112_model == "equivalent" else lenovo_h112_contact_cases()
        )
        solver_model = h112_solver_model_name(h112_model)
        contact_weighting = _contact_weighting_contract(h112_model)
        for index, base_case in enumerate(h112_cases, start=1):
            location = h112_location(base_case.name)
            orientation = h112_orientation_for_location(location)
            load_region = h112_load_region_for_location(location)
            item = {
                "case_id": f"h112_{index:03d}_{h112_model}_{location}",
                "standard": h112_spec["standard"],
                "mode": "weight_drop",
                "execution_case_name": base_case.name,
                "run_path": (
                    "run_equivalent_weight_drop"
                    if h112_model == "equivalent"
                    else "run_weight_drop_contact"
                ),
                "solver_model": solver_model,
                "location": location,
                "proxy_orientation": orientation,
                "surface": "steel_plate",
                "load_region": load_region,
                "required_named_regions": list(H112_REQUIRED_REGIONS),
                "acceptance": list(h112_spec["acceptance"]),
                "impactor_mass_kg": float(base_case.impactor_mass_kg),
                "drop_height_m": float(base_case.drop_height_m),
                "impact_velocity_mps": base_case.impact_speed(),
                "expected_outputs": [
                    "peak_contact_force_N",
                    "max_penetration_m",
                    "peak_acceleration_mps2",
                    "peak_von_mises_Pa",
                    "energy_diagnostics",
                    "region_response",
                    "material_response",
                ],
            }
            if h112_model == "equivalent":
                item.update({
                    "pulse_duration_s": float(h112_pulse_duration),
                    "contact_weighting_contract": None,
                })
            else:
                item.update({
                    "impactor_radius_m": float(base_case.impactor_radius_m),
                    "block_size_m": [float(v) for v in base_case.block_size_m],
                    "block_mass_kg": float(h112_block_mass),
                    "impactor_block_stiffness_Npm": float(h112_contact_stiffness),
                    "block_patch_stiffness_Npm": float(h112_contact_stiffness),
                    "contact_damping_NsPm": float(h112_contact_damping),
                    "contact_weighting_contract": contact_weighting,
                })
            cases.append(item)

    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case manifest generated duplicate case_id values")

    return {
        "schema_version": "lenovo_drop_case_manifest_v1",
        "source_asset": "assets/2025 联想AI需求文档.pptx",
        "scenario": "lenovo_dropstudy_proxy_agent",
        "case_count": len(cases),
        "counts_by_standard": _case_counts_by_standard(cases),
        "counts_by_run_path": _case_counts_by_run_path(cases),
        "h112_model": h112_model if run_h112 else None,
        "simulation_control": {
            "duration_s": float(duration_s),
            "record_interval": int(record_interval),
        },
        "cases": cases,
    }


def write_case_manifest(path: Path, manifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def _result_counts_by_standard(results):
    counts = {}
    for result in results:
        standard = str(result.get("standard_meta", {}).get("standard", "unknown"))
        counts[standard] = counts.get(standard, 0) + 1
    return counts


def _audit_check(check_id: str, status: str, summary: str, *,
                 evidence=None, delivery_blocker: bool = False):
    return {
        "id": check_id,
        "status": status,
        "summary": summary,
        "delivery_blocker": bool(delivery_blocker),
        "evidence": evidence or {},
    }


def build_delivery_readiness_audit(
    *,
    case_manifest,
    results,
    warnings,
    model_scope: str,
    geometry_scope,
    material_scope,
    region_rules_scope: str,
    acceptance_scope,
    correlation_scope,
    h112_contact_validation_scope,
    public_validation_scope,
):
    """Return a conservative delivery-readiness audit for the Agent report."""

    manifest_cases = list(case_manifest.get("cases", []))
    manifest_by_id = {case["case_id"]: case for case in manifest_cases}
    result_by_id = {result.get("case_id"): result for result in results}
    manifest_ids = set(manifest_by_id)
    result_ids = set(result_by_id)
    aligned_names = all(
        result_by_id[case_id].get("case") == manifest_by_id[case_id].get(
            "execution_case_name")
        for case_id in manifest_ids & result_ids
    )
    planned_counts = dict(case_manifest.get("counts_by_standard", {}))
    result_counts = _result_counts_by_standard(results)
    warning_codes = {str(warning.get("code", "")) for warning in warnings}

    checks = []
    checks.append(_audit_check(
        "case_manifest_present",
        "pass" if manifest_cases else "fail",
        "A machine-readable Lenovo case manifest is embedded in the report.",
        evidence={
            "schema_version": case_manifest.get("schema_version"),
            "case_count": case_manifest.get("case_count", 0),
        },
        delivery_blocker=not manifest_cases,
    ))
    checks.append(_audit_check(
        "manifest_result_alignment",
        "pass" if manifest_ids and manifest_ids == result_ids and aligned_names else "fail",
        "Executed results can be joined back to planned manifest cases by case_id.",
        evidence={
            "planned_case_count": len(manifest_ids),
            "executed_case_count": len(result_ids),
            "missing_result_case_ids": sorted(manifest_ids - result_ids),
            "unexpected_result_case_ids": sorted(result_ids - manifest_ids),
            "execution_case_names_match": bool(aligned_names),
        },
        delivery_blocker=not (manifest_ids and manifest_ids == result_ids and aligned_names),
    ))
    checks.append(_audit_check(
        "ppt_standard_case_coverage",
        "pass" if planned_counts == result_counts else "fail",
        "Executed case counts match the generated PPT-derived standard counts.",
        evidence={
            "planned_counts_by_standard": planned_counts,
            "executed_counts_by_standard": result_counts,
        },
        delivery_blocker=planned_counts != result_counts,
    ))

    h112_manifest_cases = [
        case for case in manifest_cases
        if case.get("standard") == "H1-12 Weight Drop Test"
    ]
    h112_locations = {case.get("location") for case in h112_manifest_cases}
    expected_h112_locations = {
        "front_edge",
        "rear_edge",
        "upside_down_front_edge",
        "upside_down_rear_edge",
    }
    checks.append(_audit_check(
        "h112_location_coverage",
        "pass" if h112_locations == expected_h112_locations else "fail",
        "H1-12 manifest includes the four PPT-derived weight-drop locations.",
        evidence={
            "locations": sorted(h112_locations),
            "expected_locations": sorted(expected_h112_locations),
        },
        delivery_blocker=h112_locations != expected_h112_locations,
    ))

    h112_results = [
        result for result in results
        if result.get("standard_meta", {}).get("standard")
        == "H1-12 Weight Drop Test"
    ]
    missing_region_cases = []
    for result in h112_results:
        required = set(result.get("standard_meta", {}).get(
            "required_named_regions", []))
        observed = set(result.get("region_response", {}))
        if not required.issubset(observed):
            missing_region_cases.append({
                "case_id": result.get("case_id"),
                "missing": sorted(required - observed),
            })
    checks.append(_audit_check(
        "h112_required_named_regions",
        "pass" if not missing_region_cases and h112_results else "fail",
        "H1-12 executed results expose all required named-region responses.",
        evidence={
            "h112_result_count": len(h112_results),
            "missing_region_cases": missing_region_cases,
        },
        delivery_blocker=bool(missing_region_cases) or not h112_results,
    ))

    finite_energy = all(
        (not result.get("energy_diagnostics", {}).get("available", False))
        or result.get("energy_diagnostics", {}).get("finite", False)
        for result in results
    )
    checks.append(_audit_check(
        "solver_numerical_health",
        "pass" if finite_energy else "fail",
        "Executed proxy cases report finite energy histories when energy diagnostics are available.",
        evidence={
            "risk_count": sum(1 for result in results
                              if result.get("status") != "pass"),
            "finite_energy_diagnostics": bool(finite_energy),
        },
        delivery_blocker=not finite_energy,
    ))

    certified_geometry = bool(geometry_scope.get(
        "certified_lenovo_geometry", False))
    checks.append(_audit_check(
        "real_lenovo_geometry",
        "pass" if certified_geometry else "missing",
        "Final delivery requires certified Lenovo CAD/mesh, not only a built-in or user-supplied proxy mesh.",
        evidence={
            "model_scope": model_scope,
            "geometry_scope": geometry_scope,
            "certified_lenovo_geometry": certified_geometry,
        },
        delivery_blocker=True,
    ))

    custom_rules = region_rules_scope == "custom_region_rules_json"
    certified_acceptance = bool(acceptance_scope.get(
        "certified_lenovo_acceptance", False))
    acceptance_status = (
        "pass" if certified_acceptance
        else "partial" if custom_rules
        else "missing"
    )
    checks.append(_audit_check(
        "calibrated_acceptance_criteria",
        acceptance_status,
        "Final delivery requires Lenovo/HWPA calibrated component thresholds and acceptance criteria.",
        evidence={
            "region_rules_scope": region_rules_scope,
            "acceptance_scope": acceptance_scope,
            "certified_lenovo_acceptance": certified_acceptance,
            "uncalibrated_warning_present": (
                "uncalibrated_proxy_region_rules" in warning_codes
                or "uncalibrated_custom_region_rules" in warning_codes),
        },
        delivery_blocker=not certified_acceptance,
    ))

    material_mode = str(material_scope.get("mode", "unknown"))
    material_rules = bool(material_scope.get("material_risk_rules"))
    failure_scope = dict(material_scope.get("failure_scope", {}))
    certified_material_failure = bool(failure_scope.get(
        "certified_material_failure", False))
    certified_material_package = material_rules and certified_material_failure
    material_status = (
        "pass" if certified_material_package
        else "partial" if material_rules or certified_material_failure
        else "missing"
    )
    checks.append(_audit_check(
        "material_allowables_and_failure",
        material_status,
        "Final delivery requires calibrated material allowables/failure criteria with certified source evidence.",
        evidence={
            "material_scope_mode": material_mode,
            "material_allowable_rules_present": material_rules,
            "failure_scope": failure_scope,
            "certified_material_failure": certified_material_failure,
        },
        delivery_blocker=not certified_material_package,
    ))

    h112_model = case_manifest.get("h112_model")
    h112_proxy_model = h112_model in {
        "equivalent",
        "contact-v1",
        "contact-v2",
        "contact-v3",
        "contact-v4",
        "contact-v5",
        "contact-v6",
    }
    proxy_solver_warning = any(code in warning_codes for code in (
        "h112_contact_v6_unvalidated_six_dof_contact",
        "h112_contact_v5_reduced_body_contact",
        "h112_contact_v4_limited_surface_proxy",
        "h112_contact_v3_limited_rigid_body",
        "h112_rigid_block_no_rotation",
    ))
    h112_assumption_diagnostics = [
        result.get("h112_contact_assumption_diagnostics", {})
        for result in results
        if result.get("standard_meta", {}).get("standard")
        == "H1-12 Weight Drop Test"
    ]
    h112_assumption_available = [
        diag for diag in h112_assumption_diagnostics
        if diag.get("available", False)
    ]
    small_angle_monitor_present = bool(h112_assumption_available)
    small_angle_assumption_ok = (
        bool(h112_assumption_available)
        and all(diag.get("finite", False)
                and diag.get("small_angle_assumption_ok", False)
                for diag in h112_assumption_available)
    )
    max_h112_block_rotation = max(
        (float(diag.get("max_block_rotation_norm_rad", 0.0))
         for diag in h112_assumption_available),
        default=0.0,
    )
    max_tangential_energy_fraction = max(
        (float(diag.get("max_tangential_spring_energy_fraction", 0.0))
         for diag in h112_assumption_available),
        default=0.0,
    )
    h112_pressure_diagnostics = [
        result.get("h112_contact_pressure_diagnostics", {})
        for result in results
        if result.get("standard_meta", {}).get("standard")
        == "H1-12 Weight Drop Test"
    ]
    h112_pressure_available = [
        diag for diag in h112_pressure_diagnostics
        if diag.get("available", False)
    ]
    pressure_area_monitor_present = bool(h112_pressure_available)
    pressure_area_available_all = (
        bool(h112_pressure_available)
        and all(diag.get("finite", False)
                and diag.get("pressure_area_available", False)
                for diag in h112_pressure_available)
    )
    max_contact_pressure = max(
        (float(diag.get("max_nodal_contact_pressure_Pa", 0.0))
         for diag in h112_pressure_available),
        default=0.0,
    )
    max_active_contact_area = max(
        (float(diag.get("max_active_contact_area_m2", 0.0))
         for diag in h112_pressure_available),
        default=0.0,
    )
    h112_contact_validation_ready = bool(
        h112_contact_validation_scope.get("delivery_ready", False))
    h112_current_diagnostics_ok = (
        h112_model == "contact-v6"
        and small_angle_assumption_ok
        and pressure_area_available_all
    )
    h112_contact_ready = (
        h112_contact_validation_ready and h112_current_diagnostics_ok)
    h112_contact_status = (
        "pass" if h112_contact_ready
        else "partial" if h112_model in {"contact-v5", "contact-v6"}
        else "missing"
    )
    checks.append(_audit_check(
        "h112_full_body_contact_physics",
        h112_contact_status,
        "Final H1-12 delivery requires validated steel ball/block/UUT contact evidence for the executed solver model.",
        evidence={
            "h112_model": h112_model,
            "h112_model_is_proxy": bool(h112_proxy_model),
            "sphere_block_contact_present": h112_model in {"contact-v5", "contact-v6"},
            "six_dof_block_contact_present": h112_model == "contact-v6",
            "finite_block_face_contact_present": h112_model == "contact-v6",
            "block_tangential_penalty_present": h112_model == "contact-v6",
            "small_angle_monitor_present": small_angle_monitor_present,
            "small_angle_assumption_ok": small_angle_assumption_ok,
            "max_block_rotation_norm_rad": max_h112_block_rotation,
            "max_tangential_spring_energy_fraction": max_tangential_energy_fraction,
            "pressure_area_monitor_present": pressure_area_monitor_present,
            "pressure_area_available_all_cases": pressure_area_available_all,
            "max_nodal_contact_pressure_Pa": max_contact_pressure,
            "max_active_contact_area_m2": max_active_contact_area,
            "block_uut_contact_is_reduced": h112_model in {"contact-v5", "contact-v6"},
            "proxy_solver_warning_present": bool(proxy_solver_warning),
            "current_diagnostics_ok": h112_current_diagnostics_ok,
            "certified_h112_contact_validation": bool(
                h112_contact_validation_scope.get(
                    "certified_h112_contact_validation", False)),
            "adequate_contact_validation_case_coverage": bool(
                h112_contact_validation_scope.get(
                    "adequate_case_coverage", False)),
            "adequate_contact_validation_metric_coverage": bool(
                h112_contact_validation_scope.get(
                    "adequate_metric_coverage", False)),
            "h112_contact_validation_ready": h112_contact_validation_ready,
            "adequate_contact_validation_response_comparison": bool(
                h112_contact_validation_scope.get("response_comparison", {}).get(
                    "adequate_response_comparison", False)),
            "h112_contact_validation_scope": h112_contact_validation_scope,
        },
        delivery_blocker=not h112_contact_ready,
    ))

    certified_correlation = bool(correlation_scope.get(
        "certified_lenovo_correlation", False))
    adequate_correlation_coverage = bool(correlation_scope.get(
        "adequate_standard_coverage", False))
    correlation_ready = certified_correlation and adequate_correlation_coverage
    correlation_present = correlation_scope.get(
        "mode") != "missing_experimental_correlation"
    correlation_status = (
        "pass" if correlation_ready
        else "partial" if correlation_present
        else "missing"
    )
    checks.append(_audit_check(
        "experimental_correlation",
        correlation_status,
        "Final delivery requires correlation to Lenovo or HWPA physical drop-test evidence.",
        evidence=correlation_scope,
        delivery_blocker=not correlation_ready,
    ))

    public_report_count = int(public_validation_scope.get("report_count", 0))
    public_all_passed = bool(public_validation_scope.get(
        "all_public_analog_reports_passed", False))
    public_status = (
        "pass" if public_report_count and public_all_passed
        else "partial" if public_report_count
        else "missing"
    )
    checks.append(_audit_check(
        "public_analog_validation_evidence",
        public_status,
        "Public literature cases can support regression and submodel confidence, but do not count as Lenovo/HWPA final H1-12 evidence.",
        evidence=public_validation_scope,
        delivery_blocker=False,
    ))

    blocking_gaps = [
        {
            "id": check["id"],
            "status": check["status"],
            "summary": check["summary"],
        }
        for check in checks
        if check["delivery_blocker"] and check["status"] != "pass"
    ]
    proxy_workflow_ready = all(
        check["status"] == "pass"
        for check in checks
        if check["id"] in {
            "case_manifest_present",
            "manifest_result_alignment",
            "ppt_standard_case_coverage",
            "h112_location_coverage",
            "h112_required_named_regions",
            "solver_numerical_health",
        }
    )
    return {
        "schema_version": "lenovo_drop_delivery_readiness_v1",
        "verdict": (
            "ready_for_final_delivery"
            if not blocking_gaps else "not_ready_for_final_delivery"
        ),
        "proxy_workflow_ready": bool(proxy_workflow_ready),
        "final_delivery_ready": not bool(blocking_gaps),
        "blocking_gap_count": len(blocking_gaps),
        "blocking_gaps": blocking_gaps,
        "checks": checks,
        "recommendation": (
            "Use the current workflow for proxy automation, standard-case "
            "coverage, and solver development review. Do not use it as final "
            "Lenovo acceptance evidence until all blocking gaps are closed."
        ),
    }


def write_delivery_readiness_audit(path: Path, audit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def run_agent(args):
    results = []
    mesh_data = _read_mesh_input(mesh_json=args.mesh_json, mesh_npz=args.mesh_npz)
    region_rules = load_region_risk_rules(args.region_rules_json)
    acceptance_scope = acceptance_scope_from_region_rules(args.region_rules_json)
    material_groups = material_element_groups(mesh_data)
    material_rules = material_risk_rules_from_mesh(mesh_data)
    h117_specs = select_h117_cases(args.limit_h117, args.include_convertible)
    case_manifest = build_lenovo_case_manifest(
        h117_specs,
        run_h112=args.run_h112,
        h112_model=args.h112_model,
        duration_s=args.duration,
        record_interval=args.record_interval,
        h112_block_mass=args.h112_block_mass,
        h112_contact_stiffness=args.h112_contact_stiffness,
        h112_contact_damping=args.h112_contact_damping,
        h112_pulse_duration=args.h112_pulse_duration,
    )
    correlation_scope = correlation_scope_from_json(
        args.correlation_json, case_manifest)
    h112_contact_validation_scope = h112_contact_validation_scope_from_json(
        args.h112_contact_validation_json, case_manifest)
    public_validation_scope = public_validation_scope_from_reports(
        args.public_validation_report_json)
    case_id_by_execution_name = {
        item["execution_case_name"]: item["case_id"]
        for item in case_manifest["cases"]
    }
    used_target_surfaces = {spec.surface for spec in h117_specs}
    for spec in h117_specs:
        fem, regions = make_model(spec.orientation, mesh_json=args.mesh_json,
                                  mesh_npz=args.mesh_npz,
                                  mesh_data=mesh_data,
                                  require_regions=False)
        initial_positions = fem.positions().copy()
        case = drop_case_from_spec(spec, args.duration, args.record_interval)
        result = run_fem_drop_study(
            fem, case, region_nodes=regions if regions else None,
            element_groups=material_groups if material_groups else None)
        results.append(result_summary(
            result,
            standard_meta={
                "standard": spec.standard,
                "mode": spec.mode,
                "orientation": spec.orientation,
                "height_m": spec.height_m,
                "surface": spec.surface,
                "cycles": spec.cycles,
                "product_mode": spec.product_mode,
                "reference_only": spec.reference_only,
                "impact_velocity_mps": impact_velocity_from_height(spec.height_m),
            },
            stress_limit=args.stress_limit,
            acceleration_limit=args.acceleration_limit,
            energy_growth_limit=args.energy_growth_limit,
            case_id=case_id_by_execution_name.get(result.case_name),
            region_response=region_response_for_report(
                result, fem, regions, initial_positions) if regions else None,
            region_rules=region_rules,
            material_response=element_group_response_for_report(result),
            material_rules=material_rules,
        ))

    if args.run_h112:
        used_target_surfaces.add("steel_plate")
        support_target = target_from_surface("steel_plate")
        if args.h112_model in {
            "contact-v1", "contact-v2", "contact-v3", "contact-v4",
            "contact-v5", "contact-v6",
        }:
            h112_cases = lenovo_h112_contact_cases()
        else:
            h112_cases = lenovo_h112_equivalent_cases()

        for base_case in h112_cases:
            location = h112_location(base_case.name)
            orientation = h112_orientation_for_location(location)
            load_region = h112_load_region_for_location(location)
            fem, regions = make_model(
                orientation,
                mesh_json=args.mesh_json,
                mesh_npz=args.mesh_npz,
                mesh_data=mesh_data,
                regions_json=args.regions_json,
                require_regions=True,
            )
            initial_positions = fem.positions().copy()
            load_nodes = regions[load_region]

            if args.h112_model in {
                "contact-v1", "contact-v2", "contact-v3", "contact-v4",
                "contact-v5", "contact-v6",
            }:
                h112_case = WeightDropContactCase(
                    name=base_case.name,
                    impactor_mass_kg=base_case.impactor_mass_kg,
                    impactor_radius_m=base_case.impactor_radius_m,
                    drop_height_m=base_case.drop_height_m,
                    block_size_m=base_case.block_size_m,
                    block_mass_kg=args.h112_block_mass,
                    impactor_block_stiffness=args.h112_contact_stiffness,
                    impactor_block_damping=args.h112_contact_damping,
                    block_patch_stiffness=args.h112_contact_stiffness,
                    block_patch_damping=args.h112_contact_damping,
                    duration_s=args.duration,
                    safety=0.25,
                    record_interval=args.record_interval,
                )
                result = run_weight_drop_contact(
                    fem, h112_case, load_nodes, target=support_target,
                    region_nodes=regions,
                    element_groups=material_groups if material_groups else None,
                    spatial_footprint=args.h112_model in {
                        "contact-v2", "contact-v3", "contact-v4", "contact-v5",
                        "contact-v6"},
                    block_rotation=args.h112_model in {
                        "contact-v3", "contact-v4", "contact-v5"},
                    surface_area_weights=args.h112_model in {
                        "contact-v4", "contact-v5", "contact-v6"},
                    spherical_impactor=args.h112_model in {"contact-v5", "contact-v6"},
                    block_six_dof=args.h112_model == "contact-v6")
                contact_node_ids = result.histories.get("block_patch_contact_node_ids", [])
                standard_meta = {
                    "standard": "H1-12 Weight Drop Test",
                    "model": h112_solver_model_name(args.h112_model),
                    "location": location,
                    "proxy_orientation": orientation,
                    "impactor_mass_kg": h112_case.impactor_mass_kg,
                    "impactor_radius_m": h112_case.impactor_radius_m,
                    "drop_height_m": h112_case.drop_height_m,
                    "block_size_m": h112_case.block_size_m,
                    "block_mass_kg": h112_case.block_mass_kg,
                    "load_region": load_region,
                    "load_node_count": int(len(load_nodes)),
                    "contact_node_count": int(len(contact_node_ids)),
                    "block_patch_contact_model": str(result.histories.get(
                        "block_patch_contact_model", "unknown")),
                    "impactor_contact_model": str(result.histories.get(
                        "impactor_contact_model", "unknown")),
                    "sphere_block_contact_enabled": bool(result.histories.get(
                        "sphere_block_contact_enabled", False)),
                    "block_patch_contact_weighting": str(result.histories.get(
                        "block_patch_contact_weighting", "unknown")),
                    "block_patch_contact_area_total_m2": float(result.histories.get(
                        "block_patch_contact_area_total_m2", 0.0)),
                    "block_rotation_enabled": bool(result.histories.get(
                        "block_rotation_enabled", False)),
                    "block_six_dof_enabled": bool(result.histories.get(
                        "block_six_dof_enabled", False)),
                    "block_tangential_penalty_enabled": bool(result.histories.get(
                        "block_tangential_penalty_enabled", False)),
                    "block_rotational_inertia_axis1_kgm2": float(
                        result.histories.get("block_rotational_inertia_axis1_kgm2", 0.0)),
                    "block_rotational_inertia_axis2_kgm2": float(
                        result.histories.get("block_rotational_inertia_axis2_kgm2", 0.0)),
                    "block_rotational_inertia_axis3_kgm2": float(
                        result.histories.get("block_rotational_inertia_axis3_kgm2", 0.0)),
                    "block_tangential_stiffness_Npm": float(
                        result.histories.get("block_tangential_stiffness_Npm", 0.0)),
                    "required_named_regions": list(H112_REQUIRED_REGIONS),
                    "impact_velocity_mps": h112_case.impact_speed(),
                    "initial_impactor_momentum_Ns": (
                        h112_case.impactor_mass_kg * h112_case.impact_speed()),
                    "impactor_block_stiffness_Npm": h112_case.impactor_block_stiffness,
                    "block_patch_stiffness_Npm": h112_case.block_patch_stiffness,
                }
            else:
                h112_case = WeightDropEquivalentCase(
                    name=base_case.name,
                    impactor_mass_kg=base_case.impactor_mass_kg,
                    drop_height_m=base_case.drop_height_m,
                    pulse_duration_s=args.h112_pulse_duration,
                    duration_s=args.duration,
                    safety=0.25,
                    record_interval=args.record_interval,
                )
                result = run_equivalent_weight_drop(
                    fem, h112_case, load_nodes, target=support_target,
                    region_nodes=regions,
                    element_groups=material_groups if material_groups else None)
                standard_meta = {
                    "standard": "H1-12 Weight Drop Test",
                    "model": "equivalent_half_sine_force_v0",
                    "location": location,
                    "proxy_orientation": orientation,
                    "impactor_mass_kg": h112_case.impactor_mass_kg,
                    "drop_height_m": h112_case.drop_height_m,
                    "pulse_duration_s": h112_case.pulse_duration_s,
                    "load_region": load_region,
                    "load_node_count": int(len(load_nodes)),
                    "required_named_regions": list(H112_REQUIRED_REGIONS),
                    "impact_velocity_mps": h112_case.impact_speed(),
                    "impulse_Ns": h112_case.impulse(),
                    "peak_force_N": h112_case.peak_force(),
                }

            results.append(result_summary(
                result,
                standard_meta=standard_meta,
                stress_limit=args.stress_limit,
                acceleration_limit=args.acceleration_limit,
                energy_growth_limit=args.energy_growth_limit,
                case_id=case_id_by_execution_name.get(result.case_name),
                region_response=region_response_for_report(
                    result, fem, regions, initial_positions),
                region_rules=region_rules,
                material_response=element_group_response_for_report(result),
                material_rules=material_rules,
            ))

    h112_contact_validation_scope = (
        h112_contact_validation_scope_with_response_comparison(
            h112_contact_validation_scope, results))

    material_scope = material_scope_from_mesh(mesh_data)
    geometry_scope = geometry_scope_from_mesh(mesh_data)
    warnings = []
    if args.region_rules_json is None:
        warnings.append({
            "code": "uncalibrated_proxy_region_rules",
            "message": (
                "Default component-region thresholds are proxy screening "
                "limits, not Lenovo/HWPA calibrated acceptance allowables."
            ),
        })
    elif not acceptance_scope.get("certified_lenovo_acceptance", False):
        warnings.append({
            "code": "uncalibrated_custom_region_rules",
            "message": (
                "Custom component-region thresholds were supplied, but the "
                "region rules JSON did not include certified Lenovo/HWPA "
                "acceptance provenance."
            ),
            "acceptance_scope": acceptance_scope,
        })
    if material_scope["mode"] == "homogenized_from_element_materials_v0":
        warnings.append({
            "code": "homogenized_multi_material_solver",
            "message": (
                "Element material assignments were homogenized into one "
                "effective material for the current FemSolid solver; do not "
                "use this as validated multi-material drop physics."
            ),
        })
    if (material_scope.get("material_risk_rules")
            and not material_scope.get("failure_scope", {}).get(
                "certified_material_failure", False)):
        warnings.append({
            "code": "uncalibrated_material_failure_rules",
            "message": (
                "Material allowables or failure thresholds were supplied, "
                "but the mesh input did not include certified Lenovo/HWPA "
                "material failure provenance."
            ),
            "failure_scope": material_scope.get("failure_scope", {}),
        })
    if (args.correlation_json is not None
            and not (correlation_scope.get("certified_lenovo_correlation", False)
                     and correlation_scope.get("adequate_standard_coverage", False))):
        warnings.append({
            "code": "uncertified_experimental_correlation",
            "message": (
                "Experimental correlation evidence was supplied, but it is "
                "not certified Lenovo/HWPA evidence covering every executed "
                "drop-test standard."
            ),
            "correlation_scope": correlation_scope,
        })
    if (args.h112_contact_validation_json is not None
            and not h112_contact_validation_scope.get("delivery_ready", False)):
        warnings.append({
            "code": "uncertified_h112_contact_validation",
            "message": (
                "H1-12 contact validation evidence was supplied, but it is "
                "not certified evidence covering every executed H1-12 contact "
                "location, required contact metric, and the current solver model."
            ),
            "h112_contact_validation_scope": h112_contact_validation_scope,
        })
    if (args.public_validation_report_json is not None
            and not public_validation_scope.get(
                "all_public_analog_reports_passed", False)):
        warnings.append({
            "code": "public_analog_validation_incomplete",
            "message": (
                "Public analog validation reports were supplied, but one or "
                "more reports did not pass. These reports do not count as "
                "final Lenovo/HWPA H1-12 delivery evidence."
            ),
            "public_validation_scope": public_validation_scope,
        })
    if public_validation_scope.get("warning_count", 0):
        warnings.append({
            "code": "public_analog_validation_warnings",
            "message": (
                "At least one public analog validation metric emitted warnings; "
                "inspect the public_validation_scope before using it as "
                "regression evidence."
            ),
            "public_validation_scope": public_validation_scope,
        })
    softened_warning = softened_target_contact_warning(used_target_surfaces)
    if softened_warning is not None:
        warnings.append(softened_warning)
    h112_warning = h112_contact_model_warning(
        args.h112_model if args.run_h112 else "")
    if (h112_warning is not None
            and not h112_contact_validation_scope.get("delivery_ready", False)):
        warnings.append(h112_warning)
    if args.run_h112 and args.h112_model in {"contact-v4", "contact-v5", "contact-v6"}:
        fallback_cases = [
            r["case"] for r in results
            if r.get("standard_meta", {}).get("standard") == "H1-12 Weight Drop Test"
            and "fallback" in str(r.get("standard_meta", {}).get(
                "block_patch_contact_weighting", ""))
        ]
        if fallback_cases:
            warnings.append({
                "code": "h112_contact_area_weight_fallback",
                "message": (
                    "At least one H1-12 surface-area contact case could not recover "
                    "positive boundary-surface tributary areas for every "
                    "contact node and used uniform contact-node weights."
                ),
                "cases": fallback_cases,
            })

    model_scope = (
        f"external Tet4 mesh NPZ: {args.mesh_npz}"
        if args.mesh_npz is not None
        else f"external Tet4 mesh JSON: {args.mesh_json}"
        if args.mesh_json is not None
        else "coarse proxy body; not final Lenovo geometry"
    )
    region_rules_scope = (
        "custom_region_rules_json"
        if args.region_rules_json is not None
        else "default_uncalibrated_proxy_limits"
    )
    delivery_readiness = build_delivery_readiness_audit(
        case_manifest=case_manifest,
        results=results,
        warnings=warnings,
        model_scope=model_scope,
        geometry_scope=geometry_scope,
        material_scope=material_scope,
        region_rules_scope=region_rules_scope,
        acceptance_scope=acceptance_scope,
        correlation_scope=correlation_scope,
        h112_contact_validation_scope=h112_contact_validation_scope,
        public_validation_scope=public_validation_scope,
    )

    report = {
        "scenario": "lenovo_dropstudy_proxy_agent",
        "model_scope": model_scope,
        "region_rules_scope": region_rules_scope,
        "acceptance_scope": acceptance_scope,
        "geometry_scope": geometry_scope,
        "material_scope": material_scope,
        "correlation_scope": correlation_scope,
        "h112_contact_validation_scope": h112_contact_validation_scope,
        "public_validation_scope": public_validation_scope,
        "case_manifest": case_manifest,
        "delivery_readiness": delivery_readiness,
        "warnings": warnings,
        "case_count": len(results),
        "risk_count": sum(1 for r in results if r["status"] != "pass"),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.case_manifest_output is not None:
        write_case_manifest(args.case_manifest_output, case_manifest)
    if args.delivery_audit_output is not None:
        write_delivery_readiness_audit(args.delivery_audit_output,
                                       delivery_readiness)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("out/drop_study/agent_report.json"))
    parser.add_argument("--case-manifest-output", type=Path, default=None,
                        help="Optional standalone JSON case manifest output")
    parser.add_argument("--delivery-audit-output", type=Path, default=None,
                        help="Optional standalone JSON delivery-readiness audit output")
    parser.add_argument("--limit-h117", type=int, default=3,
                        help="0 means all generated H1-17 cases")
    parser.add_argument("--include-convertible", action="store_true")
    parser.add_argument("--run-h112", action="store_true")
    parser.add_argument("--h112-model",
                        choices=("contact-v6", "contact-v5", "contact-v4", "contact-v3",
                                 "contact-v2", "contact-v1", "equivalent"),
                        default="contact-v6")
    parser.add_argument("--h112-block-mass", type=float, default=0.10)
    parser.add_argument("--h112-contact-stiffness", type=float, default=5.0e6)
    parser.add_argument("--h112-contact-damping", type=float, default=250.0)
    parser.add_argument("--mesh-json", type=Path, default=None,
                        help="Optional Tet4 mesh JSON with nodes/elements/material/regions")
    parser.add_argument("--mesh-npz", type=Path, default=None,
                        help="Optional Tet4 mesh NPZ with nodes/elements/material/regions")
    parser.add_argument("--regions-json", type=Path, default=None,
                        help="Optional JSON node-region map for the current proxy mesh")
    parser.add_argument("--region-rules-json", type=Path, default=None,
                        help="Optional JSON region risk rule override")
    parser.add_argument("--correlation-json", type=Path, default=None,
                        help="Optional Lenovo/HWPA experimental correlation evidence JSON")
    parser.add_argument("--h112-contact-validation-json", type=Path, default=None,
                        help="Optional certified H1-12 contact physics validation evidence JSON")
    parser.add_argument("--public-validation-report-json", type=Path,
                        action="append", default=None,
                        help="Optional public analog validation report JSON; may be repeated")
    parser.add_argument("--duration", type=float, default=0.004)
    parser.add_argument("--record-interval", type=int, default=5)
    parser.add_argument("--h112-pulse-duration", type=float, default=2.0e-3)
    parser.add_argument("--stress-limit", type=float, default=DEFAULT_GLOBAL_STRESS_LIMIT,
                        help="Global stress proxy limit. Default is effectively disabled.")
    parser.add_argument("--acceleration-limit", type=float, default=5.0e4)
    parser.add_argument("--energy-growth-limit", type=float, default=10.0)
    args = parser.parse_args(argv)
    report = run_agent(args)
    print(json.dumps({
        "output": str(args.output),
        "case_count": report["case_count"],
        "risk_count": report["risk_count"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
