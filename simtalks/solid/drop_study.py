"""Drop-study utilities for electronic-product impact workflows.

This module is the first Lenovo DropStudy implementation step.  It wraps the
existing :class:`FemSolid` explicit Tet4 solver with a rigid-plane penalty
contact loop and standard-case helpers.  The v0 scope is deliberately narrow:
single deformable body, linear elastic FEM, rigid target plane, host-side
contact force assembly, and diagnostic histories.

It is not yet a full product-level laptop/phone drop solver.  The product path
is documented in ``docs/drop_study/PROJECT_PLAN.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np


def _vec3(value, *, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a vec3")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _unit(value, *, name: str) -> np.ndarray:
    arr = _vec3(value, name=name)
    n = float(np.linalg.norm(arr))
    if n <= 0.0:
        raise ValueError(f"{name} must be nonzero")
    return arr / n


def impact_velocity_from_height(height_m: float, gravity: float = 9.81) -> float:
    """Return free-fall impact speed ``sqrt(2 g h)``.

    Parameters are SI units.  This is the standard drop-study conversion used
    when the pre-impact free fall is replaced by an equivalent initial impact
    velocity.
    """

    h = float(height_m)
    g = float(gravity)
    if h < 0.0:
        raise ValueError("height_m must be >= 0")
    if g <= 0.0:
        raise ValueError("gravity must be positive")
    return math.sqrt(2.0 * g * h)


@dataclass(frozen=True)
class RigidPlaneTarget:
    """Rigid target plane with penalty contact parameters.

    ``normal`` points from the target into the valid half-space occupied by the
    dropped body.  A node penetrates the plane when
    ``dot(x - point, normal) < 0``.
    """

    name: str = "rigid_plane"
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    stiffness: float = 1.0e6
    damping: float = 0.0
    friction: float = 0.0
    friction_regularization_mps: float = 1.0e-3

    def __post_init__(self) -> None:
        if self.stiffness <= 0.0:
            raise ValueError("target stiffness must be positive")
        if self.damping < 0.0:
            raise ValueError("target damping must be >= 0")
        if self.friction < 0.0:
            raise ValueError("target friction must be >= 0")
        if self.friction_regularization_mps <= 0.0:
            raise ValueError("friction_regularization_mps must be positive")
        _unit(self.normal, name="normal")
        _vec3(self.point, name="point")

    @property
    def normal_array(self) -> np.ndarray:
        return _unit(self.normal, name="normal")

    @property
    def point_array(self) -> np.ndarray:
        return _vec3(self.point, name="point")


def steel_plate_target(**overrides) -> RigidPlaneTarget:
    data = dict(name="steel_plate", stiffness=5.0e7, damping=1.0e3, friction=0.3)
    data.update(overrides)
    return RigidPlaneTarget(**data)


def lauan_wood_target(**overrides) -> RigidPlaneTarget:
    data = dict(name="lauan_wood", stiffness=5.0e6, damping=8.0e2, friction=0.45)
    data.update(overrides)
    return RigidPlaneTarget(**data)


def concrete_vinyl_target(**overrides) -> RigidPlaneTarget:
    data = dict(name="concrete_with_vinyl_carpet", stiffness=1.0e7,
                damping=1.2e3, friction=0.5)
    data.update(overrides)
    return RigidPlaneTarget(**data)


@dataclass(frozen=True)
class DropCase:
    """A single rigid-plane drop/impact case."""

    name: str
    target: RigidPlaneTarget = field(default_factory=RigidPlaneTarget)
    drop_height_m: float | None = None
    impact_velocity_mps: float | None = None
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    duration_s: float = 0.01
    safety: float = 0.35
    record_interval: int = 1

    def impact_speed(self) -> float:
        if self.impact_velocity_mps is not None:
            v = float(self.impact_velocity_mps)
            if v < 0.0:
                raise ValueError("impact_velocity_mps must be >= 0")
            return v
        if self.drop_height_m is None:
            return 0.0
        gmag = float(np.linalg.norm(_vec3(self.gravity, name="gravity")))
        return impact_velocity_from_height(self.drop_height_m, gmag)


@dataclass(frozen=True)
class ContactState:
    forces: np.ndarray
    total_force: np.ndarray
    max_penetration: float
    active_nodes: int


@dataclass(frozen=True)
class DropStudyResult:
    case_name: str
    dt: float
    steps: int
    peak_contact_force: float
    max_penetration: float
    peak_acceleration: float
    peak_von_mises: float
    final_kinetic_energy: float
    final_strain_energy: float
    histories: dict[str, Any]

    @property
    def finite(self) -> bool:
        values = [
            self.peak_contact_force,
            self.max_penetration,
            self.peak_acceleration,
            self.peak_von_mises,
            self.final_kinetic_energy,
            self.final_strain_energy,
        ]
        return bool(np.all(np.isfinite(values)))


@dataclass(frozen=True)
class WeightDropEquivalentCase:
    """Equivalent-force v0 model for Lenovo H1-12 weight drop.

    The real H1-12 setup is a 2.5 kg mass dropped from 25 cm onto a hard block
    on the UUT.  This v0 model does not simulate the ball/block contact pair.
    It converts the impact momentum into a half-sine force pulse over selected
    FEM nodes.  The force pulse is useful for Agent plumbing and early design
    sensitivity, but not yet a validated H1-12 final solver.
    """

    name: str
    impactor_mass_kg: float = 2.5
    drop_height_m: float = 0.25
    pulse_duration_s: float = 2.0e-3
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    duration_s: float = 0.01
    safety: float = 0.35
    record_interval: int = 1

    def impact_speed(self) -> float:
        gmag = float(np.linalg.norm(_vec3(self.gravity, name="gravity")))
        return impact_velocity_from_height(self.drop_height_m, gmag)

    def impulse(self) -> float:
        return float(self.impactor_mass_kg) * self.impact_speed()

    def peak_force(self) -> float:
        if self.pulse_duration_s <= 0.0:
            raise ValueError("pulse_duration_s must be positive")
        # Integral_0^T F0 sin(pi t/T) dt = 2 F0 T / pi = impulse.
        return 0.5 * math.pi * self.impulse() / self.pulse_duration_s


@dataclass(frozen=True)
class WeightDropContactCase:
    """Minimal explicit v1 model for Lenovo H1-12 weight drop.

    This keeps the FEM model deformable, but represents the steel weight and
    hard block with low-order rigid degrees of freedom along ``direction``.
    Contact-v5 adds an explicit spherical impactor geometry for the ball/block
    pair, while the block-to-UUT side is still a reduced footprint model.  This
    is a step beyond the half-sine equivalent pulse because the load is
    generated by impactor mass, velocity, contact stiffness, and rigid-body
    state.  It is still not a validated full three-dimensional ball/block/UUT
    contact solver.
    """

    name: str
    impactor_mass_kg: float = 2.5
    impactor_radius_m: float = 0.0425
    drop_height_m: float = 0.25
    block_size_m: tuple[float, float, float] = (0.100, 0.050, 0.020)
    block_mass_kg: float = 0.10
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    impactor_block_stiffness: float = 5.0e6
    impactor_block_damping: float = 250.0
    block_patch_stiffness: float = 5.0e6
    block_patch_damping: float = 250.0
    duration_s: float = 0.01
    safety: float = 0.25
    record_interval: int = 1

    def __post_init__(self) -> None:
        if self.impactor_mass_kg <= 0.0:
            raise ValueError("impactor_mass_kg must be positive")
        if self.impactor_radius_m <= 0.0:
            raise ValueError("impactor_radius_m must be positive")
        if self.block_mass_kg <= 0.0:
            raise ValueError("block_mass_kg must be positive")
        if self.drop_height_m < 0.0:
            raise ValueError("drop_height_m must be >= 0")
        if len(self.block_size_m) != 3 or any(float(v) <= 0.0 for v in self.block_size_m):
            raise ValueError("block_size_m must contain three positive values")
        if self.impactor_block_stiffness <= 0.0:
            raise ValueError("impactor_block_stiffness must be positive")
        if self.impactor_block_damping < 0.0:
            raise ValueError("impactor_block_damping must be >= 0")
        if self.block_patch_stiffness <= 0.0:
            raise ValueError("block_patch_stiffness must be positive")
        if self.block_patch_damping < 0.0:
            raise ValueError("block_patch_damping must be >= 0")
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        if self.record_interval < 1:
            raise ValueError("record_interval must be >= 1")
        _unit(self.direction, name="direction")
        _vec3(self.gravity, name="gravity")

    def impact_speed(self) -> float:
        gmag = float(np.linalg.norm(_vec3(self.gravity, name="gravity")))
        return impact_velocity_from_height(self.drop_height_m, gmag)


@dataclass(frozen=True)
class LenovoDropCaseSpec:
    standard: str
    mode: str
    orientation: str
    height_m: float
    surface: str
    cycles: int = 1
    power_state: str = "power_off"
    lcd_state: str = "closed"
    product_mode: str = "notebook"
    reference_only: bool = False


def lenovo_h112_weight_drop_spec() -> dict:
    """Machine-readable constants extracted from H1-12 in the Lenovo PPT."""

    return {
        "standard": "H1-12 Weight Drop Test",
        "scope": ["LCD", "battery", "structural vendors"],
        "block_size_m": (0.100, 0.050, 0.020),
        "impactor_mass_kg": 2.5,
        "impactor_radius_m": 0.0425,
        "drop_height_m": 0.25,
        "locations": ["front_edge", "rear_edge", "upside_down_front_edge",
                      "upside_down_rear_edge"],
        "acceptance": [
            "no_glass_crack",
            "no_cover_crack",
            "no_malfunction",
            "metal_cover_slight_deformation_accepted",
            "no_mark_on_battery_structure",
        ],
    }


def lenovo_h112_equivalent_cases() -> list[WeightDropEquivalentCase]:
    spec = lenovo_h112_weight_drop_spec()
    return [
        WeightDropEquivalentCase(
            name=f"h112_weight_drop_{location}",
            impactor_mass_kg=spec["impactor_mass_kg"],
            drop_height_m=spec["drop_height_m"],
        )
        for location in spec["locations"]
    ]


def lenovo_h112_contact_cases() -> list[WeightDropContactCase]:
    spec = lenovo_h112_weight_drop_spec()
    return [
        WeightDropContactCase(
            name=f"h112_weight_drop_contact_{location}",
            impactor_mass_kg=spec["impactor_mass_kg"],
            impactor_radius_m=spec["impactor_radius_m"],
            drop_height_m=spec["drop_height_m"],
            block_size_m=spec["block_size_m"],
        )
        for location in spec["locations"]
    ]


def lenovo_h117_bare_system_cases(
    *,
    include_reference: bool = True,
    include_tco: bool = True,
    product_modes: tuple[str, ...] = ("notebook",),
) -> list[LenovoDropCaseSpec]:
    """Return H1-17 bare-system drop cases from the PPT.

    The returned records are standard definitions, not solved cases.  The Agent
    layer later maps each orientation to model transforms and named probes.
    """

    modes = tuple(str(m) for m in product_modes)
    if not modes:
        raise ValueError("product_modes must contain at least one mode")

    def add(case: LenovoDropCaseSpec) -> None:
        for product_mode in modes:
            cases.append(LenovoDropCaseSpec(
                standard=case.standard,
                mode=case.mode,
                orientation=case.orientation,
                height_m=case.height_m,
                surface=case.surface,
                cycles=case.cycles,
                power_state=case.power_state,
                lcd_state=case.lcd_state,
                product_mode=product_mode,
                reference_only=case.reference_only,
            ))

    cases: list[LenovoDropCaseSpec] = []
    add(LenovoDropCaseSpec(
        standard="H1-17 Bare System Drop Test",
        mode="mode1_burn_in_lcd_open_90deg",
        orientation="bottom",
        height_m=0.075,
        surface="lauan_wood",
        power_state="power_on_burn_in",
        lcd_state="open_90deg",
    ))
    for orientation in ("right", "left", "front", "rear"):
        add(LenovoDropCaseSpec(
            standard="H1-17 Bare System Drop Test",
            mode="mode2_lcd_closed_15cm_side_cycles",
            orientation=orientation,
            height_m=0.15,
            surface="concrete_with_vinyl_carpet",
            cycles=10,
            power_state="power_off",
            lcd_state="closed",
        ))
    for orientation in ("bottom", "top", "right", "left", "front", "rear"):
        add(LenovoDropCaseSpec(
            standard="H1-17 Bare System Drop Test",
            mode="mode3_lcd_closed_30cm_faces",
            orientation=orientation,
            height_m=0.30,
            surface="lauan_wood",
            power_state="power_off",
            lcd_state="closed",
        ))
    if include_reference:
        for orientation in ("bottom", "top", "right", "left", "front", "rear",
                            "right_rear_corner", "left_rear_corner",
                            "right_front_corner", "left_front_corner"):
            add(LenovoDropCaseSpec(
                standard="H1-17 Bare System Drop Test",
                mode="mode4_lcd_closed_45cm_reference",
                orientation=orientation,
                height_m=0.45,
                surface="lauan_wood",
                power_state="power_off",
                lcd_state="closed",
                reference_only=True,
            ))
    if include_tco:
        for i in range(8):
            add(LenovoDropCaseSpec(
                standard="H1-17 TCO Corner Drop",
                mode="tco_lcd_closed_45cm_steel_corners",
                orientation=f"corner_{i + 1}",
                height_m=0.45,
                surface="steel_plate",
                power_state="power_off",
                lcd_state="closed",
            ))
    return cases


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    """Return von Mises equivalent stress for ``(..., 3, 3)`` tensors."""

    sig = np.asarray(stress, dtype=np.float64)
    if sig.shape[-2:] != (3, 3):
        raise ValueError("stress must end with shape (3, 3)")
    tr = np.trace(sig, axis1=-2, axis2=-1) / 3.0
    dev = sig - tr[..., None, None] * np.eye(3)
    return np.sqrt(1.5 * np.sum(dev * dev, axis=(-2, -1)))


def rigid_plane_contact(positions: np.ndarray, velocities: np.ndarray,
                        target: RigidPlaneTarget) -> ContactState:
    """Assemble nodal penalty contact forces against a rigid plane."""

    x = np.asarray(positions, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    if x.shape != v.shape or x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("positions and velocities must both be (n, 3)")
    n = target.normal_array
    p0 = target.point_array
    signed = (x - p0) @ n
    active = signed < 0.0
    forces = np.zeros_like(x)
    if not np.any(active):
        return ContactState(forces=forces, total_force=np.zeros(3),
                            max_penetration=0.0, active_nodes=0)

    penetration = -signed[active]
    vn = v[active] @ n
    fn = target.stiffness * penetration
    approaching = vn < 0.0
    fn[approaching] += -target.damping * vn[approaching]
    fn = np.maximum(fn, 0.0)
    f = fn[:, None] * n[None, :]

    if target.friction > 0.0:
        vt = v[active] - vn[:, None] * n[None, :]
        vt_norm = np.linalg.norm(vt, axis=1)
        denom = np.sqrt(vt_norm * vt_norm + target.friction_regularization_mps ** 2)
        ft = -target.friction * fn[:, None] * (vt / denom[:, None])
        f += ft

    forces[active] = f
    return ContactState(forces=forces,
                        total_force=np.sum(forces, axis=0),
                        max_penetration=float(np.max(penetration)),
                        active_nodes=int(np.count_nonzero(active)))


def _recommended_contact_dt(masses: np.ndarray, target: RigidPlaneTarget,
                            safety: float) -> float:
    m_min = float(np.min(np.asarray(masses, dtype=np.float64)))
    if m_min <= 0.0:
        raise ValueError("all nodal masses must be positive")
    return float(safety) * math.sqrt(m_min / target.stiffness)


def _recommended_pair_dt(m1: float, m2: float, stiffness: float,
                         safety: float) -> float:
    m1 = float(m1)
    m2 = float(m2)
    k = float(stiffness)
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError("contact pair masses must be positive")
    if k <= 0.0:
        raise ValueError("contact pair stiffness must be positive")
    m_eff = (m1 * m2) / (m1 + m2)
    return float(safety) * math.sqrt(m_eff / k)


def _recommended_weighted_node_dt(masses: np.ndarray, stiffness: float,
                                  weights: np.ndarray,
                                  safety: float) -> float:
    m = np.asarray(masses, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if m.size == 0:
        raise ValueError("contact node masses must not be empty")
    if m.shape != w.shape:
        raise ValueError("contact node masses and weights must have same shape")
    if np.any(m <= 0.0):
        raise ValueError("contact node masses must be positive")
    if np.any(w <= 0.0):
        raise ValueError("contact node weights must be positive")
    k = float(stiffness)
    if k <= 0.0:
        raise ValueError("contact stiffness must be positive")
    return float(safety) * float(np.min(np.sqrt(m / (k * w))))


def _fallback_tangent(normal: np.ndarray) -> np.ndarray:
    candidates = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    axis = min(candidates, key=lambda c: abs(float(c @ normal)))
    axis = axis - float(axis @ normal) * normal
    return axis / np.linalg.norm(axis)


def _footprint_axes(points: np.ndarray,
                    normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    center = np.mean(pts, axis=0)
    rel = pts - center
    tangent = rel - np.outer(rel @ n, n)
    if tangent.shape[0] >= 2 and np.linalg.norm(tangent) > 1.0e-14:
        _, _, vh = np.linalg.svd(tangent, full_matrices=False)
        axis1 = vh[0]
        axis1 = axis1 - float(axis1 @ n) * n
        norm = np.linalg.norm(axis1)
        if norm > 1.0e-14:
            axis1 = axis1 / norm
        else:
            axis1 = _fallback_tangent(n)
    else:
        axis1 = _fallback_tangent(n)
    axis2 = np.cross(n, axis1)
    axis2 = axis2 / np.linalg.norm(axis2)
    return axis1, axis2


def _footprint_normal_tolerance(positions: np.ndarray, nodes: np.ndarray,
                                center: np.ndarray,
                                normal: np.ndarray) -> float:
    node_normal = (positions[nodes] - center) @ normal
    spread = float(np.max(np.abs(node_normal))) if node_normal.size else 0.0
    return max(1.0e-9, min(5.0e-4, spread + 1.0e-5))


_TET4_FACE_LOCAL_IDS = (
    (0, 1, 2),
    (0, 3, 1),
    (1, 3, 2),
    (2, 3, 0),
)


def _clip_polygon_halfspace(poly: list[tuple[float, float]], *,
                            axis: int, limit: float,
                            keep_less_equal: bool) -> list[tuple[float, float]]:
    if not poly:
        return []

    def inside(point: tuple[float, float]) -> bool:
        value = point[axis]
        return value <= limit + 1.0e-15 if keep_less_equal else value >= limit - 1.0e-15

    def intersect(p0: tuple[float, float],
                  p1: tuple[float, float]) -> tuple[float, float]:
        v0 = p0[axis]
        v1 = p1[axis]
        denom = v1 - v0
        if abs(denom) <= 1.0e-30:
            return p1
        t = (limit - v0) / denom
        return (
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
        )

    out: list[tuple[float, float]] = []
    prev = poly[-1]
    prev_inside = inside(prev)
    for current in poly:
        current_inside = inside(current)
        if current_inside:
            if not prev_inside:
                out.append(intersect(prev, current))
            out.append(current)
        elif prev_inside:
            out.append(intersect(prev, current))
        prev = current
        prev_inside = current_inside
    return out


def _clip_triangle_to_rectangle_area(points_2d: np.ndarray,
                                     half1: float, half2: float) -> float:
    poly = [(float(p[0]), float(p[1])) for p in np.asarray(points_2d, dtype=np.float64)]
    for axis, limit, keep_le in (
        (0, half1, True),
        (0, -half1, False),
        (1, half2, True),
        (1, -half2, False),
    ):
        poly = _clip_polygon_halfspace(poly, axis=axis, limit=limit,
                                       keep_less_equal=keep_le)
        if len(poly) < 3:
            return 0.0
    area = 0.0
    for i, p0 in enumerate(poly):
        p1 = poly[(i + 1) % len(poly)]
        area += p0[0] * p1[1] - p1[0] * p0[1]
    return 0.5 * abs(area)


def _tet4_boundary_faces(elements: np.ndarray) -> list[tuple[int, int, int]]:
    conn = np.asarray(elements, dtype=np.int64)
    if conn.ndim != 2 or conn.shape[1] != 4:
        raise ValueError("elements must be a Tet4 connectivity array")
    counts: dict[tuple[int, int, int], int] = {}
    faces: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for tet in conn:
        for local in _TET4_FACE_LOCAL_IDS:
            face = tuple(int(tet[i]) for i in local)
            key = tuple(sorted(face))
            counts[key] = counts.get(key, 0) + 1
            faces[key] = face
    return [faces[key] for key, count in counts.items() if count == 1]


def _surface_tributary_contact_areas(
    positions: np.ndarray,
    elements: np.ndarray,
    contact_nodes: np.ndarray,
    direction: np.ndarray,
    axis1: np.ndarray,
    axis2: np.ndarray,
    center: np.ndarray,
    block_size_m: tuple[float, float, float],
) -> np.ndarray | None:
    """Estimate contact-node tributary areas from boundary Tet4 faces.

    The patch still acts on the selected contact nodes.  Boundary triangles
    adjacent to those nodes contribute one third of their area to each contact
    vertex on the face; the final force weights are normalized by the returned
    area vector.  ``None`` asks the caller to fall back to uniform node weights.
    """

    pos = np.asarray(positions, dtype=np.float64)
    nodes = np.asarray(contact_nodes, dtype=np.int64).reshape(-1)
    if nodes.size == 0:
        return None
    contact_set = {int(n) for n in nodes}
    normal = _unit(direction, name="direction")
    size = np.asarray(block_size_m, dtype=np.float64)
    half1 = 0.5 * float(size[0])
    half2 = 0.5 * float(size[1])
    normal_tol = _footprint_normal_tolerance(pos, nodes, center, normal)
    node_to_slot = {int(node): i for i, node in enumerate(nodes)}
    areas = np.zeros(nodes.size, dtype=np.float64)

    for face in _tet4_boundary_faces(elements):
        face_ids = np.asarray(face, dtype=np.int64)
        contact_face_nodes = [int(n) for n in face_ids if int(n) in contact_set]
        if not contact_face_nodes:
            continue
        pts = pos[face_ids]
        rel_pts = pts - center
        if np.max(np.abs(rel_pts @ normal)) > normal_tol:
            continue

        cross = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        twice_area = float(np.linalg.norm(cross))
        if twice_area <= 0.0:
            continue
        face_normal = cross / twice_area
        projection = abs(float(face_normal @ normal))
        if projection < 0.25:
            continue
        points_2d = np.column_stack((rel_pts @ axis1, rel_pts @ axis2))
        projected_area = _clip_triangle_to_rectangle_area(points_2d, half1, half2)
        if projected_area <= 0.0:
            continue
        tri_area = projected_area / projection
        share = tri_area / float(len(contact_face_nodes))
        for node in contact_face_nodes:
            areas[node_to_slot[node]] += share

    if np.any(areas <= 0.0):
        return None
    total = float(np.sum(areas))
    if total <= 0.0 or not np.isfinite(total):
        return None
    return areas


def _block_footprint_nodes(positions: np.ndarray, seed_nodes: np.ndarray,
                           direction: np.ndarray,
                           block_size_m: tuple[float, float, float]) -> np.ndarray:
    """Select FEM nodes under a rigid rectangular hard-block footprint.

    ``seed_nodes`` defines the block center and in-plane orientation.  The
    returned set always includes the seed nodes so coarse proxy meshes do not
    lose the user-specified contact patch when the mesh is sparser than the
    100 x 50 mm H1-12 block.
    """

    pos = np.asarray(positions, dtype=np.float64)
    seeds = np.asarray(seed_nodes, dtype=np.int64).reshape(-1)
    if seeds.size == 0:
        raise ValueError("seed_nodes must not be empty")
    normal = _unit(direction, name="direction")
    axis1, axis2 = _footprint_axes(pos[seeds], normal)
    center = np.mean(pos[seeds], axis=0)
    size = np.asarray(block_size_m, dtype=np.float64)
    half1 = 0.5 * float(size[0])
    half2 = 0.5 * float(size[1])
    normal_tol = _footprint_normal_tolerance(pos, seeds, center, normal)
    rel = pos - center
    in_plane = (
        (np.abs(rel @ axis1) <= half1 + 1.0e-12)
        & (np.abs(rel @ axis2) <= half2 + 1.0e-12)
        & (np.abs(rel @ normal) <= normal_tol)
    )
    selected = np.flatnonzero(in_plane)
    return np.unique(np.concatenate([seeds, selected]))


def _block_rotational_inertia(case: WeightDropContactCase) -> tuple[float, float]:
    sx, sy, sz = [float(v) for v in case.block_size_m]
    m = float(case.block_mass_kg)
    return (
        m * (sy * sy + sz * sz) / 12.0,
        m * (sx * sx + sz * sz) / 12.0,
    )


def _block_rotational_inertia_3d(case: WeightDropContactCase) -> np.ndarray:
    sx, sy, sz = [float(v) for v in case.block_size_m]
    m = float(case.block_mass_kg)
    return np.asarray([
        m * (sy * sy + sz * sz) / 12.0,
        m * (sx * sx + sz * sz) / 12.0,
        m * (sx * sx + sy * sy) / 12.0,
    ], dtype=np.float64)


class _RegionPeakObserver:
    def __init__(self, fem, region_nodes, initial_positions):
        self._peak: dict[str, dict[str, float | int | str]] = {}
        self._maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._node_disp_peak: dict[str, np.ndarray] = {}
        self._node_speed_peak: dict[str, np.ndarray] = {}
        self._elem_vm_peak: dict[str, np.ndarray] = {}
        self._initial = np.asarray(initial_positions, dtype=np.float64)
        if not region_nodes:
            return
        conn = fem.conn.numpy().astype(np.int64).reshape(fem.n_elem, 4)
        for name, ids in region_nodes.items():
            arr = (
                ids.astype(np.int64, copy=False).reshape(-1)
                if isinstance(ids, np.ndarray)
                else np.asarray(list(ids), dtype=np.int64).reshape(-1)
            )
            if arr.size == 0:
                raise ValueError(f"empty region_nodes entry: {name}")
            if arr.min() < 0 or arr.max() >= fem.n_node:
                raise ValueError(f"region_nodes out of range: {name}")
            arr = np.unique(arr)
            elem_ids = np.flatnonzero(np.any(np.isin(conn, arr), axis=1))
            key = str(name)
            self._maps[key] = (arr, elem_ids)
            self._node_disp_peak[key] = np.zeros(arr.size, dtype=np.float64)
            self._node_speed_peak[key] = np.zeros(arr.size, dtype=np.float64)
            self._elem_vm_peak[key] = np.zeros(elem_ids.size, dtype=np.float64)
            self._peak[key] = {
                "node_count": int(arr.size),
                "max_displacement_m": 0.0,
                "mean_displacement_m": 0.0,
                "max_speed_mps": 0.0,
                "mean_speed_mps": 0.0,
                "max_von_mises_Pa": 0.0,
                "mean_von_mises_Pa": 0.0,
                "temporal_mode": "peak_over_steps",
            }

    def update(self, positions: np.ndarray, velocities: np.ndarray,
               elem_von_mises: np.ndarray) -> None:
        pos = np.asarray(positions, dtype=np.float64)
        vel = np.asarray(velocities, dtype=np.float64)
        elem_vm = np.asarray(elem_von_mises, dtype=np.float64)
        for name, (nodes, elem_ids) in self._maps.items():
            disp = np.linalg.norm(pos[nodes] - self._initial[nodes], axis=1)
            speed = np.linalg.norm(vel[nodes], axis=1)
            region_vm = elem_vm[elem_ids]
            peak = self._peak[name]
            disp_peak = self._node_disp_peak[name]
            speed_peak = self._node_speed_peak[name]
            np.maximum(disp_peak, disp, out=disp_peak)
            np.maximum(speed_peak, speed, out=speed_peak)
            peak["max_displacement_m"] = float(np.max(disp_peak))
            peak["mean_displacement_m"] = float(np.mean(disp_peak))
            peak["max_speed_mps"] = float(np.max(speed_peak))
            peak["mean_speed_mps"] = float(np.mean(speed_peak))
            if region_vm.size:
                vm_peak = self._elem_vm_peak[name]
                np.maximum(vm_peak, region_vm, out=vm_peak)
                peak["max_von_mises_Pa"] = float(np.max(vm_peak))
                peak["mean_von_mises_Pa"] = float(np.mean(vm_peak))

    def response(self) -> dict[str, dict[str, float | int | str]]:
        return self._peak


class _ElementGroupPeakObserver:
    def __init__(self, fem, element_groups):
        self._peak: dict[str, dict[str, float | int | str]] = {}
        self._maps: dict[str, np.ndarray] = {}
        self._elem_vm_peak: dict[str, np.ndarray] = {}
        self._elem_principal_peak: dict[str, np.ndarray] = {}
        if not element_groups:
            return
        for name, ids in element_groups.items():
            arr = (
                ids.astype(np.int64, copy=False).reshape(-1)
                if isinstance(ids, np.ndarray)
                else np.asarray(list(ids), dtype=np.int64).reshape(-1)
            )
            if arr.size == 0:
                raise ValueError(f"empty element_groups entry: {name}")
            if arr.min() < 0 or arr.max() >= fem.n_elem:
                raise ValueError(f"element_groups out of range: {name}")
            arr = np.unique(arr)
            key = str(name)
            self._maps[key] = arr
            self._elem_vm_peak[key] = np.zeros(arr.size, dtype=np.float64)
            self._elem_principal_peak[key] = np.zeros(arr.size, dtype=np.float64)
            self._peak[key] = {
                "element_count": int(arr.size),
                "max_von_mises_Pa": 0.0,
                "mean_von_mises_Pa": 0.0,
                "max_principal_tensile_stress_Pa": 0.0,
                "mean_principal_tensile_stress_Pa": 0.0,
                "temporal_mode": "peak_over_steps",
            }

    def update(self, element_stresses: np.ndarray,
               elem_von_mises: np.ndarray) -> None:
        if not self._maps:
            return
        stress = np.asarray(element_stresses, dtype=np.float64)
        elem_vm = np.asarray(elem_von_mises, dtype=np.float64)
        principal = np.maximum(np.linalg.eigvalsh(stress)[:, -1], 0.0)
        for name, elem_ids in self._maps.items():
            group_vm = elem_vm[elem_ids]
            group_principal = principal[elem_ids]
            vm_peak = self._elem_vm_peak[name]
            principal_peak = self._elem_principal_peak[name]
            np.maximum(vm_peak, group_vm, out=vm_peak)
            np.maximum(principal_peak, group_principal, out=principal_peak)
            peak = self._peak[name]
            peak["max_von_mises_Pa"] = float(np.max(vm_peak))
            peak["mean_von_mises_Pa"] = float(np.mean(vm_peak))
            peak["max_principal_tensile_stress_Pa"] = float(np.max(principal_peak))
            peak["mean_principal_tensile_stress_Pa"] = float(np.mean(principal_peak))

    def response(self) -> dict[str, dict[str, float | int | str]]:
        return self._peak


def _run_weight_drop_contact_six_dof(
    fem,
    case: WeightDropContactCase,
    load_nodes: Iterable[int],
    *,
    target: RigidPlaneTarget | None = None,
    region_nodes: dict[str, Iterable[int]] | None = None,
    element_groups: dict[str, Iterable[int]] | None = None,
    spatial_footprint: bool = True,
    surface_area_weights: bool = True,
    spherical_impactor: bool = True,
    dt: float | None = None,
    steps: int | None = None,
) -> DropStudyResult:
    """Run the H1-12 v6 six-DOF rigid hard-block contact path.

    The steel ball remains a one-dimensional impactor along ``direction``.
    The hard block is advanced as a small-rotation rigid body with 3D
    translation, 3D angular velocity, finite bottom-face normal contact, and a
    tangential penalty tie over active contact nodes.  This is still not a
    general body-body contact engine, but it records enough rigid-body state to
    make the remaining validation gap explicit.
    """

    nodes = np.asarray(list(load_nodes), dtype=np.int64)
    if nodes.size == 0:
        raise ValueError("load_nodes must not be empty")
    if nodes.min() < 0 or nodes.max() >= fem.n_node:
        raise ValueError("load node index out of range")
    if not spatial_footprint:
        raise ValueError("block_six_dof requires spatial_footprint=True")

    direction = _unit(case.direction, name="direction")
    gravity = _vec3(case.gravity, name="gravity")
    masses = fem.m_node.numpy().astype(np.float64)
    initial_positions = fem.positions().astype(np.float64)
    footprint_axis1, footprint_axis2 = _footprint_axes(
        initial_positions[nodes], direction)
    footprint_center = np.mean(initial_positions[nodes], axis=0)
    contact_nodes = _block_footprint_nodes(
        initial_positions, nodes, direction, case.block_size_m)
    rel_contact_bottom = initial_positions[contact_nodes] - footprint_center
    sx, sy, sz = [float(v) for v in case.block_size_m]
    r_contact = rel_contact_bottom + direction * (0.5 * sz)
    r_top_center = -direction * (0.5 * sz)
    r_bottom_center = direction * (0.5 * sz)
    block_com_initial = footprint_center - direction * (0.5 * sz)
    block_top_initial = footprint_center - direction * sz
    block_inertia = _block_rotational_inertia_3d(case)

    patch_mass = float(np.sum(masses[contact_nodes]))
    if patch_mass <= 0.0:
        raise ValueError("contact nodes must have positive total mass")
    contact_weights = np.full(contact_nodes.size, 1.0 / contact_nodes.size,
                              dtype=np.float64)
    contact_areas = np.zeros(contact_nodes.size, dtype=np.float64)
    contact_area_total = 0.0
    if surface_area_weights:
        conn = fem.conn.numpy().astype(np.int64).reshape(fem.n_elem, 4)
        tributary_areas = _surface_tributary_contact_areas(
            initial_positions,
            conn,
            contact_nodes,
            direction,
            footprint_axis1,
            footprint_axis2,
            footprint_center,
            case.block_size_m,
        )
        if tributary_areas is not None:
            contact_areas = tributary_areas.astype(np.float64)
            contact_area_total = float(np.sum(contact_areas))
            contact_weights = contact_areas / contact_area_total
            contact_weighting = "surface_tributary_area_v6"
        else:
            contact_weighting = "uniform_node_area_fallback_v6"
    else:
        contact_weighting = "uniform_node_footprint_v6"

    tangential_stiffness = 0.25 * float(case.block_patch_stiffness)
    tangential_damping = 0.25 * float(case.block_patch_damping)
    step_dt = float(dt) if dt is not None else float(fem.stable_dt(safety=case.safety))
    step_dt = min(
        step_dt,
        _recommended_pair_dt(case.impactor_mass_kg, case.block_mass_kg,
                             case.impactor_block_stiffness, case.safety),
        _recommended_pair_dt(case.block_mass_kg, patch_mass,
                             case.block_patch_stiffness + tangential_stiffness,
                             case.safety),
        _recommended_weighted_node_dt(
            masses[contact_nodes],
            case.block_patch_stiffness + tangential_stiffness,
            contact_weights,
            case.safety),
    )
    r_norm2 = np.einsum("ij,ij->i", r_contact, r_contact)
    k_rot = (case.block_patch_stiffness + tangential_stiffness) * float(
        np.sum(contact_weights * r_norm2))
    if k_rot > 0.0:
        step_dt = min(
            step_dt,
            float(case.safety) * math.sqrt(float(np.min(block_inertia)) / k_rot),
        )
    if target is not None:
        step_dt = min(step_dt, _recommended_contact_dt(masses, target, case.safety))
    if step_dt <= 0.0 or not np.isfinite(step_dt):
        raise ValueError("dt must be positive and finite")
    n_steps = int(steps) if steps is not None else int(math.ceil(case.duration_s / step_dt))
    if n_steps < 1:
        raise ValueError("steps must be >= 1")

    region_observer = _RegionPeakObserver(fem, region_nodes, initial_positions)
    element_group_observer = _ElementGroupPeakObserver(fem, element_groups)

    q_impactor = 0.0
    v_impactor = case.impact_speed()
    x_block = np.zeros(3, dtype=np.float64)
    v_block = np.zeros(3, dtype=np.float64)
    theta_block = np.zeros(3, dtype=np.float64)
    omega_block = np.zeros(3, dtype=np.float64)
    g_along = float(gravity @ direction)
    sphere_base_center = block_top_initial - direction * float(case.impactor_radius_m)
    axes = np.vstack([footprint_axis1, footprint_axis2, direction])

    def _rotated_offset(offset, theta):
        return offset + np.cross(theta, offset)

    def _axis_vector(local_values):
        return (
            float(local_values[0]) * footprint_axis1
            + float(local_values[1]) * footprint_axis2
            + float(local_values[2]) * direction
        )

    def contact_state(pos, vel, x_b, v_b, theta, omega):
        block_offsets = np.cross(theta[None, :], r_contact)
        block_point_disp = x_b[None, :] + block_offsets
        block_point_vel = v_b[None, :] + np.cross(omega[None, :], r_contact)
        gap = (
            initial_positions[contact_nodes] + block_point_disp
            - pos[contact_nodes]
        )
        rel_vel = block_point_vel - vel[contact_nodes]
        normal_gap = gap @ direction
        normal_rel = rel_vel @ direction
        comp = np.maximum(normal_gap, 0.0)
        active = comp > 0.0
        normal_force = case.block_patch_stiffness * contact_weights * comp
        active_damping = active & (normal_rel > 0.0)
        normal_force[active_damping] += (
            case.block_patch_damping * contact_weights[active_damping]
            * normal_rel[active_damping]
        )
        normal_force = np.maximum(normal_force, 0.0)
        tangential_gap = gap - normal_gap[:, None] * direction[None, :]
        tangential_rel = rel_vel - normal_rel[:, None] * direction[None, :]
        tangential_force = np.zeros_like(tangential_gap)
        tangential_force[active] = (
            tangential_stiffness * contact_weights[active, None]
            * tangential_gap[active]
            + tangential_damping * contact_weights[active, None]
            * tangential_rel[active]
        )
        nodal_force = (
            normal_force[:, None] * direction[None, :] + tangential_force
        )
        block_contact_force = -np.sum(nodal_force, axis=0)
        block_contact_torque = np.sum(np.cross(r_contact, -nodal_force), axis=0)
        normal_total = float(np.sum(normal_force))
        tangential_total = float(np.linalg.norm(np.sum(tangential_force, axis=0)))
        resultant_total = float(np.linalg.norm(np.sum(nodal_force, axis=0)))
        normal_spring = 0.5 * case.block_patch_stiffness * float(
            np.sum(contact_weights * comp * comp))
        tangential_spring = 0.5 * tangential_stiffness * float(
            np.sum(contact_weights[active] * np.einsum(
                "ij,ij->i", tangential_gap[active], tangential_gap[active])))
        pressure_area_available = bool(contact_area_total > 0.0)
        if pressure_area_available:
            active_area_nodes = active & (contact_areas > 0.0)
            active_area = float(np.sum(contact_areas[active_area_nodes]))
            if active_area > 0.0:
                nodal_pressure = normal_force[active_area_nodes] / contact_areas[
                    active_area_nodes]
                max_pressure = float(np.max(nodal_pressure))
                mean_pressure = normal_total / active_area
            else:
                max_pressure = 0.0
                mean_pressure = 0.0
        else:
            active_area = 0.0
            max_pressure = 0.0
            mean_pressure = 0.0
        return {
            "nodal_force": nodal_force,
            "block_force": block_contact_force,
            "block_torque": block_contact_torque,
            "normal_total": normal_total,
            "tangential_total": tangential_total,
            "resultant_total": resultant_total,
            "weighted_compression": float(np.sum(contact_weights * comp)),
            "max_compression": float(np.max(comp)) if comp.size else 0.0,
            "active_nodes": int(np.count_nonzero(active)),
            "active_area": active_area,
            "mean_pressure": mean_pressure,
            "max_pressure": max_pressure,
            "normal_spring": normal_spring,
            "tangential_spring": tangential_spring,
            "spring_energy": normal_spring + tangential_spring,
        }

    def energy_sample(pos, x_b, v_b, theta, omega, q_i, v_i, ib_p, contact_spring):
        impactor_ke = 0.5 * case.impactor_mass_kg * v_i * v_i
        block_ke = 0.5 * case.block_mass_kg * float(v_b @ v_b)
        omega_local = axes @ omega
        block_rot_ke = 0.5 * float(np.sum(block_inertia * omega_local * omega_local))
        ib_spring = 0.5 * case.impactor_block_stiffness * ib_p * ib_p
        rigid_gravity = (
            -case.impactor_mass_kg * g_along * q_i
            -case.block_mass_kg * float(gravity @ x_b)
        )
        fem_gravity = -float(np.sum(masses * ((pos - initial_positions) @ gravity)))
        rigid_ke = impactor_ke + block_ke + block_rot_ke
        gravity_pe = rigid_gravity + fem_gravity
        total = (
            float(fem.kinetic_energy()) + float(fem.strain_energy())
            + rigid_ke + ib_spring + contact_spring + gravity_pe
        )
        return {
            "impactor_kinetic": impactor_ke,
            "block_kinetic": block_ke,
            "block_rotational_kinetic": block_rot_ke,
            "rigid_kinetic": rigid_ke,
            "impactor_block_spring": ib_spring,
            "block_patch_spring": contact_spring,
            "contact_spring": ib_spring + contact_spring,
            "rigid_gravity_potential": rigid_gravity,
            "fem_gravity_potential": fem_gravity,
            "gravity_potential": gravity_pe,
            "total_tracked": total,
        }

    prev_v = fem.velocities().astype(np.float64)
    hist_t: list[float] = []
    hist_ib_force: list[float] = []
    hist_bp_force: list[float] = []
    hist_bp_normal_force: list[float] = []
    hist_bp_tangential_force: list[float] = []
    hist_support_force: list[float] = []
    hist_support_pen: list[float] = []
    hist_ib_pen: list[float] = []
    hist_bp_comp: list[float] = []
    hist_bp_max_comp: list[float] = []
    hist_bp_active: list[int] = []
    hist_bp_active_area: list[float] = []
    hist_bp_mean_pressure: list[float] = []
    hist_bp_max_pressure: list[float] = []
    hist_q_imp: list[float] = []
    hist_v_imp: list[float] = []
    hist_x_block: list[np.ndarray] = []
    hist_v_block: list[np.ndarray] = []
    hist_theta: list[np.ndarray] = []
    hist_omega: list[np.ndarray] = []
    hist_contact_force_vec: list[np.ndarray] = []
    hist_contact_torque: list[np.ndarray] = []
    hist_sphere_center: list[np.ndarray] = []
    hist_sphere_contact_point: list[np.ndarray] = []
    hist_block_top_contact_point: list[np.ndarray] = []
    hist_block_bottom_center: list[np.ndarray] = []
    hist_block_com: list[np.ndarray] = []
    hist_vm: list[float] = []
    hist_ke: list[float] = []
    hist_se: list[float] = []
    hist_acc: list[float] = []
    hist_imp_ke: list[float] = []
    hist_block_ke: list[float] = []
    hist_block_rot_ke: list[float] = []
    hist_rigid_ke: list[float] = []
    hist_ib_spring: list[float] = []
    hist_bp_spring: list[float] = []
    hist_bp_normal_spring: list[float] = []
    hist_bp_tangential_spring: list[float] = []
    hist_contact_spring: list[float] = []
    hist_rigid_gravity: list[float] = []
    hist_fem_gravity: list[float] = []
    hist_gravity_pe: list[float] = []
    hist_total_energy: list[float] = []

    peak_contact = 0.0
    peak_vm = 0.0
    peak_acc = 0.0
    max_penetration = 0.0

    def sample_state(t, pos, vel, ib_pen, ib_force, bp, support_force, contact):
        nonlocal peak_contact, peak_vm, peak_acc, max_penetration
        elem_stress = fem.element_stresses().astype(np.float64)
        elem_vm = von_mises_stress(elem_stress).astype(np.float64)
        vm = float(np.max(elem_vm))
        region_observer.update(pos, vel, elem_vm)
        element_group_observer.update(elem_stress, elem_vm)
        acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
        peak_contact = max(peak_contact, ib_force, bp["resultant_total"], support_force)
        peak_vm = max(peak_vm, vm)
        peak_acc = max(peak_acc, acc)
        if contact is not None:
            max_penetration = max(max_penetration, contact.max_penetration)
        hist_t.append(t)
        hist_ib_force.append(ib_force)
        hist_bp_force.append(bp["resultant_total"])
        hist_bp_normal_force.append(bp["normal_total"])
        hist_bp_tangential_force.append(bp["tangential_total"])
        hist_support_force.append(support_force)
        hist_support_pen.append(contact.max_penetration if contact is not None else 0.0)
        hist_ib_pen.append(ib_pen)
        hist_bp_comp.append(bp["weighted_compression"])
        hist_bp_max_comp.append(bp["max_compression"])
        hist_bp_active.append(bp["active_nodes"])
        hist_bp_active_area.append(bp["active_area"])
        hist_bp_mean_pressure.append(bp["mean_pressure"])
        hist_bp_max_pressure.append(bp["max_pressure"])
        hist_q_imp.append(q_impactor)
        hist_v_imp.append(v_impactor)
        hist_x_block.append(x_block.copy())
        hist_v_block.append(v_block.copy())
        hist_theta.append(theta_block.copy())
        hist_omega.append(omega_block.copy())
        hist_contact_force_vec.append((-bp["block_force"]).copy())
        hist_contact_torque.append(bp["block_torque"].copy())
        sphere_center = sphere_base_center + q_impactor * direction
        top_point = block_top_initial + x_block + _rotated_offset(
            r_top_center, theta_block) - r_top_center
        bottom_center = footprint_center + x_block + _rotated_offset(
            r_bottom_center, theta_block) - r_bottom_center
        hist_sphere_center.append(sphere_center)
        hist_sphere_contact_point.append(
            sphere_center + direction * float(case.impactor_radius_m))
        hist_block_top_contact_point.append(top_point)
        hist_block_bottom_center.append(bottom_center)
        hist_block_com.append(block_com_initial + x_block)
        hist_vm.append(vm)
        hist_ke.append(float(fem.kinetic_energy()))
        hist_se.append(float(fem.strain_energy()))
        hist_acc.append(acc)
        e = energy_sample(pos, x_block, v_block, theta_block, omega_block,
                          q_impactor, v_impactor, ib_pen, bp["spring_energy"])
        hist_imp_ke.append(e["impactor_kinetic"])
        hist_block_ke.append(e["block_kinetic"])
        hist_block_rot_ke.append(e["block_rotational_kinetic"])
        hist_rigid_ke.append(e["rigid_kinetic"])
        hist_ib_spring.append(e["impactor_block_spring"])
        hist_bp_spring.append(e["block_patch_spring"])
        hist_bp_normal_spring.append(bp["normal_spring"])
        hist_bp_tangential_spring.append(bp["tangential_spring"])
        hist_contact_spring.append(e["contact_spring"])
        hist_rigid_gravity.append(e["rigid_gravity_potential"])
        hist_fem_gravity.append(e["fem_gravity_potential"])
        hist_gravity_pe.append(e["gravity_potential"])
        hist_total_energy.append(e["total_tracked"])

    for s in range(n_steps):
        t = s * step_dt
        pos = fem.positions().astype(np.float64)
        vel = fem.velocities().astype(np.float64)
        block_top_normal = float((x_block + np.cross(theta_block, r_top_center)) @ direction)
        block_top_velocity = float((v_block + np.cross(omega_block, r_top_center)) @ direction)
        ib_pen = max(q_impactor - block_top_normal, 0.0)
        ib_rel = v_impactor - block_top_velocity
        ib_force = case.impactor_block_stiffness * ib_pen
        if ib_pen > 0.0 and ib_rel > 0.0:
            ib_force += case.impactor_block_damping * ib_rel
        ib_force = max(float(ib_force), 0.0)
        bp = contact_state(pos, vel, x_block, v_block, theta_block, omega_block)

        f_ext = (masses[:, None] * gravity[None, :]).astype(np.float32)
        f_ext[contact_nodes] += bp["nodal_force"].astype(np.float32)
        if target is not None:
            contact = rigid_plane_contact(pos, vel, target)
            f_ext += contact.forces.astype(np.float32)
            support_force = float(np.linalg.norm(contact.total_force))
        else:
            contact = None
            support_force = 0.0

        if s % case.record_interval == 0:
            sample_state(t, pos, vel, ib_pen, ib_force, bp, support_force, contact)

        prev_v = vel
        fem.step(step_dt, f_ext=f_ext)
        block_force = case.block_mass_kg * gravity + ib_force * direction + bp["block_force"]
        a_block = block_force / case.block_mass_kg
        torque_local = axes @ bp["block_torque"]
        alpha_block = _axis_vector(torque_local / block_inertia)
        a_impactor = g_along - ib_force / case.impactor_mass_kg
        v_impactor += a_impactor * step_dt
        q_impactor += v_impactor * step_dt
        v_block += a_block * step_dt
        x_block += v_block * step_dt
        omega_block += alpha_block * step_dt
        theta_block += omega_block * step_dt

    vel = fem.velocities().astype(np.float64)
    pos = fem.positions().astype(np.float64)
    block_top_normal = float((x_block + np.cross(theta_block, r_top_center)) @ direction)
    block_top_velocity = float((v_block + np.cross(omega_block, r_top_center)) @ direction)
    ib_pen = max(q_impactor - block_top_normal, 0.0)
    ib_rel = v_impactor - block_top_velocity
    ib_force = case.impactor_block_stiffness * ib_pen
    if ib_pen > 0.0 and ib_rel > 0.0:
        ib_force += case.impactor_block_damping * ib_rel
    ib_force = max(float(ib_force), 0.0)
    bp = contact_state(pos, vel, x_block, v_block, theta_block, omega_block)
    if target is not None:
        contact = rigid_plane_contact(pos, vel, target)
        support_force = float(np.linalg.norm(contact.total_force))
    else:
        contact = None
        support_force = 0.0
    sample_state(n_steps * step_dt, pos, vel, ib_pen, ib_force, bp,
                 support_force, contact)

    theta_arr = np.asarray(hist_theta, dtype=np.float64)
    omega_arr = np.asarray(hist_omega, dtype=np.float64)
    translation_arr = np.asarray(hist_x_block, dtype=np.float64)
    velocity_arr = np.asarray(hist_v_block, dtype=np.float64)
    histories = {
        "time": np.asarray(hist_t, dtype=np.float64),
        "impactor_contact_model": (
            "spherical_impactor_top_face_contact_v6"
            if spherical_impactor else "scalar_impactor_top_face_contact_v6"
        ),
        "sphere_block_contact_enabled": bool(spherical_impactor),
        "impactor_radius_m": float(case.impactor_radius_m),
        "sphere_block_contact_normal": direction.astype(np.float64),
        "impactor_block_force": np.asarray(hist_ib_force, dtype=np.float64),
        "sphere_block_force": np.asarray(hist_ib_force, dtype=np.float64),
        "block_patch_force": np.asarray(hist_bp_force, dtype=np.float64),
        "block_patch_normal_force": np.asarray(hist_bp_normal_force, dtype=np.float64),
        "block_patch_tangential_force": np.asarray(hist_bp_tangential_force, dtype=np.float64),
        "support_contact_force": np.asarray(hist_support_force, dtype=np.float64),
        "penetration": np.asarray(hist_support_pen, dtype=np.float64),
        "impactor_block_penetration": np.asarray(hist_ib_pen, dtype=np.float64),
        "sphere_block_penetration": np.asarray(hist_ib_pen, dtype=np.float64),
        "block_patch_compression": np.asarray(hist_bp_comp, dtype=np.float64),
        "block_patch_max_compression": np.asarray(hist_bp_max_comp, dtype=np.float64),
        "block_patch_active_nodes": np.asarray(hist_bp_active, dtype=np.int32),
        "block_patch_pressure_available": bool(contact_area_total > 0.0),
        "block_patch_active_contact_area_m2": np.asarray(
            hist_bp_active_area, dtype=np.float64),
        "block_patch_mean_pressure_Pa": np.asarray(
            hist_bp_mean_pressure, dtype=np.float64),
        "block_patch_max_pressure_Pa": np.asarray(
            hist_bp_max_pressure, dtype=np.float64),
        "block_patch_contact_node_ids": contact_nodes.astype(np.int64),
        "block_patch_contact_weights": contact_weights.astype(np.float64),
        "block_patch_contact_areas_m2": contact_areas.astype(np.float64),
        "block_patch_contact_area_total_m2": float(contact_area_total),
        "block_patch_contact_weighting": contact_weighting,
        "block_patch_contact_model": (
            "six_dof_sphere_block_surface_area_contact_v6"
            if spherical_impactor and surface_area_weights
            else "six_dof_block_surface_area_contact_v6"
            if surface_area_weights
            else "six_dof_block_spatial_contact_v6"
        ),
        "impactor_displacement": np.asarray(hist_q_imp, dtype=np.float64),
        "block_displacement": translation_arr @ direction,
        "block_translation": translation_arr,
        "block_velocity": velocity_arr @ direction,
        "block_velocity_vector": velocity_arr,
        "block_rotation_axis1_rad": theta_arr @ footprint_axis1,
        "block_rotation_axis2_rad": theta_arr @ footprint_axis2,
        "block_rotation_axis3_rad": theta_arr @ direction,
        "block_rotation_vector_rad": theta_arr,
        "impactor_velocity": np.asarray(hist_v_imp, dtype=np.float64),
        "block_angular_velocity_axis1_radps": omega_arr @ footprint_axis1,
        "block_angular_velocity_axis2_radps": omega_arr @ footprint_axis2,
        "block_angular_velocity_axis3_radps": omega_arr @ direction,
        "block_angular_velocity_vector_radps": omega_arr,
        "block_patch_force_vector": np.asarray(hist_contact_force_vec, dtype=np.float64),
        "block_patch_torque_vector_Nm": np.asarray(hist_contact_torque, dtype=np.float64),
        "block_patch_torque_axis1_Nm": np.asarray(hist_contact_torque, dtype=np.float64) @ footprint_axis1,
        "block_patch_torque_axis2_Nm": np.asarray(hist_contact_torque, dtype=np.float64) @ footprint_axis2,
        "block_patch_torque_axis3_Nm": np.asarray(hist_contact_torque, dtype=np.float64) @ direction,
        "block_footprint_axis1": footprint_axis1.astype(np.float64),
        "block_footprint_axis2": footprint_axis2.astype(np.float64),
        "block_rotation_enabled": True,
        "block_six_dof_enabled": True,
        "block_tangential_penalty_enabled": True,
        "block_tangential_stiffness_Npm": float(tangential_stiffness),
        "block_tangential_damping_NsPm": float(tangential_damping),
        "block_rotational_inertia_axis1_kgm2": float(block_inertia[0]),
        "block_rotational_inertia_axis2_kgm2": float(block_inertia[1]),
        "block_rotational_inertia_axis3_kgm2": float(block_inertia[2]),
        "max_von_mises": np.asarray(hist_vm, dtype=np.float64),
        "kinetic_energy": np.asarray(hist_ke, dtype=np.float64),
        "strain_energy": np.asarray(hist_se, dtype=np.float64),
        "peak_acceleration": np.asarray(hist_acc, dtype=np.float64),
        "impactor_kinetic_energy": np.asarray(hist_imp_ke, dtype=np.float64),
        "block_kinetic_energy": np.asarray(hist_block_ke, dtype=np.float64),
        "block_rotational_kinetic_energy": np.asarray(hist_block_rot_ke, dtype=np.float64),
        "rigid_kinetic_energy": np.asarray(hist_rigid_ke, dtype=np.float64),
        "impactor_block_spring_energy": np.asarray(hist_ib_spring, dtype=np.float64),
        "block_patch_spring_energy": np.asarray(hist_bp_spring, dtype=np.float64),
        "block_patch_normal_spring_energy": np.asarray(
            hist_bp_normal_spring, dtype=np.float64),
        "block_patch_tangential_spring_energy": np.asarray(
            hist_bp_tangential_spring, dtype=np.float64),
        "contact_spring_energy": np.asarray(hist_contact_spring, dtype=np.float64),
        "rigid_gravity_potential_energy": np.asarray(hist_rigid_gravity, dtype=np.float64),
        "fem_gravity_potential_energy": np.asarray(hist_fem_gravity, dtype=np.float64),
        "gravity_potential_energy": np.asarray(hist_gravity_pe, dtype=np.float64),
        "total_tracked_energy": np.asarray(hist_total_energy, dtype=np.float64),
        "sphere_center_position": np.asarray(hist_sphere_center, dtype=np.float64),
        "sphere_block_contact_point": np.asarray(hist_sphere_contact_point, dtype=np.float64),
        "block_top_contact_point": np.asarray(hist_block_top_contact_point, dtype=np.float64),
        "block_bottom_center_position": np.asarray(hist_block_bottom_center, dtype=np.float64),
        "block_center_of_mass_position": np.asarray(hist_block_com, dtype=np.float64),
    }
    if region_observer.response():
        histories["region_response_peak"] = region_observer.response()
    if element_group_observer.response():
        histories["element_group_response_peak"] = element_group_observer.response()
    return DropStudyResult(
        case_name=case.name,
        dt=step_dt,
        steps=n_steps,
        peak_contact_force=peak_contact,
        max_penetration=max_penetration,
        peak_acceleration=peak_acc,
        peak_von_mises=peak_vm,
        final_kinetic_energy=float(fem.kinetic_energy()),
        final_strain_energy=float(fem.strain_energy()),
        histories=histories,
    )


def run_weight_drop_contact(fem, case: WeightDropContactCase,
                            load_nodes: Iterable[int], *,
                            target: RigidPlaneTarget | None = None,
                            region_nodes: dict[str, Iterable[int]] | None = None,
                            element_groups: dict[str, Iterable[int]] | None = None,
                            spatial_footprint: bool = False,
                            block_rotation: bool = False,
                            surface_area_weights: bool = False,
                            spherical_impactor: bool = False,
                            block_six_dof: bool = False,
                            dt: float | None = None,
                            steps: int | None = None) -> DropStudyResult:
    """Run a minimal H1-12 rigid impactor/block/patch contact model.

    ``load_nodes`` is the hard-block footprint mapped to the UUT mesh.  By
    default, the v1 block-to-UUT force is distributed uniformly across
    ``load_nodes``.  With ``spatial_footprint=True``, the solver selects nodes
    under the rectangular hard-block footprint and distributes contact force
    from each node's local compression.  With ``block_rotation=True``, the block
    also has two small-angle tilt DOFs about the footprint axes.  With
    ``surface_area_weights=True``, contact-node force weights are estimated from
    adjacent boundary Tet4 face tributary areas, with a uniform fallback when
    the surface patch cannot be recovered.  With ``spherical_impactor=True``,
    the impactor/block pair is reported as a spherical steel-ball point contact
    at the hard-block center; the scalar contact mechanics are unchanged for
    v5, but the geometric contact state is explicit.  With
    ``block_six_dof=True``, the hard block is advanced by the v6 six-DOF finite
    bottom-face contact path.  Optional support-plane contact acts on all FEM
    nodes.
    """

    if block_six_dof:
        return _run_weight_drop_contact_six_dof(
            fem,
            case,
            load_nodes,
            target=target,
            region_nodes=region_nodes,
            element_groups=element_groups,
            spatial_footprint=spatial_footprint,
            surface_area_weights=surface_area_weights,
            spherical_impactor=spherical_impactor,
            dt=dt,
            steps=steps,
        )

    nodes = np.asarray(list(load_nodes), dtype=np.int64)
    if nodes.size == 0:
        raise ValueError("load_nodes must not be empty")
    if nodes.min() < 0 or nodes.max() >= fem.n_node:
        raise ValueError("load node index out of range")

    direction = _unit(case.direction, name="direction")
    if block_rotation and not spatial_footprint:
        raise ValueError("block_rotation requires spatial_footprint=True")
    if surface_area_weights and not spatial_footprint:
        raise ValueError("surface_area_weights requires spatial_footprint=True")
    gravity = _vec3(case.gravity, name="gravity")
    masses = fem.m_node.numpy().astype(np.float64)
    initial_positions = fem.positions().astype(np.float64)
    footprint_axis1, footprint_axis2 = _footprint_axes(initial_positions[nodes],
                                                       direction)
    footprint_center = np.mean(initial_positions[nodes], axis=0)
    if spatial_footprint:
        contact_nodes = _block_footprint_nodes(
            initial_positions, nodes, direction, case.block_size_m)
        if surface_area_weights:
            contact_model = (
                "surface_area_rotation_v4"
                if block_rotation else "surface_area_footprint_v4"
            )
            if spherical_impactor:
                contact_model = (
                    "sphere_block_surface_area_rotation_v5"
                    if block_rotation else "sphere_block_surface_area_footprint_v5"
                )
        else:
            contact_model = (
                "spatial_footprint_rotation_v3"
                if block_rotation else "spatial_footprint_v2"
            )
            if spherical_impactor:
                contact_model = (
                    "sphere_block_spatial_rotation_v5"
                    if block_rotation else "sphere_block_spatial_footprint_v5"
                )
    else:
        contact_nodes = nodes
        contact_model = "uniform_patch_v1"
    rel_contact = initial_positions[contact_nodes] - footprint_center
    contact_u = rel_contact @ footprint_axis1
    contact_v = rel_contact @ footprint_axis2

    patch_mass = float(np.sum(masses[contact_nodes]))
    if patch_mass <= 0.0:
        raise ValueError("contact nodes must have positive total mass")
    contact_weights = np.full(contact_nodes.size, 1.0 / contact_nodes.size,
                              dtype=np.float64)
    contact_areas = np.zeros(contact_nodes.size, dtype=np.float64)
    contact_area_total = 0.0
    if surface_area_weights:
        conn = fem.conn.numpy().astype(np.int64).reshape(fem.n_elem, 4)
        tributary_areas = _surface_tributary_contact_areas(
            initial_positions,
            conn,
            contact_nodes,
            direction,
            footprint_axis1,
            footprint_axis2,
            footprint_center,
            case.block_size_m,
        )
        if tributary_areas is not None:
            contact_areas = tributary_areas.astype(np.float64)
            contact_area_total = float(np.sum(contact_areas))
            contact_weights = contact_areas / contact_area_total
            contact_weighting = (
                "surface_tributary_area_v5"
                if spherical_impactor else "surface_tributary_area_v4"
            )
        else:
            contact_weighting = (
                "uniform_node_area_fallback_v5"
                if spherical_impactor else "uniform_node_area_fallback_v4"
            )
    else:
        contact_weighting = (
            "uniform_node_footprint_v2"
            if spatial_footprint else "uniform_node_patch_v1"
        )

    step_dt = float(dt) if dt is not None else float(fem.stable_dt(safety=case.safety))
    step_dt = min(
        step_dt,
        _recommended_pair_dt(case.impactor_mass_kg, case.block_mass_kg,
                             case.impactor_block_stiffness, case.safety),
        _recommended_pair_dt(case.block_mass_kg, patch_mass,
                             case.block_patch_stiffness, case.safety),
        _recommended_weighted_node_dt(
            masses[contact_nodes], case.block_patch_stiffness,
            contact_weights, case.safety),
    )
    if target is not None:
        step_dt = min(step_dt, _recommended_contact_dt(masses, target, case.safety))
    block_inertia = np.asarray(_block_rotational_inertia(case), dtype=np.float64)
    if block_rotation:
        k_rot1 = case.block_patch_stiffness * float(
            np.sum(contact_weights * contact_v * contact_v))
        k_rot2 = case.block_patch_stiffness * float(
            np.sum(contact_weights * contact_u * contact_u))
        if k_rot1 > 0.0:
            step_dt = min(step_dt, float(case.safety) * math.sqrt(block_inertia[0] / k_rot1))
        if k_rot2 > 0.0:
            step_dt = min(step_dt, float(case.safety) * math.sqrt(block_inertia[1] / k_rot2))
    if step_dt <= 0.0 or not np.isfinite(step_dt):
        raise ValueError("dt must be positive and finite")
    n_steps = int(steps) if steps is not None else int(math.ceil(case.duration_s / step_dt))
    if n_steps < 1:
        raise ValueError("steps must be >= 1")

    region_observer = _RegionPeakObserver(fem, region_nodes, initial_positions)
    element_group_observer = _ElementGroupPeakObserver(fem, element_groups)

    initial_patch_pos = initial_positions[contact_nodes].astype(np.float64)
    q_impactor = 0.0
    q_block = 0.0
    theta_block = np.zeros(2, dtype=np.float64)
    v_impactor = case.impact_speed()
    v_block = 0.0
    omega_block = np.zeros(2, dtype=np.float64)
    g_along = float(gravity @ direction)
    sphere_base_center = footprint_center - direction * float(case.impactor_radius_m)

    def sphere_center(q_i):
        return sphere_base_center + float(q_i) * direction

    def block_center_contact_point(q_b):
        return footprint_center + float(q_b) * direction

    def energy_sample(pos, q_i, q_b, v_i, v_b, omega, ib_p, bp_spring):
        impactor_ke = 0.5 * case.impactor_mass_kg * v_i * v_i
        block_ke = 0.5 * case.block_mass_kg * v_b * v_b
        block_rot_ke = 0.5 * float(np.sum(block_inertia * omega * omega))
        ib_spring = 0.5 * case.impactor_block_stiffness * ib_p * ib_p
        rigid_gravity = (
            -case.impactor_mass_kg * g_along * q_i
            -case.block_mass_kg * g_along * q_b
        )
        fem_gravity = -float(np.sum(masses * ((pos - initial_positions) @ gravity)))
        rigid_ke = impactor_ke + block_ke + block_rot_ke
        contact_spring = ib_spring + bp_spring
        gravity_pe = rigid_gravity + fem_gravity
        fem_ke = float(fem.kinetic_energy())
        fem_se = float(fem.strain_energy())
        total = fem_ke + fem_se + rigid_ke + contact_spring + gravity_pe
        return {
            "impactor_kinetic": impactor_ke,
            "block_kinetic": block_ke,
            "block_rotational_kinetic": block_rot_ke,
            "rigid_kinetic": rigid_ke,
            "impactor_block_spring": ib_spring,
            "block_patch_spring": bp_spring,
            "contact_spring": contact_spring,
            "rigid_gravity_potential": rigid_gravity,
            "fem_gravity_potential": fem_gravity,
            "gravity_potential": gravity_pe,
            "total_tracked": total,
        }

    prev_v = fem.velocities().astype(np.float64)
    hist_t: list[float] = []
    hist_ib_force: list[float] = []
    hist_bp_force: list[float] = []
    hist_support_force: list[float] = []
    hist_support_pen: list[float] = []
    hist_ib_pen: list[float] = []
    hist_bp_comp: list[float] = []
    hist_bp_max_comp: list[float] = []
    hist_bp_active: list[int] = []
    hist_q_imp: list[float] = []
    hist_q_block: list[float] = []
    hist_theta1: list[float] = []
    hist_theta2: list[float] = []
    hist_v_imp: list[float] = []
    hist_v_block: list[float] = []
    hist_omega1: list[float] = []
    hist_omega2: list[float] = []
    hist_vm: list[float] = []
    hist_ke: list[float] = []
    hist_se: list[float] = []
    hist_acc: list[float] = []
    hist_imp_ke: list[float] = []
    hist_block_ke: list[float] = []
    hist_block_rot_ke: list[float] = []
    hist_rigid_ke: list[float] = []
    hist_ib_spring: list[float] = []
    hist_bp_spring: list[float] = []
    hist_contact_spring: list[float] = []
    hist_rigid_gravity: list[float] = []
    hist_fem_gravity: list[float] = []
    hist_gravity_pe: list[float] = []
    hist_total_energy: list[float] = []
    hist_bp_torque1: list[float] = []
    hist_bp_torque2: list[float] = []
    hist_sphere_center: list[np.ndarray] = []
    hist_sphere_contact_point: list[np.ndarray] = []
    hist_block_contact_point: list[np.ndarray] = []

    peak_contact = 0.0
    peak_vm = 0.0
    peak_acc = 0.0
    max_penetration = 0.0

    def block_patch_contact(pos, vel, q_b, v_b, theta, omega):
        if not spatial_footprint:
            patch_disp = float(np.mean((pos[contact_nodes] - initial_patch_pos) @ direction))
            patch_vel = float(np.mean(vel[contact_nodes] @ direction))
            comp = max(q_b - patch_disp, 0.0)
            rel = v_b - patch_vel
            total_force = case.block_patch_stiffness * comp
            if comp > 0.0 and rel > 0.0:
                total_force += case.block_patch_damping * rel
            total_force = max(float(total_force), 0.0)
            nodal_force = np.full(contact_nodes.size, total_force / contact_nodes.size,
                                  dtype=np.float64)
            return {
                "nodal_force": nodal_force,
                "total_force": total_force,
                "weighted_compression": float(comp),
                "max_compression": float(comp),
                "active_nodes": int(contact_nodes.size if comp > 0.0 else 0),
                "spring_energy": 0.5 * case.block_patch_stiffness * comp * comp,
                "torque": np.zeros(2, dtype=np.float64),
            }

        node_disp = (pos[contact_nodes] - initial_patch_pos) @ direction
        node_vel = vel[contact_nodes] @ direction
        if block_rotation:
            block_disp = q_b + theta[0] * contact_v - theta[1] * contact_u
            block_vel = v_b + omega[0] * contact_v - omega[1] * contact_u
        else:
            block_disp = q_b
            block_vel = v_b
        comp = np.maximum(block_disp - node_disp, 0.0)
        rel = block_vel - node_vel
        elastic = case.block_patch_stiffness * contact_weights * comp
        damping = np.zeros_like(elastic)
        active_damping = (comp > 0.0) & (rel > 0.0)
        damping[active_damping] = (
            case.block_patch_damping * contact_weights[active_damping]
            * rel[active_damping]
        )
        nodal_force = np.maximum(elastic + damping, 0.0)
        total_force = float(np.sum(nodal_force))
        weighted_comp = float(np.sum(contact_weights * comp))
        max_comp = float(np.max(comp)) if comp.size else 0.0
        active_nodes = int(np.count_nonzero(comp > 0.0))
        spring = 0.5 * case.block_patch_stiffness * float(
            np.sum(contact_weights * comp * comp))
        # Signs follow the small-angle displacement convention above:
        # block_disp = q + theta_u * v - theta_v * u.  The reported torques are
        # generalized forces conjugate to those two coordinates.
        torque = np.array([
            -float(np.sum(nodal_force * contact_v)),
            float(np.sum(nodal_force * contact_u)),
        ], dtype=np.float64)
        return {
            "nodal_force": nodal_force,
            "total_force": total_force,
            "weighted_compression": weighted_comp,
            "max_compression": max_comp,
            "active_nodes": active_nodes,
            "spring_energy": spring,
            "torque": torque,
        }

    for s in range(n_steps):
        t = s * step_dt
        pos = fem.positions().astype(np.float64)
        vel = fem.velocities().astype(np.float64)

        ib_pen = max(q_impactor - q_block, 0.0)
        ib_rel = v_impactor - v_block
        ib_force = case.impactor_block_stiffness * ib_pen
        if ib_pen > 0.0 and ib_rel > 0.0:
            ib_force += case.impactor_block_damping * ib_rel
        ib_force = max(float(ib_force), 0.0)

        bp = block_patch_contact(pos, vel, q_block, v_block,
                                 theta_block, omega_block)
        bp_force = bp["total_force"]
        bp_comp = bp["weighted_compression"]
        bp_max_comp = bp["max_compression"]
        bp_active = bp["active_nodes"]

        f_ext = (masses[:, None] * gravity[None, :]).astype(np.float32)
        f_ext[contact_nodes] += (
            bp["nodal_force"][:, None] * direction[None, :]).astype(np.float32)

        if target is not None:
            contact = rigid_plane_contact(pos, vel, target)
            f_ext += contact.forces.astype(np.float32)
            support_force = float(np.linalg.norm(contact.total_force))
            max_penetration = max(max_penetration, contact.max_penetration)
        else:
            contact = None
            support_force = 0.0

        a_impactor = g_along - ib_force / case.impactor_mass_kg
        a_block = g_along + (ib_force - bp_force) / case.block_mass_kg
        alpha_block = (
            bp["torque"] / block_inertia
            if block_rotation else np.zeros(2, dtype=np.float64)
        )
        elem_stress = fem.element_stresses().astype(np.float64)
        elem_vm = von_mises_stress(elem_stress).astype(np.float64)
        vm = float(np.max(elem_vm))
        region_observer.update(pos, vel, elem_vm)
        element_group_observer.update(elem_stress, elem_vm)
        acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
        peak_contact = max(peak_contact, ib_force, bp_force, support_force)
        peak_vm = max(peak_vm, vm)
        peak_acc = max(peak_acc, acc)

        if s % case.record_interval == 0:
            hist_t.append(t)
            hist_ib_force.append(ib_force)
            hist_bp_force.append(bp_force)
            hist_support_force.append(support_force)
            hist_support_pen.append(contact.max_penetration if contact is not None else 0.0)
            hist_ib_pen.append(ib_pen)
            hist_bp_comp.append(bp_comp)
            hist_bp_max_comp.append(bp_max_comp)
            hist_bp_active.append(bp_active)
            hist_q_imp.append(q_impactor)
            hist_q_block.append(q_block)
            hist_theta1.append(theta_block[0])
            hist_theta2.append(theta_block[1])
            hist_v_imp.append(v_impactor)
            hist_v_block.append(v_block)
            hist_omega1.append(omega_block[0])
            hist_omega2.append(omega_block[1])
            hist_bp_torque1.append(bp["torque"][0])
            hist_bp_torque2.append(bp["torque"][1])
            if spherical_impactor:
                center = sphere_center(q_impactor)
                hist_sphere_center.append(center)
                hist_sphere_contact_point.append(
                    center + direction * float(case.impactor_radius_m))
                hist_block_contact_point.append(
                    block_center_contact_point(q_block))
            hist_vm.append(vm)
            hist_ke.append(float(fem.kinetic_energy()))
            hist_se.append(float(fem.strain_energy()))
            hist_acc.append(acc)
            e = energy_sample(pos, q_impactor, q_block, v_impactor,
                              v_block, omega_block, ib_pen, bp["spring_energy"])
            hist_imp_ke.append(e["impactor_kinetic"])
            hist_block_ke.append(e["block_kinetic"])
            hist_block_rot_ke.append(e["block_rotational_kinetic"])
            hist_rigid_ke.append(e["rigid_kinetic"])
            hist_ib_spring.append(e["impactor_block_spring"])
            hist_bp_spring.append(e["block_patch_spring"])
            hist_contact_spring.append(e["contact_spring"])
            hist_rigid_gravity.append(e["rigid_gravity_potential"])
            hist_fem_gravity.append(e["fem_gravity_potential"])
            hist_gravity_pe.append(e["gravity_potential"])
            hist_total_energy.append(e["total_tracked"])

        prev_v = vel
        fem.step(step_dt, f_ext=f_ext)
        v_impactor += a_impactor * step_dt
        v_block += a_block * step_dt
        omega_block += alpha_block * step_dt
        q_impactor += v_impactor * step_dt
        q_block += v_block * step_dt
        theta_block += omega_block * step_dt

    vel = fem.velocities().astype(np.float64)
    pos = fem.positions().astype(np.float64)
    ib_pen = max(q_impactor - q_block, 0.0)
    ib_rel = v_impactor - v_block
    ib_force = case.impactor_block_stiffness * ib_pen
    if ib_pen > 0.0 and ib_rel > 0.0:
        ib_force += case.impactor_block_damping * ib_rel
    ib_force = max(float(ib_force), 0.0)
    bp = block_patch_contact(pos, vel, q_block, v_block,
                             theta_block, omega_block)
    bp_force = bp["total_force"]
    bp_comp = bp["weighted_compression"]
    bp_max_comp = bp["max_compression"]
    bp_active = bp["active_nodes"]
    if target is not None:
        contact = rigid_plane_contact(pos, vel, target)
        support_force = float(np.linalg.norm(contact.total_force))
        max_penetration = max(max_penetration, contact.max_penetration)
    else:
        contact = None
        support_force = 0.0
    elem_stress = fem.element_stresses().astype(np.float64)
    elem_vm = von_mises_stress(elem_stress).astype(np.float64)
    vm = float(np.max(elem_vm))
    region_observer.update(pos, vel, elem_vm)
    element_group_observer.update(elem_stress, elem_vm)
    acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
    peak_contact = max(peak_contact, ib_force, bp_force, support_force)
    peak_vm = max(peak_vm, vm)
    peak_acc = max(peak_acc, acc)

    hist_t.append(n_steps * step_dt)
    hist_ib_force.append(ib_force)
    hist_bp_force.append(bp_force)
    hist_support_force.append(support_force)
    hist_support_pen.append(contact.max_penetration if contact is not None else 0.0)
    hist_ib_pen.append(ib_pen)
    hist_bp_comp.append(bp_comp)
    hist_bp_max_comp.append(bp_max_comp)
    hist_bp_active.append(bp_active)
    hist_q_imp.append(q_impactor)
    hist_q_block.append(q_block)
    hist_theta1.append(theta_block[0])
    hist_theta2.append(theta_block[1])
    hist_v_imp.append(v_impactor)
    hist_v_block.append(v_block)
    hist_omega1.append(omega_block[0])
    hist_omega2.append(omega_block[1])
    hist_vm.append(vm)
    hist_ke.append(float(fem.kinetic_energy()))
    hist_se.append(float(fem.strain_energy()))
    hist_acc.append(acc)
    hist_bp_torque1.append(bp["torque"][0])
    hist_bp_torque2.append(bp["torque"][1])
    if spherical_impactor:
        center = sphere_center(q_impactor)
        hist_sphere_center.append(center)
        hist_sphere_contact_point.append(
            center + direction * float(case.impactor_radius_m))
        hist_block_contact_point.append(block_center_contact_point(q_block))
    e = energy_sample(pos, q_impactor, q_block, v_impactor, v_block, omega_block,
                      ib_pen, bp["spring_energy"])
    hist_imp_ke.append(e["impactor_kinetic"])
    hist_block_ke.append(e["block_kinetic"])
    hist_block_rot_ke.append(e["block_rotational_kinetic"])
    hist_rigid_ke.append(e["rigid_kinetic"])
    hist_ib_spring.append(e["impactor_block_spring"])
    hist_bp_spring.append(e["block_patch_spring"])
    hist_contact_spring.append(e["contact_spring"])
    hist_rigid_gravity.append(e["rigid_gravity_potential"])
    hist_fem_gravity.append(e["fem_gravity_potential"])
    hist_gravity_pe.append(e["gravity_potential"])
    hist_total_energy.append(e["total_tracked"])

    histories = {
        "time": np.asarray(hist_t, dtype=np.float64),
        "impactor_contact_model": (
            "spherical_impactor_point_contact_v5"
            if spherical_impactor else "scalar_impactor_block_contact_v1"
        ),
        "sphere_block_contact_enabled": bool(spherical_impactor),
        "impactor_radius_m": float(case.impactor_radius_m),
        "sphere_block_contact_normal": direction.astype(np.float64),
        "impactor_block_force": np.asarray(hist_ib_force, dtype=np.float64),
        "sphere_block_force": np.asarray(hist_ib_force, dtype=np.float64),
        "block_patch_force": np.asarray(hist_bp_force, dtype=np.float64),
        "support_contact_force": np.asarray(hist_support_force, dtype=np.float64),
        "penetration": np.asarray(hist_support_pen, dtype=np.float64),
        "impactor_block_penetration": np.asarray(hist_ib_pen, dtype=np.float64),
        "sphere_block_penetration": np.asarray(hist_ib_pen, dtype=np.float64),
        "block_patch_compression": np.asarray(hist_bp_comp, dtype=np.float64),
        "block_patch_max_compression": np.asarray(hist_bp_max_comp, dtype=np.float64),
        "block_patch_active_nodes": np.asarray(hist_bp_active, dtype=np.int32),
        "block_patch_contact_node_ids": contact_nodes.astype(np.int64),
        "block_patch_contact_weights": contact_weights.astype(np.float64),
        "block_patch_contact_areas_m2": contact_areas.astype(np.float64),
        "block_patch_contact_area_total_m2": float(contact_area_total),
        "block_patch_contact_weighting": contact_weighting,
        "block_patch_contact_model": contact_model,
        "impactor_displacement": np.asarray(hist_q_imp, dtype=np.float64),
        "block_displacement": np.asarray(hist_q_block, dtype=np.float64),
        "block_rotation_axis1_rad": np.asarray(hist_theta1, dtype=np.float64),
        "block_rotation_axis2_rad": np.asarray(hist_theta2, dtype=np.float64),
        "impactor_velocity": np.asarray(hist_v_imp, dtype=np.float64),
        "block_velocity": np.asarray(hist_v_block, dtype=np.float64),
        "block_angular_velocity_axis1_radps": np.asarray(hist_omega1, dtype=np.float64),
        "block_angular_velocity_axis2_radps": np.asarray(hist_omega2, dtype=np.float64),
        "block_patch_torque_axis1_Nm": np.asarray(hist_bp_torque1, dtype=np.float64),
        "block_patch_torque_axis2_Nm": np.asarray(hist_bp_torque2, dtype=np.float64),
        "block_footprint_axis1": footprint_axis1.astype(np.float64),
        "block_footprint_axis2": footprint_axis2.astype(np.float64),
        "block_rotation_enabled": bool(block_rotation),
        "block_rotational_inertia_axis1_kgm2": float(block_inertia[0]),
        "block_rotational_inertia_axis2_kgm2": float(block_inertia[1]),
        "max_von_mises": np.asarray(hist_vm, dtype=np.float64),
        "kinetic_energy": np.asarray(hist_ke, dtype=np.float64),
        "strain_energy": np.asarray(hist_se, dtype=np.float64),
        "peak_acceleration": np.asarray(hist_acc, dtype=np.float64),
        "impactor_kinetic_energy": np.asarray(hist_imp_ke, dtype=np.float64),
        "block_kinetic_energy": np.asarray(hist_block_ke, dtype=np.float64),
        "block_rotational_kinetic_energy": np.asarray(hist_block_rot_ke, dtype=np.float64),
        "rigid_kinetic_energy": np.asarray(hist_rigid_ke, dtype=np.float64),
        "impactor_block_spring_energy": np.asarray(hist_ib_spring, dtype=np.float64),
        "block_patch_spring_energy": np.asarray(hist_bp_spring, dtype=np.float64),
        "contact_spring_energy": np.asarray(hist_contact_spring, dtype=np.float64),
        "rigid_gravity_potential_energy": np.asarray(hist_rigid_gravity, dtype=np.float64),
        "fem_gravity_potential_energy": np.asarray(hist_fem_gravity, dtype=np.float64),
        "gravity_potential_energy": np.asarray(hist_gravity_pe, dtype=np.float64),
        "total_tracked_energy": np.asarray(hist_total_energy, dtype=np.float64),
    }
    if spherical_impactor:
        histories["sphere_center_position"] = np.asarray(
            hist_sphere_center, dtype=np.float64)
        histories["sphere_block_contact_point"] = np.asarray(
            hist_sphere_contact_point, dtype=np.float64)
        histories["block_top_contact_point"] = np.asarray(
            hist_block_contact_point, dtype=np.float64)
    if region_observer.response():
        histories["region_response_peak"] = region_observer.response()
    if element_group_observer.response():
        histories["element_group_response_peak"] = element_group_observer.response()
    return DropStudyResult(
        case_name=case.name,
        dt=step_dt,
        steps=n_steps,
        peak_contact_force=peak_contact,
        max_penetration=max_penetration,
        peak_acceleration=peak_acc,
        peak_von_mises=peak_vm,
        final_kinetic_energy=float(fem.kinetic_energy()),
        final_strain_energy=float(fem.strain_energy()),
        histories=histories,
    )


def run_equivalent_weight_drop(fem, case: WeightDropEquivalentCase,
                               load_nodes: Iterable[int], *,
                               target: RigidPlaneTarget | None = None,
                               region_nodes: dict[str, Iterable[int]] | None = None,
                               element_groups: dict[str, Iterable[int]] | None = None,
                               dt: float | None = None,
                               steps: int | None = None) -> DropStudyResult:
    """Run the H1-12 v0 equivalent half-sine impact load.

    ``load_nodes`` represents the hard-block footprint or a named probe region.
    The total equivalent force is split equally across these nodes.
    """

    nodes = np.asarray(list(load_nodes), dtype=np.int64)
    if nodes.size == 0:
        raise ValueError("load_nodes must not be empty")
    if nodes.min() < 0 or nodes.max() >= fem.n_node:
        raise ValueError("load node index out of range")
    if case.duration_s <= 0.0:
        raise ValueError("case.duration_s must be positive")
    if case.record_interval < 1:
        raise ValueError("record_interval must be >= 1")

    direction = _unit(case.direction, name="direction")
    masses = fem.m_node.numpy().astype(np.float64)
    gravity = _vec3(case.gravity, name="gravity")
    step_dt = float(dt) if dt is not None else float(fem.stable_dt(safety=case.safety))
    if target is not None:
        step_dt = min(step_dt, _recommended_contact_dt(masses, target, case.safety))
    if step_dt <= 0.0 or not np.isfinite(step_dt):
        raise ValueError("dt must be positive and finite")
    n_steps = int(steps) if steps is not None else int(math.ceil(case.duration_s / step_dt))
    if n_steps < 1:
        raise ValueError("steps must be >= 1")

    initial_positions = fem.positions().astype(np.float64)
    region_observer = _RegionPeakObserver(fem, region_nodes, initial_positions)
    element_group_observer = _ElementGroupPeakObserver(fem, element_groups)
    prev_v = fem.velocities().astype(np.float64)
    hist_t: list[float] = []
    hist_force: list[float] = []
    hist_support_force: list[float] = []
    hist_pen: list[float] = []
    hist_vm: list[float] = []
    hist_ke: list[float] = []
    hist_se: list[float] = []
    hist_acc: list[float] = []

    peak_force = 0.0
    peak_support_force = 0.0
    max_penetration = 0.0
    peak_vm = 0.0
    peak_acc = 0.0
    f0 = case.peak_force()

    for s in range(n_steps):
        t = s * step_dt
        amp = 0.0
        if 0.0 <= t <= case.pulse_duration_s:
            amp = f0 * math.sin(math.pi * t / case.pulse_duration_s)
        f_ext = (masses[:, None] * gravity[None, :]).astype(np.float32)
        f_ext[nodes] += (amp / nodes.size) * direction
        vel = fem.velocities().astype(np.float64)
        if target is not None:
            contact = rigid_plane_contact(fem.positions(), vel, target)
            f_ext += contact.forces.astype(np.float32)
            support_force = float(np.linalg.norm(contact.total_force))
            peak_support_force = max(peak_support_force, support_force)
            max_penetration = max(max_penetration, contact.max_penetration)
        else:
            support_force = 0.0
            contact = None
        pos = fem.positions()
        elem_stress = fem.element_stresses().astype(np.float64)
        elem_vm = von_mises_stress(elem_stress).astype(np.float64)
        vm = float(np.max(elem_vm))
        region_observer.update(pos, vel, elem_vm)
        element_group_observer.update(elem_stress, elem_vm)
        acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
        peak_force = max(peak_force, abs(float(amp)))
        peak_vm = max(peak_vm, vm)
        peak_acc = max(peak_acc, acc)
        if s % case.record_interval == 0:
            hist_t.append(t)
            hist_force.append(abs(float(amp)))
            hist_support_force.append(support_force)
            hist_pen.append(contact.max_penetration if contact is not None else 0.0)
            hist_vm.append(vm)
            hist_ke.append(float(fem.kinetic_energy()))
            hist_se.append(float(fem.strain_energy()))
            hist_acc.append(acc)
        prev_v = vel
        fem.step(step_dt, f_ext=f_ext)

    vel = fem.velocities().astype(np.float64)
    pos = fem.positions()
    elem_stress = fem.element_stresses().astype(np.float64)
    elem_vm = von_mises_stress(elem_stress).astype(np.float64)
    vm = float(np.max(elem_vm))
    region_observer.update(pos, vel, elem_vm)
    element_group_observer.update(elem_stress, elem_vm)
    acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
    peak_vm = max(peak_vm, vm)
    peak_acc = max(peak_acc, acc)
    hist_t.append(n_steps * step_dt)
    hist_force.append(0.0)
    if target is not None:
        contact = rigid_plane_contact(fem.positions(), vel, target)
        support_force = float(np.linalg.norm(contact.total_force))
        peak_support_force = max(peak_support_force, support_force)
        max_penetration = max(max_penetration, contact.max_penetration)
    else:
        support_force = 0.0
        contact = None
    hist_support_force.append(support_force)
    hist_pen.append(contact.max_penetration if contact is not None else 0.0)
    hist_vm.append(vm)
    hist_ke.append(float(fem.kinetic_energy()))
    hist_se.append(float(fem.strain_energy()))
    hist_acc.append(acc)

    histories = {
        "time": np.asarray(hist_t, dtype=np.float64),
        "equivalent_force": np.asarray(hist_force, dtype=np.float64),
        "support_contact_force": np.asarray(hist_support_force, dtype=np.float64),
        "penetration": np.asarray(hist_pen, dtype=np.float64),
        "max_von_mises": np.asarray(hist_vm, dtype=np.float64),
        "kinetic_energy": np.asarray(hist_ke, dtype=np.float64),
        "strain_energy": np.asarray(hist_se, dtype=np.float64),
        "peak_acceleration": np.asarray(hist_acc, dtype=np.float64),
    }
    if region_observer.response():
        histories["region_response_peak"] = region_observer.response()
    if element_group_observer.response():
        histories["element_group_response_peak"] = element_group_observer.response()
    return DropStudyResult(
        case_name=case.name,
        dt=step_dt,
        steps=n_steps,
        peak_contact_force=max(peak_force, peak_support_force),
        max_penetration=max_penetration,
        peak_acceleration=peak_acc,
        peak_von_mises=peak_vm,
        final_kinetic_energy=float(fem.kinetic_energy()),
        final_strain_energy=float(fem.strain_energy()),
        histories=histories,
    )


def run_fem_drop_study(fem, case: DropCase, *, dt: float | None = None,
                       steps: int | None = None,
                       region_nodes: dict[str, Iterable[int]] | None = None,
                       element_groups: dict[str, Iterable[int]] | None = None,
                       initialize_velocity: bool = True) -> DropStudyResult:
    """Run a v0 rigid-plane drop study on a ``FemSolid`` instance.

    The solver is advanced in-place.  For a height-driven case, the initial
    velocity is set to ``-target.normal * sqrt(2gh)`` so the expensive free-fall
    phase is skipped and the short impact event is simulated directly.
    """

    if case.duration_s <= 0.0:
        raise ValueError("case.duration_s must be positive")
    if case.record_interval < 1:
        raise ValueError("record_interval must be >= 1")
    masses = fem.m_node.numpy().astype(np.float64)
    target = case.target
    if initialize_velocity:
        speed = case.impact_speed()
        v0 = -target.normal_array * speed
        fem.set_velocity(np.broadcast_to(v0, (fem.n_node, 3)).copy())

    fem_dt = float(fem.stable_dt(safety=case.safety))
    contact_dt = _recommended_contact_dt(masses, target, case.safety)
    step_dt = float(dt) if dt is not None else min(fem_dt, contact_dt)
    if step_dt <= 0.0 or not np.isfinite(step_dt):
        raise ValueError("dt must be positive and finite")
    n_steps = int(steps) if steps is not None else int(math.ceil(case.duration_s / step_dt))
    if n_steps < 1:
        raise ValueError("steps must be >= 1")

    gravity = _vec3(case.gravity, name="gravity")
    initial_positions = fem.positions().astype(np.float64)
    region_observer = _RegionPeakObserver(fem, region_nodes, initial_positions)
    element_group_observer = _ElementGroupPeakObserver(fem, element_groups)
    prev_v = fem.velocities().astype(np.float64)

    hist_t: list[float] = []
    hist_contact: list[float] = []
    hist_pen: list[float] = []
    hist_vm: list[float] = []
    hist_ke: list[float] = []
    hist_se: list[float] = []
    hist_acc: list[float] = []
    hist_active: list[int] = []

    peak_contact = 0.0
    max_penetration = 0.0
    peak_vm = 0.0
    peak_acc = 0.0

    for s in range(n_steps):
        pos = fem.positions()
        vel = fem.velocities().astype(np.float64)
        contact = rigid_plane_contact(pos, vel, target)
        f_ext = masses[:, None] * gravity[None, :] + contact.forces
        force_norm = float(np.linalg.norm(contact.total_force))
        max_penetration = max(max_penetration, contact.max_penetration)
        peak_contact = max(peak_contact, force_norm)
        elem_stress = fem.element_stresses().astype(np.float64)
        elem_vm = von_mises_stress(elem_stress).astype(np.float64)
        vm = float(np.max(elem_vm))
        region_observer.update(pos, vel, elem_vm)
        element_group_observer.update(elem_stress, elem_vm)
        acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
        peak_vm = max(peak_vm, vm)
        peak_acc = max(peak_acc, acc)

        if s % case.record_interval == 0:
            hist_t.append(s * step_dt)
            hist_contact.append(force_norm)
            hist_pen.append(contact.max_penetration)
            hist_vm.append(vm)
            hist_ke.append(float(fem.kinetic_energy()))
            hist_se.append(float(fem.strain_energy()))
            hist_acc.append(acc)
            hist_active.append(contact.active_nodes)
        prev_v = vel
        fem.step(step_dt, f_ext=f_ext.astype(np.float32))

    # Final sample.
    vel = fem.velocities().astype(np.float64)
    pos = fem.positions()
    contact = rigid_plane_contact(pos, vel, target)
    elem_stress = fem.element_stresses().astype(np.float64)
    elem_vm = von_mises_stress(elem_stress).astype(np.float64)
    vm = float(np.max(elem_vm))
    region_observer.update(pos, vel, elem_vm)
    element_group_observer.update(elem_stress, elem_vm)
    acc = float(np.max(np.linalg.norm((vel - prev_v) / step_dt, axis=1)))
    peak_vm = max(peak_vm, vm)
    peak_acc = max(peak_acc, acc)
    peak_contact = max(peak_contact, float(np.linalg.norm(contact.total_force)))
    max_penetration = max(max_penetration, contact.max_penetration)
    hist_t.append(n_steps * step_dt)
    hist_contact.append(float(np.linalg.norm(contact.total_force)))
    hist_pen.append(contact.max_penetration)
    hist_vm.append(vm)
    hist_ke.append(float(fem.kinetic_energy()))
    hist_se.append(float(fem.strain_energy()))
    hist_acc.append(acc)
    hist_active.append(contact.active_nodes)

    histories = {
        "time": np.asarray(hist_t, dtype=np.float64),
        "contact_force": np.asarray(hist_contact, dtype=np.float64),
        "penetration": np.asarray(hist_pen, dtype=np.float64),
        "max_von_mises": np.asarray(hist_vm, dtype=np.float64),
        "kinetic_energy": np.asarray(hist_ke, dtype=np.float64),
        "strain_energy": np.asarray(hist_se, dtype=np.float64),
        "peak_acceleration": np.asarray(hist_acc, dtype=np.float64),
        "active_contact_nodes": np.asarray(hist_active, dtype=np.int32),
    }
    if region_observer.response():
        histories["region_response_peak"] = region_observer.response()
    if element_group_observer.response():
        histories["element_group_response_peak"] = element_group_observer.response()
    return DropStudyResult(
        case_name=case.name,
        dt=step_dt,
        steps=n_steps,
        peak_contact_force=peak_contact,
        max_penetration=max_penetration,
        peak_acceleration=peak_acc,
        peak_von_mises=peak_vm,
        final_kinetic_energy=float(fem.kinetic_energy()),
        final_strain_energy=float(fem.strain_energy()),
        histories=histories,
    )


__all__ = [
    "ContactState",
    "DropCase",
    "DropStudyResult",
    "LenovoDropCaseSpec",
    "RigidPlaneTarget",
    "WeightDropContactCase",
    "WeightDropEquivalentCase",
    "concrete_vinyl_target",
    "impact_velocity_from_height",
    "lauan_wood_target",
    "lenovo_h112_contact_cases",
    "lenovo_h112_equivalent_cases",
    "lenovo_h112_weight_drop_spec",
    "lenovo_h117_bare_system_cases",
    "rigid_plane_contact",
    "run_equivalent_weight_drop",
    "run_fem_drop_study",
    "run_weight_drop_contact",
    "steel_plate_target",
    "von_mises_stress",
]
