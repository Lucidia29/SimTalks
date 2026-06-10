"""Generate parametric STL assets for mesh-boundary verification.

Coordinate convention:
- +Y is vertical/up.
- Flat plates live in XZ with particles on the +Y side.
- Hopper and box particles are inside the shell; normals point toward that
  particle-accessible interior.
- Drum particles are inside the closed cylinder; normals point inward.
- Chute particles are above the bed and between side guards; normals point into
  that open flow domain.

All emitted STL triangle winding follows the same convention: facet normals
point toward the particle-accessible side of the boundary.

codex_003 done
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "assets" / "meshes"


def _vec(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _unit(values) -> np.ndarray:
    v = _vec(values)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError("zero-length vector")
    return v / norm


def _normal(triangle: np.ndarray) -> np.ndarray:
    n = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    return _unit(n)


def _triangle(a, b, c, target_normal) -> np.ndarray:
    tri = np.array([a, b, c], dtype=np.float64)
    if float(np.dot(_normal(tri), _unit(target_normal))) < 0.0:
        tri[[1, 2]] = tri[[2, 1]]
    return tri


def _quad(a, b, c, d, target_normal) -> list[np.ndarray]:
    return [
        _triangle(a, b, c, target_normal),
        _triangle(a, c, d, target_normal),
    ]


def _ring(radius: float, y: float, segments: int) -> list[np.ndarray]:
    return [
        _vec((radius * math.cos(2.0 * math.pi * i / segments), y,
              radius * math.sin(2.0 * math.pi * i / segments)))
        for i in range(segments)
    ]


def _drum_ring(x: float, radius: float, segments: int) -> list[np.ndarray]:
    return [
        _vec((x, radius * math.cos(2.0 * math.pi * i / segments),
              radius * math.sin(2.0 * math.pi * i / segments)))
        for i in range(segments)
    ]


def flat_plate(size: float = 1.0) -> list[np.ndarray]:
    half = size / 2.0
    a = (-half, 0.0, -half)
    b = (half, 0.0, -half)
    c = (half, 0.0, half)
    d = (-half, 0.0, half)
    return _quad(a, b, c, d, (0.0, 1.0, 0.0))


def inclined_plate(size: float = 1.0, angle_deg: float = 25.0) -> list[np.ndarray]:
    theta = math.radians(angle_deg)
    along = _vec((math.cos(theta), math.sin(theta), 0.0))
    across = _vec((0.0, 0.0, 1.0))
    normal = _vec((-math.sin(theta), math.cos(theta), 0.0))
    half = size / 2.0
    a = -half * along - half * across
    b = half * along - half * across
    c = half * along + half * across
    d = -half * along + half * across
    return _quad(a, b, c, d, normal)


def hopper(
    diameter: float = 0.3,
    cone_half_angle_deg: float = 30.0,
    hole_diameter: float = 0.05,
    cylinder_height: float = 0.15,
    segments: int = 64,
) -> list[np.ndarray]:
    outer_radius = diameter / 2.0
    hole_radius = hole_diameter / 2.0
    if not 0.0 < hole_radius < outer_radius:
        raise ValueError("hole_diameter must be positive and smaller than diameter")
    if segments < 8:
        raise ValueError("segments must be at least 8")

    half_angle = math.radians(cone_half_angle_deg)
    radial_slope = math.tan(half_angle)
    cone_height = (outer_radius - hole_radius) / radial_slope

    bottom = _ring(hole_radius, 0.0, segments)
    cone_top = _ring(outer_radius, cone_height, segments)
    cylinder_top = _ring(outer_radius, cone_height + cylinder_height, segments)

    triangles: list[np.ndarray] = []
    for i in range(segments):
        j = (i + 1) % segments
        phi = 2.0 * math.pi * (i + 0.5) / segments
        inward = (-math.cos(phi), radial_slope, -math.sin(phi))
        triangles.extend(_quad(bottom[i], bottom[j], cone_top[j], cone_top[i], inward))

        radial_inward = (-math.cos(phi), 0.0, -math.sin(phi))
        triangles.extend(
            _quad(cone_top[i], cone_top[j], cylinder_top[j], cylinder_top[i],
                  radial_inward)
        )
    return triangles


def drum(
    diameter: float = 0.24,
    length: float = 0.1,
    segments: int = 64,
) -> list[np.ndarray]:
    radius = diameter / 2.0
    if segments < 8:
        raise ValueError("segments must be at least 8")

    x0 = -length / 2.0
    x1 = length / 2.0
    left = _drum_ring(x0, radius, segments)
    right = _drum_ring(x1, radius, segments)
    left_center = _vec((x0, 0.0, 0.0))
    right_center = _vec((x1, 0.0, 0.0))

    triangles: list[np.ndarray] = []
    for i in range(segments):
        j = (i + 1) % segments
        phi = 2.0 * math.pi * (i + 0.5) / segments
        radial_inward = (0.0, -math.cos(phi), -math.sin(phi))
        triangles.extend(_quad(left[i], left[j], right[j], right[i], radial_inward))
        triangles.append(_triangle(left_center, left[i], left[j], (1.0, 0.0, 0.0)))
        triangles.append(_triangle(right_center, right[j], right[i], (-1.0, 0.0, 0.0)))
    return triangles


def chute(
    width: float = 0.2,
    segment_length: float = 0.35,
    bend_angle_deg: float = 35.0,
    side_height: float = 0.06,
) -> list[np.ndarray]:
    theta = math.radians(bend_angle_deg)
    c0 = _vec((0.0, 0.0, 0.0))
    c1 = _vec((segment_length, 0.0, 0.0))
    c2 = c1 + segment_length * _vec((math.cos(theta), -math.sin(theta), 0.0))
    z_left = _vec((0.0, 0.0, -width / 2.0))
    z_right = _vec((0.0, 0.0, width / 2.0))
    lift = _vec((0.0, side_height, 0.0))

    def bottom_panel(start: np.ndarray, end: np.ndarray, target_normal) -> list[np.ndarray]:
        return _quad(start + z_left, end + z_left, end + z_right, start + z_right,
                     target_normal)

    def side_panel(start: np.ndarray, end: np.ndarray, z_offset: np.ndarray,
                   target_normal) -> list[np.ndarray]:
        a = start + z_offset
        b = end + z_offset
        c = b + lift
        d = a + lift
        return _quad(a, b, c, d, target_normal)

    triangles: list[np.ndarray] = []
    triangles.extend(bottom_panel(c0, c1, (0.0, 1.0, 0.0)))
    triangles.extend(bottom_panel(c1, c2, (math.sin(theta), math.cos(theta), 0.0)))

    for start, end in ((c0, c1), (c1, c2)):
        triangles.extend(side_panel(start, end, z_left, (0.0, 0.0, 1.0)))
        triangles.extend(side_panel(start, end, z_right, (0.0, 0.0, -1.0)))
    return triangles


def box_open(size: float = 0.4) -> list[np.ndarray]:
    half = size / 2.0
    y0 = 0.0
    y1 = size

    p000 = _vec((-half, y0, -half))
    p100 = _vec((half, y0, -half))
    p110 = _vec((half, y0, half))
    p010 = _vec((-half, y0, half))
    p001 = _vec((-half, y1, -half))
    p101 = _vec((half, y1, -half))
    p111 = _vec((half, y1, half))
    p011 = _vec((-half, y1, half))

    triangles: list[np.ndarray] = []
    triangles.extend(_quad(p000, p100, p110, p010, (0.0, 1.0, 0.0)))
    triangles.extend(_quad(p000, p010, p011, p001, (1.0, 0.0, 0.0)))
    triangles.extend(_quad(p100, p101, p111, p110, (-1.0, 0.0, 0.0)))
    triangles.extend(_quad(p000, p001, p101, p100, (0.0, 0.0, 1.0)))
    triangles.extend(_quad(p010, p110, p111, p011, (0.0, 0.0, -1.0)))
    return triangles


def build_meshes(
    *,
    plate_size: float = 1.0,
    incline_deg: float = 25.0,
    hopper_diameter: float = 0.3,
    hopper_cone_half_angle_deg: float = 30.0,
    hopper_hole_diameter: float = 0.05,
    hopper_cylinder_height: float = 0.15,
    drum_diameter: float = 0.24,
    drum_length: float = 0.1,
    chute_width: float = 0.2,
    chute_segment_length: float = 0.35,
    chute_bend_angle_deg: float = 35.0,
    chute_side_height: float = 0.06,
    box_size: float = 0.4,
    segments: int = 64,
) -> dict[str, list[np.ndarray]]:
    return {
        "flat_plate.stl": flat_plate(plate_size),
        "inclined_plate.stl": inclined_plate(plate_size, incline_deg),
        "hopper.stl": hopper(
            hopper_diameter,
            hopper_cone_half_angle_deg,
            hopper_hole_diameter,
            hopper_cylinder_height,
            segments,
        ),
        "drum.stl": drum(drum_diameter, drum_length, segments),
        "chute.stl": chute(
            chute_width,
            chute_segment_length,
            chute_bend_angle_deg,
            chute_side_height,
        ),
        "box_open.stl": box_open(box_size),
    }


def write_ascii_stl(path: Path, solid_name: str, triangles: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {solid_name}\n")
        for tri in triangles:
            n = _normal(tri)
            f.write(f"  facet normal {n[0]:.12g} {n[1]:.12g} {n[2]:.12g}\n")
            f.write("    outer loop\n")
            for vertex in tri:
                f.write(
                    f"      vertex {vertex[0]:.12g} {vertex[1]:.12g} "
                    f"{vertex[2]:.12g}\n"
                )
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def generate_all(output_dir: Path | str = DEFAULT_OUTPUT_DIR, **kwargs) -> dict[str, Path]:
    output = Path(output_dir)
    written: dict[str, Path] = {}
    for filename, triangles in build_meshes(**kwargs).items():
        path = output / filename
        write_ascii_stl(path, Path(filename).stem, triangles)
        written[filename] = path
    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--segments", type=int, default=64)
    parser.add_argument("--plate-size", type=float, default=1.0)
    parser.add_argument("--incline-deg", type=float, default=25.0)
    parser.add_argument("--hopper-diameter", type=float, default=0.3)
    parser.add_argument("--hopper-cone-half-angle-deg", type=float, default=30.0)
    parser.add_argument("--hopper-hole-diameter", type=float, default=0.05)
    parser.add_argument("--hopper-cylinder-height", type=float, default=0.15)
    parser.add_argument("--drum-diameter", type=float, default=0.24)
    parser.add_argument("--drum-length", type=float, default=0.1)
    parser.add_argument("--chute-width", type=float, default=0.2)
    parser.add_argument("--chute-segment-length", type=float, default=0.35)
    parser.add_argument("--chute-bend-angle-deg", type=float, default=35.0)
    parser.add_argument("--chute-side-height", type=float, default=0.06)
    parser.add_argument("--box-size", type=float, default=0.4)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    paths = generate_all(
        output_dir=args.output_dir,
        plate_size=args.plate_size,
        incline_deg=args.incline_deg,
        hopper_diameter=args.hopper_diameter,
        hopper_cone_half_angle_deg=args.hopper_cone_half_angle_deg,
        hopper_hole_diameter=args.hopper_hole_diameter,
        hopper_cylinder_height=args.hopper_cylinder_height,
        drum_diameter=args.drum_diameter,
        drum_length=args.drum_length,
        chute_width=args.chute_width,
        chute_segment_length=args.chute_segment_length,
        chute_bend_angle_deg=args.chute_bend_angle_deg,
        chute_side_height=args.chute_side_height,
        box_size=args.box_size,
        segments=args.segments,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
