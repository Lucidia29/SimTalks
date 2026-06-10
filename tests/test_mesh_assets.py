"""Self-checks for generated mesh-boundary STL assets."""

from __future__ import annotations

from collections import Counter
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
GEN_PATH = ROOT / "scripts" / "gen_mesh_assets.py"
ASSET_DIR = ROOT / "assets" / "meshes"
FILENAMES = (
    "flat_plate.stl",
    "inclined_plate.stl",
    "hopper.stl",
    "drum.stl",
    "chute.stl",
    "box_open.stl",
)

_SPEC = importlib.util.spec_from_file_location("gen_mesh_assets", GEN_PATH)
assert _SPEC is not None and _SPEC.loader is not None
gen_mesh_assets = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gen_mesh_assets)


@pytest.fixture(scope="module", autouse=True)
def _generate_assets():
    gen_mesh_assets.generate_all()


def _read_ascii_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    facet_normals = []
    vertices = []
    current = []

    for raw_line in path.read_text(encoding="ascii").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        if parts[:2] == ["facet", "normal"]:
            facet_normals.append([float(parts[2]), float(parts[3]), float(parts[4])])
        elif parts[0] == "vertex":
            current.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(current) == 3:
                vertices.append(current)
                current = []

    assert not current, f"incomplete triangle in {path}"
    triangles = np.asarray(vertices, dtype=np.float64)
    normals = np.asarray(facet_normals, dtype=np.float64)
    assert len(triangles) == len(normals), path
    return triangles, normals


def _computed_normals(triangles: np.ndarray) -> np.ndarray:
    raw = np.cross(triangles[:, 1] - triangles[:, 0],
                   triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(raw, axis=1)
    assert np.all(lengths > 0.0)
    return raw / lengths[:, None]


def _bbox_extent(triangles: np.ndarray) -> np.ndarray:
    points = triangles.reshape(-1, 3)
    return points.max(axis=0) - points.min(axis=0)


def _edge_key(vertex: np.ndarray) -> tuple[float, float, float]:
    return tuple(np.round(vertex, decimals=9))


def _watertight(triangles: np.ndarray) -> bool:
    counts: Counter[tuple[tuple[float, float, float], tuple[float, float, float]]] = Counter()
    for tri in triangles:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((_edge_key(tri[i]), _edge_key(tri[j]))))
            counts[edge] += 1
    return bool(counts) and all(count == 2 for count in counts.values())


def test_generator_docstring_declares_normal_convention_and_marker():
    doc = gen_mesh_assets.__doc__ or ""
    assert "facet normals" in doc
    assert "particle-accessible" in doc
    assert doc.rstrip().endswith("codex_003 done")


@pytest.mark.parametrize("filename", FILENAMES)
def test_mesh_files_exist_nonempty_and_have_valid_triangles(filename):
    path = ASSET_DIR / filename
    assert path.exists(), path
    assert path.stat().st_size > 0, path

    triangles, facet_normals = _read_ascii_stl(path)
    assert len(triangles) > 0
    assert np.isfinite(triangles).all()
    assert np.isfinite(facet_normals).all()

    computed = _computed_normals(triangles)
    assert np.allclose(np.linalg.norm(facet_normals, axis=1), 1.0, atol=1e-9)
    assert np.all(np.einsum("ij,ij->i", computed, facet_normals) > 1.0 - 1e-9)


@pytest.mark.parametrize(
    ("filename", "expected_extent"),
    [
        ("flat_plate.stl", (1.0, 0.0, 1.0)),
        (
            "inclined_plate.stl",
            (math.cos(math.radians(25.0)), math.sin(math.radians(25.0)), 1.0),
        ),
        (
            "hopper.stl",
            (0.3, (0.15 - 0.025) / math.tan(math.radians(30.0)) + 0.15, 0.3),
        ),
        ("drum.stl", (0.1, 0.24, 0.24)),
        (
            "chute.stl",
            (
                0.35 * (1.0 + math.cos(math.radians(35.0))),
                0.35 * math.sin(math.radians(35.0)) + 0.06,
                0.2,
            ),
        ),
        ("box_open.stl", (0.4, 0.4, 0.4)),
    ],
)
def test_bounding_boxes_match_default_parameters(filename, expected_extent):
    triangles, _ = _read_ascii_stl(ASSET_DIR / filename)
    assert np.allclose(_bbox_extent(triangles), expected_extent, atol=1e-10)


def test_flat_and_inclined_plate_normals_point_to_particle_side():
    flat, _ = _read_ascii_stl(ASSET_DIR / "flat_plate.stl")
    flat_normals = _computed_normals(flat)
    assert np.all(flat_normals @ np.array([0.0, 1.0, 0.0]) > 1.0 - 1e-12)

    inclined, _ = _read_ascii_stl(ASSET_DIR / "inclined_plate.stl")
    inclined_normals = _computed_normals(inclined)
    theta = math.radians(25.0)
    expected = np.array([-math.sin(theta), math.cos(theta), 0.0])
    assert np.all(inclined_normals @ expected > 1.0 - 1e-12)


def test_hopper_normals_point_into_internal_particle_domain():
    triangles, _ = _read_ascii_stl(ASSET_DIR / "hopper.stl")
    normals = _computed_normals(triangles)
    centroids = triangles.mean(axis=1)
    radial_inward = np.column_stack((-centroids[:, 0],
                                    np.zeros(len(centroids)),
                                    -centroids[:, 2]))
    radial_inward /= np.linalg.norm(radial_inward, axis=1)[:, None]
    assert np.all(np.einsum("ij,ij->i", normals, radial_inward) > 0.85)


def test_drum_normals_point_inward_and_mesh_is_closed():
    triangles, _ = _read_ascii_stl(ASSET_DIR / "drum.stl")
    normals = _computed_normals(triangles)
    centroids = triangles.mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", normals, -centroids) > 0.0)
    assert _watertight(triangles)


def test_chute_normals_point_into_open_flow_domain():
    triangles, _ = _read_ascii_stl(ASSET_DIR / "chute.stl")
    normals = _computed_normals(triangles)
    centroids = triangles.mean(axis=1)
    for centroid, normal in zip(centroids, normals):
        if abs(normal[2]) > 0.9:
            assert normal[2] > 0.0 if centroid[2] < 0.0 else normal[2] < 0.0
        else:
            assert normal[1] > 0.8


def test_box_open_normals_point_inside_and_top_is_open():
    triangles, _ = _read_ascii_stl(ASSET_DIR / "box_open.stl")
    normals = _computed_normals(triangles)
    centroids = triangles.mean(axis=1)
    interior = np.array([0.0, 0.2, 0.0])
    assert np.all(np.einsum("ij,ij->i", normals, interior - centroids) > 0.0)
    assert not _watertight(triangles)


@pytest.mark.parametrize(
    ("filename", "expected_closed"),
    [
        ("flat_plate.stl", False),
        ("inclined_plate.stl", False),
        ("hopper.stl", False),
        ("drum.stl", True),
        ("chute.stl", False),
        # The brief names this asset box_open and specifies no top cover.
        ("box_open.stl", False),
    ],
)
def test_mesh_boundary_closed_state_matches_geometry(filename, expected_closed):
    triangles, _ = _read_ascii_stl(ASSET_DIR / filename)
    assert _watertight(triangles) is expected_closed
