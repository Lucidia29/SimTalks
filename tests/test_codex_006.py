"""Regression coverage for codex_006 h5 wiring and validation gaps.

codex_006 done
"""

import numpy as np
import pytest

from simtalks.io.h5io import H5Reader
from simtalks.forward import run
from simtalks.schema import Scene


R = 0.005
RHO = 2500.0


def _base_scene(**over):
    scene = {
        "description": "codex_006 scene",
        "materials": [{
            "name": "glass",
            "density": RHO,
            "kn": 1e4,
            "cn": 1.0,
            "friction": 0.4,
        }],
        "domain": {
            "lo": (0.0, 0.0, 0.0),
            "hi": (0.2, 0.2, 0.2),
            "wall_material": "glass",
        },
        "particles": [{
            "kind": "explicit",
            "material": "glass",
            "radius": R,
            "positions": [(0.1, 0.1, 0.1)],
        }],
        "solver": {
            "duration": 0.03,
            "dt": 0.01,
            "gravity": (0.0, 0.0, 0.0),
            "device": "cpu",
        },
        "output": {
            "frame_interval": 0.01,
            "formats": [],
        },
    }
    scene.update(over)
    return scene


def test_packed_bed_rejects_inverted_region():
    scene = _base_scene(particles=[{
        "kind": "packed_bed",
        "material": "glass",
        "count": 4,
        "region_lo": (0.1, 0.02, 0.02),
        "region_hi": (0.05, 0.08, 0.08),
    }])

    with pytest.raises(Exception, match="region_hi"):
        Scene.model_validate(scene)


def test_explicit_particles_reject_velocity_count_mismatch():
    scene = _base_scene(particles=[{
        "kind": "explicit",
        "material": "glass",
        "radius": R,
        "positions": [(0.08, 0.1, 0.1), (0.12, 0.1, 0.1)],
        "velocities": [(0.0, 0.0, 0.0)],
    }])

    with pytest.raises(Exception, match="velocities length"):
        Scene.model_validate(scene)


def test_injector_rejects_disk_too_small_for_lattice_capacity():
    scene = _base_scene(particles=[{
        "kind": "injector",
        "material": "glass",
        "radius": R,
        "count": 3,
        "center": (0.1, 0.15, 0.1),
        "disk_radius": 2.4 * R,
        "direction": (0.0, -1.0, 0.0),
        "speed": 0.1,
        "rate": 10.0,
    }])

    with pytest.raises(Exception, match="2.5"):
        Scene.model_validate(scene)


def test_scene_rejects_packed_bed_region_outside_domain():
    scene = _base_scene(particles=[{
        "kind": "packed_bed",
        "material": "glass",
        "count": 4,
        "region_lo": (-0.01, 0.02, 0.02),
        "region_hi": (0.05, 0.08, 0.08),
    }])

    with pytest.raises(Exception, match="within domain"):
        Scene.model_validate(scene)


def test_runner_rejects_frame_interval_smaller_than_dt():
    scene = Scene.model_validate(_base_scene(
        solver={
            "duration": 0.2,
            "dt": 0.1,
            "gravity": (0.0, 0.0, 0.0),
            "device": "cpu",
        },
        output={
            "frame_interval": 0.01,
            "formats": ["h5"],
        },
    ))

    with pytest.raises(ValueError, match="frame_interval 必须 ≥ dt"):
        run(scene)


def test_runner_rejects_zero_step_duration():
    scene = Scene.model_validate(_base_scene(
        solver={
            "duration": 0.04,
            "dt": 0.1,
            "gravity": (0.0, 0.0, 0.0),
            "device": "cpu",
        },
        output={
            "frame_interval": 0.0,
            "formats": [],
        },
    ))

    with pytest.raises(ValueError, match="at least one step"):
        run(scene)


def test_runner_writes_h5_frames_and_times(tmp_path):
    scene = Scene.model_validate(_base_scene(
        output={
            "directory": str(tmp_path),
            "frame_interval": 0.01,
            "formats": ["h5"],
        },
    ))

    report = run(scene)
    path = tmp_path / "result.h5"
    assert path.exists()
    assert report["output_dir"] == str(tmp_path)

    with H5Reader(path) as reader:
        n_frames = reader.n_frames
        frame_times = np.array([reader.frame(i)["time"]
                                for i in range(n_frames)])
        history_times = reader.history()["time"]

    assert n_frames == 3
    assert len(report["frames"]) == 3
    np.testing.assert_allclose(frame_times, history_times)
    np.testing.assert_allclose(
        frame_times,
        np.array([frame["time"] for frame in report["frames"]]),
    )
