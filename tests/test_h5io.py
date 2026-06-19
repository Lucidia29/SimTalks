import math

import h5py
import numpy as np

from simtalks.io.h5io import H5Reader, H5Writer
from simtalks.particle.engine import DEMSolver, INACTIVE


R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO


def _settling_sim(n=200):
    side = int(math.ceil(n ** (1.0 / 3.0)))
    spacing = 2.4 * R
    idx = np.arange(side**3)[:n]
    ix, iy, iz = idx % side, (idx // side) % side, idx // side**2
    x = np.stack([ix, iy, iz], axis=1).astype(np.float32) * spacing
    x += np.array([spacing, 0.1, spacing], dtype=np.float32)
    v = np.zeros_like(x)
    flags = np.zeros(n, dtype=np.int32)
    flags[::37] |= INACTIVE

    kn = 1e4
    cn = 2.0 * 0.2 * math.sqrt(kn * MASS / 2.0)
    sim = DEMSolver(open_faces=(False,) * 6, 
        n=n,
        radius=R,
        mass=MASS,
        box_lo=(0.0, 0.0, 0.0),
        box_hi=(0.5, 0.5, 0.5),
        model="linear",
        kn=kn,
        cn=cn,
        ct=cn,
        mu=0.4,
        mu_r=0.05,
        gravity=(0.0, -9.81, 0.0),
        device="cpu",
    )
    sim.set_state(x=x, v=v, flags=flags)
    return sim, flags


def test_h5_write_read_three_frame_settling(tmp_path):
    sim, flags = _settling_sim()
    path = tmp_path / "result.h5"
    expected_positions = []
    expected_active = ((flags & INACTIVE) == 0).astype(np.uint8)

    with H5Writer(path, sim, description="pytest settling", created_unix=123) as writer:
        for _ in range(3):
            sim.step(1e-5)
            sim.synchronize()
            expected_positions.append(sim.x.numpy().astype(np.float32))
            writer.write_frame(sim)

    with H5Reader(path) as reader:
        assert reader.n_frames == 3
        times = reader.history()["time"]
        assert np.all(np.diff(times) > 0.0)
        for i in range(3):
            frame = reader.frame(i)
            np.testing.assert_array_equal(frame["position"], expected_positions[i])
            np.testing.assert_array_equal(frame["active"], expected_active)

        history = reader.history()
        assert all(values.shape[0] == 3 for values in history.values())
        for key in ("ke", "rot_ke", "pe_contact", "pe_gravity", "total_energy"):
            assert np.isfinite(history[key]).all()
        np.testing.assert_array_equal(history["n_active"], np.full(3, expected_active.sum()))


def test_h5_root_attrs_and_topology(tmp_path):
    sim, _ = _settling_sim()
    path = tmp_path / "attrs.h5"

    with H5Writer(path, sim, created_unix=456) as writer:
        writer.write_frame(sim)

    with H5Reader(path) as reader:
        info = reader.info()
        assert info["format_version"] == "0.1"
        assert info["unit_system"] == "SI"
        assert info["engine"] == "simtalks"
        assert info["created_unix"] == 456
        assert info["model"] == "linear"
        topology = reader.topology()
        assert int(topology["n_particles"]) == sim.n
        np.testing.assert_array_equal(topology["particle_id"], np.arange(sim.n))


def test_h5py_paraview_smoke_reopen_and_visit_datasets(tmp_path):
    sim, _ = _settling_sim()
    path = tmp_path / "smoke.h5"
    with H5Writer(path, sim) as writer:
        writer.write_frame(sim)

    visited = []
    with h5py.File(path, "r") as h5:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                _ = obj[()]
                assert "units" in obj.attrs
                assert "long_name" in obj.attrs
                visited.append(name)

        h5.visititems(visitor)

    assert "frames/0001/position" in visited
    assert "history/total_energy" in visited
