"""HDF5 result-file I/O for simtalks format v0.1.

Interpretations of docs/result_format_spec.md used here:
- Frame groups are named from 0001 upward; H5Reader.frame(i) is zero-based.
- DEMSolver stores model as an int, but the result-file root attribute follows
  the spec and stores "linear" or "hertz".
- DEMSolver material tables use compact internal keys. HDF5 datasets use the spec
  names: table_e_star, table_g_star, table_beta, table_mu_s, table_mu_r.
- DEMSolver does not expose material display names, so names are generated as
  material_0 ... material_N.
- DEMSolver.energy() exposes aggregate KE, contact PE, gravity PE, and total. The
  history group also includes spec-required rot_ke, computed from w and inertia.
- DEMSolver does not expose contact counts through the public API; n_contacts is
  written as 0 to keep the v0.1 history schema stable.

codex_005 done
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .. import __version__
from ..particle.engine import INACTIVE, MODEL_HERTZ, MODEL_LINEAR, _TAB_KEYS


FORMAT_VERSION = "0.1"
ENGINE = "simtalks"

_TAB_TO_SPEC = {
    "kn": "kn",
    "cn": "cn",
    "kt": "kt",
    "ct": "ct",
    "es": "e_star",
    "gs": "g_star",
    "be": "beta",
    "mus": "mu_s",
    "mur": "mu_r",
}

_UNITS = {
    "names": "1",
    "wall_material": "1",
    "table_kn": "N/m",
    "table_cn": "N*s/m",
    "table_kt": "N/m",
    "table_ct": "N*s/m",
    "table_e_star": "Pa",
    "table_g_star": "Pa",
    "table_beta": "1",
    "table_mu_s": "1",
    "table_mu_r": "1",
    "n_particles": "1",
    "radius": "m",
    "mass": "kg",
    "material": "1",
    "particle_id": "1",
    "times": "s",
    "steps": "1",
    "position": "m",
    "velocity": "m/s",
    "angular_vel": "rad/s",
    "active": "1",
    "time": "s",
    "ke": "J",
    "rot_ke": "J",
    "pe_contact": "J",
    "pe_gravity": "J",
    "total_energy": "J",
    "n_active": "1",
    "n_contacts": "1",
}

_LONG_NAMES = {
    "names": "material names",
    "wall_material": "wall material index",
    "table_kn": "normal stiffness pair table",
    "table_cn": "normal damping pair table",
    "table_kt": "tangential stiffness pair table",
    "table_ct": "tangential damping pair table",
    "table_e_star": "effective Young modulus pair table",
    "table_g_star": "effective shear modulus pair table",
    "table_beta": "Hertz damping beta pair table",
    "table_mu_s": "sliding friction coefficient pair table",
    "table_mu_r": "rolling friction coefficient pair table",
    "n_particles": "number of particles",
    "radius": "particle radius",
    "mass": "particle mass",
    "material": "particle material index",
    "particle_id": "stable particle id",
    "times": "frame physical time",
    "steps": "frame solver step",
    "position": "particle position",
    "velocity": "particle velocity",
    "angular_vel": "particle angular velocity",
    "active": "particle active mask",
    "time": "history physical time",
    "ke": "kinetic energy",
    "rot_ke": "rotational kinetic energy",
    "pe_contact": "contact potential energy",
    "pe_gravity": "gravity potential energy",
    "total_energy": "total mechanical energy",
    "n_active": "number of active particles",
    "n_contacts": "number of active contacts",
}

_HISTORY_FIELDS = (
    "time",
    "ke",
    "rot_ke",
    "pe_contact",
    "pe_gravity",
    "total_energy",
    "n_active",
    "n_contacts",
)


def _set_dataset_attrs(dataset: h5py.Dataset, name: str) -> None:
    dataset.attrs["units"] = _UNITS[name]
    dataset.attrs["long_name"] = _LONG_NAMES[name]


def _create_dataset(group: h5py.Group, name: str, data: Any, **kwargs: Any) -> h5py.Dataset:
    dataset = group.create_dataset(name, data=data, **kwargs)
    _set_dataset_attrs(dataset, name)
    return dataset


def _extendable_1d(group: h5py.Group, name: str, dtype: Any) -> h5py.Dataset:
    dataset = group.create_dataset(
        name,
        shape=(0,),
        maxshape=(None,),
        chunks=(1024,),
        dtype=dtype,
    )
    _set_dataset_attrs(dataset, name)
    return dataset


def _append_1d(dataset: h5py.Dataset, value: Any) -> None:
    n = dataset.shape[0]
    dataset.resize((n + 1,))
    dataset[n] = value


def _vec3(value: Any) -> np.ndarray:
    return np.array([value[0], value[1], value[2]], dtype=np.float64)


def _model_name(model: int) -> str:
    model_int = int(model)
    if model_int == MODEL_LINEAR:
        return "linear"
    if model_int == MODEL_HERTZ:
        return "hertz"
    raise ValueError(f"unknown simtalks model id {model_int}")


def _frame_name(index: int) -> str:
    return f"{index + 1:04d}"


def _active_mask(sim: Any) -> np.ndarray:
    flags = sim.flags.numpy().astype(np.int32, copy=False)
    return ((flags & INACTIVE) == 0).astype(np.uint8)


def _rotational_ke(sim: Any, active: np.ndarray) -> float:
    w = sim.w.numpy().astype(np.float64, copy=False)
    inv_inertia = sim.inv_inertia.numpy().astype(np.float64, copy=False)
    inertia = np.zeros_like(inv_inertia, dtype=np.float64)
    np.divide(1.0, inv_inertia, out=inertia, where=inv_inertia != 0.0)
    rot = 0.5 * inertia * np.einsum("ij,ij->i", w, w)
    return float(rot[active.astype(bool)].sum())


class H5Writer:
    """Append-only writer for simtalks HDF5 result files."""

    def __init__(
        self,
        path: str | Path,
        sim: Any,
        description: str = "",
        created_unix: int = 0,
    ) -> None:
        self.path = Path(path)
        self.file = h5py.File(self.path, "w")
        self._closed = False
        self._write_root_attrs(sim, description, created_unix)
        self._write_materials(sim)
        self._write_topology(sim)
        self.frames = self.file.create_group("frames")
        _extendable_1d(self.frames, "times", np.float64)
        _extendable_1d(self.frames, "steps", np.int64)
        self.history_group = self.file.create_group("history")
        for name in _HISTORY_FIELDS:
            dtype = np.int64 if name in {"n_active", "n_contacts"} else np.float64
            _extendable_1d(self.history_group, name, dtype)

    def __enter__(self) -> "H5Writer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self.file.close()
            self._closed = True

    def _write_root_attrs(self, sim: Any, description: str, created_unix: int) -> None:
        attrs = self.file.attrs
        attrs["format_version"] = FORMAT_VERSION
        attrs["created_unix"] = np.int64(created_unix)
        attrs["engine"] = ENGINE
        attrs["engine_version"] = str(__version__)
        attrs["unit_system"] = "SI"
        attrs["description"] = str(description)
        attrs["model"] = _model_name(sim.model)
        attrs["gravity"] = _vec3(sim.gravity)
        attrs["domain_lo"] = _vec3(sim.box_lo)
        attrs["domain_hi"] = _vec3(sim.box_hi)

    def _write_materials(self, sim: Any) -> None:
        group = self.file.create_group("materials")
        first_table = sim._tab[_TAB_KEYS[0]].numpy()
        n_materials = int(first_table.shape[0])
        str_dtype = h5py.string_dtype(encoding="utf-8")
        names = np.array([f"material_{i}" for i in range(n_materials)], dtype=object)
        _create_dataset(group, "names", names, dtype=str_dtype)
        for key in _TAB_KEYS:
            spec_name = f"table_{_TAB_TO_SPEC[key]}"
            data = sim._tab[key].numpy().astype(np.float64)
            _create_dataset(group, spec_name, data)
        _create_dataset(group, "wall_material", np.int32(sim.wall_mat))

    def _write_topology(self, sim: Any) -> None:
        group = self.file.create_group("topology")
        n = int(sim.n)
        _create_dataset(group, "n_particles", np.int64(n))
        _create_dataset(group, "radius", sim.radius.numpy().astype(np.float64))
        _create_dataset(group, "mass", sim.mass.numpy().astype(np.float64))
        _create_dataset(group, "material", sim.mat.numpy().astype(np.int32))
        _create_dataset(group, "particle_id", np.arange(n, dtype=np.int64))

    def write_frame(self, sim: Any) -> None:
        frame_index = self.n_frames
        group = self.frames.create_group(_frame_name(frame_index))
        n = int(sim.n)
        vec_chunks = (min(n, 65536), 3)
        compression = {"compression": "gzip", "compression_opts": 4, "chunks": vec_chunks}
        _create_dataset(
            group,
            "position",
            sim.x.numpy().astype(np.float32, copy=False),
            **compression,
        )
        _create_dataset(
            group,
            "velocity",
            sim.v.numpy().astype(np.float32, copy=False),
            **compression,
        )
        _create_dataset(
            group,
            "angular_vel",
            sim.w.numpy().astype(np.float32, copy=False),
            **compression,
        )

        active = _active_mask(sim)
        if np.any(active == 0):
            _create_dataset(
                group,
                "active",
                active,
                compression="gzip",
                compression_opts=4,
                chunks=(min(n, 65536),),
            )

        _append_1d(self.frames["times"], np.float64(sim.time))
        _append_1d(self.frames["steps"], np.int64(sim.nsteps))
        self._append_history(sim, active)
        self.file.flush()

    @property
    def n_frames(self) -> int:
        return int(self.frames["times"].shape[0])

    def _append_history(self, sim: Any, active: np.ndarray) -> None:
        energy = sim.energy()
        values = {
            "time": np.float64(sim.time),
            "ke": np.float64(energy["ke"]),
            "rot_ke": np.float64(_rotational_ke(sim, active)),
            "pe_contact": np.float64(energy["pe_contact"]),
            "pe_gravity": np.float64(energy["pe_gravity"]),
            "total_energy": np.float64(energy["total"]),
            "n_active": np.int64(active.sum()),
            "n_contacts": np.int64(0),
        }
        for name, value in values.items():
            _append_1d(self.history_group[name], value)


class H5Reader:
    """Reader for simtalks HDF5 result files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        self._closed = False

    def __enter__(self) -> "H5Reader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self.file.close()
            self._closed = True

    def info(self) -> dict[str, Any]:
        return {key: _read_attr(value) for key, value in self.file.attrs.items()}

    @property
    def n_frames(self) -> int:
        return int(self.file["frames"]["times"].shape[0])

    def frame(self, i: int) -> dict[str, Any]:
        index = int(i)
        if index < 0:
            index += self.n_frames
        if index < 0 or index >= self.n_frames:
            raise IndexError(f"frame index out of range: {i}")

        frames = self.file["frames"]
        group = frames[_frame_name(index)]
        position = group["position"][()]
        n = position.shape[0]
        if "active" in group:
            active = group["active"][()]
        else:
            active = np.ones(n, dtype=np.uint8)
        return {
            "position": position,
            "velocity": group["velocity"][()],
            "angular_vel": group["angular_vel"][()],
            "active": active,
            "time": float(frames["times"][index]),
            "step": int(frames["steps"][index]),
        }

    def history(self) -> dict[str, np.ndarray]:
        return {name: dataset[()] for name, dataset in self.file["history"].items()}

    def topology(self) -> dict[str, np.ndarray]:
        return {name: dataset[()] for name, dataset in self.file["topology"].items()}


def _read_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value
