"""Rocky external-solver adapter — the first ExternalSolver behind the SimTalks ABI
(R6 prototype). ANSYS Rocky as a BATCH black-box DEM backend.

Drives Rocky fully headless via subprocess: build (``--script``) -> ``--simulate``
-> export (``--script``), then reads the exported particle positions. The numerics
ARE Rocky's; SimTalks contributes orchestration + (separately) calibration on top.

ABI fit (honest):
  * Rocky runs the *whole* simulation in one ``--simulate`` batch — it is NOT
    interactively steppable from our orchestrator. So this implements the base
    ``Solver`` protocol with ``capabilities().steppable=False`` + a batch ``run()``;
    it does NOT implement ``ExternalSolver.advance_to/can_step`` (those assume an
    FMU-style interactive co-sim). That gap is feedback for the ABI: commercial
    batch solvers want a ``BatchSolver`` / run-to-completion variant.
  * ``differentiable="none"`` — black box. Differentiable calibration is a SEPARATE
    ``GradientProvider`` (surrogate / finite-difference around this forward), per the
    ABI's "diff is not the solver" stance.

Prototype scope: orchestration + ABI surface are general; the case geometry / materials
/ process live in the Rocky build script this adapter invokes (default = the proven
lift-cylinder angle-of-repose template under ``validation/``, passed as a path, not
imported). The parameterized knob is the rolling coeff ``mu_r`` (``REPOSE_MU_R``) —
exactly the parameter a calibration demo tunes. A general spec->Rocky-script generator
is the next step.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_CASE = os.path.join(_REPO, "validation", "angle_of_repose", "rocky")
_DEFAULT_ROCKY = r"C:\Program Files\ANSYS Inc\v251\rocky\bin\Rocky.exe"
_SHARED_PACKING = os.path.join(_REPO, "validation", "angle_of_repose", "results", "rocky", "packing.csv")


class RockyDEM:
    """ANSYS Rocky as a batch DEM backend, presenting ``simtalks.core.solver.Solver``.

    Build via :meth:`from_spec`, then :meth:`run` (blocking, batch) and read results
    via ``observe('particle_positions')``.
    """

    def __init__(self, spec: dict):
        s = dict(spec)
        # absolute: Rocky runs with cwd=work_dir and REPOSE_DIR is read inside Rocky;
        # a relative path would re-resolve against cwd and double-nest.
        self.work_dir = os.path.abspath(s["work_dir"])
        self.rocky_exe = s.get("rocky_exe", _DEFAULT_ROCKY)
        self.build_script = s.get("build_script", os.path.join(_CASE, "rocky_repose_cpu.py"))
        self.export_script = s.get("export_script", os.path.join(_CASE, "export_rocky.py"))
        # absolute: Rocky build runs with cwd=work_dir, so a relative packing path
        # would resolve against the wrong dir and silently import zero particles.
        self.packing = os.path.abspath(s.get("packing", _SHARED_PACKING))
        # case dir for the Rocky scripts (their __file__ is bogus in Rocky's sandbox);
        # = <case>/ from <case>/rocky/<build_script>. Makes the bundle path-portable.
        self._case_base = os.path.dirname(os.path.dirname(os.path.abspath(self.build_script)))
        self.device = s.get("device", "cpu")
        self._gpu = ("gpu" in self.device.lower()) or ("cuda" in self.device.lower())
        self.ncpus = int(s.get("ncpus", 6))
        self.mu_r = float(s.get("mu_r", 0.01))
        self.timeout = int(s.get("timeout_s", 1800))
        self.spec = s
        self._xyz: Optional[np.ndarray] = None
        self._meta: dict = {}
        self._time = 0.0
        self.sim_wall: Optional[float] = None   # wall-clock of the --simulate step (throughput)

    # --- ABI: Solver -------------------------------------------------------
    @classmethod
    def from_spec(cls, spec, *, device: Optional[str] = None) -> "RockyDEM":
        spec = dict(spec)
        if device is not None:
            spec["device"] = device
        return cls(spec)

    @classmethod
    def spec_schema(cls) -> dict:
        return {
            "required": ["work_dir"],
            "optional": {
                "rocky_exe": _DEFAULT_ROCKY,
                "build_script": "<case>/rocky_repose_cpu.py",
                "export_script": "<case>/export_rocky.py",
                "packing": "<case>/results/rocky/packing.csv",
                "device": "cpu", "ncpus": 6, "mu_r": 0.01, "timeout_s": 1800,
            },
            "hints": {"device": "cpu|gpu",
                      "mu_r": "rolling resistance coeff (the calibration knob)"},
        }

    @property
    def time(self) -> float:
        return self._time

    def capabilities(self):
        from ..core.solver import Capabilities, ObservableSpec
        is_cpu = "cpu" in str(self.device).lower()
        return Capabilities(
            domain="particle", method="dem",
            steppable=False,                       # BATCH: whole sim in one --simulate;
                                                   # ExternalSolver.advance_to/can_step N/A (ABI gap)
            supports_reiteration=False, can_rollback=False,
            state_access="observable",             # read exported per-output particles, not live state
            restart_fidelity="observable_only",
            differentiable="none",                 # black box; surrogate/FD = separate GradientProvider
            device=str(self.device), precision="fp64",   # Rocky double
            deterministic=is_cpu,                  # CPU fixed-dt double reproducible; GPU not guaranteed
            coupling_fields=[],                    # batch: no live field coupling (needs Rocky co-sim API)
            observables=[
                ObservableSpec(name="particle_positions", unit="m", location="particle",
                               shape=(3,), host_readback=True),
                ObservableSpec(name="n_particles", unit="1", host_readback=True),
                ObservableSpec(name="n_outputs", unit="1", host_readback=True),
                ObservableSpec(name="time", unit="s"),
            ],
            supported_loads=["gravity", "mesh_motion"],
            cost_hint="batch run-to-completion (Rocky.exe headless; minutes)",
            failure_modes=["license_unavailable", "headless_save_dialog",
                           "results_exist_dialog", "export_api_mismatch"],
            validity_domain={"note": "numerics are ANSYS Rocky's; this adapter does not "
                                     "reimplement DEM — it orchestrates Rocky as a backend"},
        )

    def observe(self, name: str):
        if name == "time":
            return self._time
        if self._xyz is None:
            raise RuntimeError("no results yet — call run() first")
        if name == "particle_positions":
            return self._xyz
        if name == "n_particles":
            return int(len(self._xyz))
        if name == "n_outputs":
            return int(self._meta.get("n_outputs", 0))
        raise KeyError(f"unknown observable '{name}'; see capabilities().observables")

    # --- batch execution ---------------------------------------------------
    def _rocky(self, *args, errlog: str) -> None:
        # Rocky's headless exit code is unreliable (benign Close error on teardown);
        # success is judged by output artifacts downstream, not returncode.
        env = dict(os.environ, REPOSE_MU_R=str(self.mu_r), REPOSE_DIR=self.work_dir,
                   REPOSE_TARGET=("GPU" if self._gpu else "CPU"), REPOSE_BASE=self._case_base)
        env.update({k: str(v) for k, v in self.spec.get("env", {}).items()})   # e.g. REPOSE_NO_LIFT
        env["REPOSE_PACKING"] = self.packing   # authoritative absolute path (override any relative)
        subprocess.run([self.rocky_exe, "--headless", *args,
                        "--redirect-error", os.path.join(self.work_dir, errlog)],
                       env=env, cwd=self.work_dir, capture_output=True,
                       text=True, timeout=self.timeout)

    def run(self) -> np.ndarray:
        """Batch: build -> simulate -> export (blocking). Returns final xyz (N, 3)."""
        wd = self.work_dir
        os.makedirs(wd, exist_ok=True)
        if not os.path.exists(self.packing):
            raise FileNotFoundError(
                f"shared packing not found: {self.packing}\n"
                f"  generate it first: python validation/angle_of_repose/rocky/gen_packing.py")
        npz = os.path.join(wd, "particles_final.npz")
        proj = os.path.join(wd, "repose_cpu.rocky")
        # a pre-existing .rocky triggers Rocky's "delete results?" dialog -> headless crash
        for p in (npz,):
            if os.path.exists(p):
                os.remove(p)
        for p in (proj, proj + ".files", proj + ".lock"):
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            elif os.path.exists(p):
                os.remove(p)

        # GPU: --use-gpu (also sets REPOSE_TARGET=GPU via env so the build picks GPU);
        # CPU: --ncpus N. (--use-gpu value untested here — adjust on the GPU box if needed.)
        dev = ["--use-gpu", "1"] if self._gpu else ["--ncpus", str(self.ncpus)]
        self._rocky("--script", self.build_script, *dev, errlog="build_err.log")
        if not os.path.exists(proj):
            raise RuntimeError(f"Rocky build produced no .rocky — see {wd}/build_err.log")
        _t = time.time()
        self._rocky("--simulate", proj, *dev, errlog="sim_err.log")
        self.sim_wall = time.time() - _t
        self._rocky("--script", self.export_script, errlog="export_err.log")
        if not os.path.exists(npz):
            raise RuntimeError(f"Rocky export produced no particles_final.npz — see {wd}/export_err.log")

        self._xyz = np.asarray(np.load(npz)["xyz"], float)
        meta_path = os.path.join(wd, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self._meta = json.load(f)
        self._time = float(self._meta.get("sim_time") or self.spec.get("duration", 0.0) or 0.0)
        return self._xyz
