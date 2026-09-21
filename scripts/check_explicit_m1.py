"""Run the bounded M1 CPU integration suite; never qualify CUDA.

Historical GPU acceptance tests keep their original requirements. This separate
integration profile skips CUDA parameters and two explicit GPU-only functions.
Run from a prepared environment: python scripts/check_explicit_m1.py
"""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import warp as wp
wp.config.enable_cuda = False
import pytest

GPU_ONLY = {
    "test_restart_portable_cpu_cuda_integer_velocity",
    "test_resident_64_steps_no_host_transfer",
}

class CpuOnly:
    def pytest_collection_modifyitems(self, items):
        for item in items:
            params = getattr(getattr(item, "callspec", None), "params", {})
            gpu_parameter = any(
                isinstance(v, str) and v.startswith("cuda") for v in params.values())
            if gpu_parameter or getattr(item, "originalname", getattr(item, "name", None)) in GPU_ONLY:
                item.add_marker(pytest.mark.skip(
                    reason="M1 CPU integration only; CUDA qualification not executed"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "out/explicit_m1_validation")
    args = parser.parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tests = json.loads((ROOT / "docs/explicit_dynamics/m1/cpu_test_selection.json").read_text(encoding="utf-8"))
    # Fixed allowlist, unaffected by the caller's cwd.
    tests = [str(ROOT / name) for name in tests]
    return pytest.main(["-q", *tests, "--json-report",
                        "--json-report-file=" + str(args.report_dir.resolve() / "cpu_tests.json")],
                       plugins=[CpuOnly()])

if __name__ == "__main__":
    raise SystemExit(main())
