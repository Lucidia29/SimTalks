import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loop_agent.work.bdiff_fd_golden import PARAM_NAMES, compute_golden


def test_short_fd_golden_symbols_and_schema(tmp_path):
    output_path = tmp_path / "bdiff_fd_golden.json"
    payload = compute_golden(
        seeds=(42, 7),
        steps=(0.04, 0.08),
        output_path=output_path,
        verbose=False,
    )

    assert output_path.is_file()
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded == payload

    assert set(loaded) == {
        "observable",
        "theta0",
        "seeds",
        "L0",
        "grads",
        "n_forward_calls",
        "wall_s",
    }
    assert loaded["observable"] == "repose"
    assert loaded["theta0"] == [0.5, 0.4, 0.5]
    assert loaded["seeds"] == [42, 7]
    assert loaded["n_forward_calls"] == 13
    assert math.isfinite(loaded["L0"])
    assert loaded["wall_s"] >= 0.0

    expected_signs = {"mu_s": "+", "mu_r": "+", "e": "-"}
    assert set(loaded["grads"]) == set(PARAM_NAMES)
    for name in PARAM_NAMES:
        row = loaded["grads"][name]
        assert set(row) == {"h", "richardson", "spread", "sign"}
        assert set(row["h"]) == {"0.04", "0.08"}
        assert all(math.isfinite(value) for value in row["h"].values())
        assert math.isfinite(row["richardson"])
        assert math.isfinite(row["spread"])
        assert row["spread"] >= 0.0
        assert row["sign"] == expected_signs[name]
