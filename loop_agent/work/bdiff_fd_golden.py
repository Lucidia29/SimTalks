import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simtalks.dem_diff import dem_forward_ensemble


OBSERVABLE = "repose"
THETA0 = (0.5, 0.4, 0.5)
SEEDS = (42, 7, 123, 2024)
STEPS = (0.02, 0.04, 0.08)
PARAM_NAMES = ("mu_s", "mu_r", "e")
GOLDEN_PATH = ROOT / "loop_agent" / "work" / "bdiff_fd_golden.json"


def _format_h(h):
    return f"{h:.12g}"


def _sign(value):
    if value > 0.0:
        return "+"
    if value < 0.0:
        return "-"
    return "0"


def _shift(theta, index, delta):
    values = list(theta)
    values[index] += delta
    return tuple(values)


def _richardson(h_values, gradients):
    if len(h_values) == 1:
        return gradients[h_values[0]]
    if len(h_values) < 2:
        return math.nan
    h_small, h_big = sorted(h_values)[:2]
    return (4.0 * gradients[h_small] - gradients[h_big]) / 3.0


def _spread(values):
    median = statistics.median(values)
    if median == 0.0:
        return math.inf
    return (max(values) - min(values)) / abs(median)


def _forward(theta, observable, seeds):
    result = dem_forward_ensemble(theta, observable=observable, seeds=seeds)
    value = float(result["L"])
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite observable at theta={theta}: {value}")
    return value


def compute_golden(
    theta0=THETA0,
    seeds=SEEDS,
    steps=STEPS,
    observable=OBSERVABLE,
    output_path=GOLDEN_PATH,
    verbose=True,
):
    theta0 = tuple(float(value) for value in theta0)
    seeds = tuple(int(seed) for seed in seeds)
    steps = tuple(sorted(float(step) for step in steps))
    output_path = Path(output_path)

    start = time.perf_counter()
    n_forward_calls = 0

    l0 = _forward(theta0, observable, seeds)
    n_forward_calls += 1

    grads = {}
    for param_index, name in enumerate(PARAM_NAMES):
        by_h = {}
        for h in steps:
            l_plus = _forward(_shift(theta0, param_index, h), observable, seeds)
            l_minus = _forward(_shift(theta0, param_index, -h), observable, seeds)
            n_forward_calls += 2
            gradient = (l_plus - l_minus) / (2.0 * h)
            if not math.isfinite(gradient):
                raise RuntimeError(f"non-finite gradient for {name} at h={h}: {gradient}")
            by_h[h] = gradient
            if verbose:
                print(
                    f"{name} h={_format_h(h)} "
                    f"L_plus={l_plus:.12g} L_minus={l_minus:.12g} grad={gradient:.12g}",
                    flush=True,
                )

        values = list(by_h.values())
        richardson = _richardson(steps, by_h)
        spread = _spread(values)
        grads[name] = {
            "h": {_format_h(h): by_h[h] for h in steps},
            "richardson": richardson,
            "spread": spread,
            "sign": _sign(richardson),
        }

    wall_s = time.perf_counter() - start
    payload = {
        "observable": observable,
        "theta0": list(theta0),
        "seeds": list(seeds),
        "L0": l0,
        "grads": grads,
        "n_forward_calls": n_forward_calls,
        "wall_s": wall_s,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if verbose:
        print_summary(payload, output_path)
    return payload


def print_summary(payload, output_path):
    print(f"observable={payload['observable']} L0={payload['L0']:.12g}")
    print(f"theta0={payload['theta0']} seeds={payload['seeds']}")
    print("param  " + "  ".join(f"h={h:>7}" for h in payload["grads"][PARAM_NAMES[0]]["h"]) + "  richardson  spread  sign")
    for name in PARAM_NAMES:
        row = payload["grads"][name]
        h_values = "  ".join(f"{value: .6e}" for value in row["h"].values())
        print(
            f"{name:<5}  {h_values}  "
            f"{row['richardson']: .6e}  {row['spread']: .6e}  {row['sign']}"
        )
    print(f"n_forward_calls={payload['n_forward_calls']} wall_s={payload['wall_s']:.3f}")
    print(f"wrote {output_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build black-box central-FD DEM repose golden data.")
    parser.add_argument("--output", type=Path, default=GOLDEN_PATH)
    args = parser.parse_args(argv)
    compute_golden(output_path=args.output)


if __name__ == "__main__":
    main()
