"""Generate the S1 finite-difference golden for the terramechanics line.

Settles the calibration bed once at baseline params, runs the central-FD
Jacobian (multi-step consistency) over the leaves (kn, mu, mu_r), and writes
docs/mbd_diff/golden_S1.json — the reference the S2 frozen-adjoint (E) and the
Codex double-blind FD must match. Run from the repo root:

    python scripts/mbd_diff_golden_S1.py
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from simtalks.multibody.diff import (GroundParams, settle_bed, observe, CAL,  # noqa
                              fd_consistency, check_signs, EXPECTED_SIGN, LEAVES)
from simtalks.multibody.diff.fd import CLEAN_ANCHOR as CLEAN  # noqa: E402

OUT = os.path.join(_ROOT, "docs", "mbd_diff", "golden_S1.json")
H_RELS = (1.5e-2, 7e-3)


def main():
    dev = "cpu"
    p = GroundParams()
    print("settling calibration bed (once, baseline params) ...")
    bed, r_p, bed_top = settle_bed(p, CAL, device=dev, verbose=True)
    base = observe(p, bed, r_p, bed_top, CAL, dev)
    print("baseline observables:", {k: round(v, 5) for k, v in base.items()})

    per_h, report = fd_consistency(p, bed, r_p, bed_top, CAL, H_RELS, dev)
    jac = per_h[0]
    signs = check_signs(jac)

    print("\nFD Jacobian (h=%.1e):" % H_RELS[0])
    for o in jac:
        for leaf in LEAVES:
            want = EXPECTED_SIGN[(o, leaf)]
            tag = "" if want is None else ("  [gate %+d %s]" % (
                want, "OK" if signs[(o, leaf)] else "FAIL"))
            print("  d(%s)/d(%s) = %+.4e%s" % (o, leaf, jac[o][leaf], tag))
    print("\nsign_stable=%s  clean_anchor(%s/%s)_rtol=%.3f  consistent=%s"
          % (report["sign_stable"], CLEAN[0], CLEAN[1],
             report["clean_anchor_rtol"], report["consistent"]))

    golden = {
        "config": "CAL",
        "leaves": list(LEAVES),
        "baseline_params": p.to_vector().tolist(),
        "baseline_observables": base,
        "h_rels": list(H_RELS),
        "jacobian_per_h": [{f"{o}/{l}": jh[o][l] for o in jh for l in jh[o]}
                           for jh in per_h],
        "jacobian": {f"{o}/{leaf}": jac[o][leaf] for o in jac for leaf in jac[o]},
        "signs_ok": {f"{o}/{leaf}": v for (o, leaf), v in signs.items()},
        "sign_stable": report["sign_stable"],
        "clean_anchor": list(CLEAN),
        "clean_anchor_rtol": report["clean_anchor_rtol"],
        "consistent": report["consistent"],
        "n_grains": int(len(bed)),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(golden, fh, indent=1)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
