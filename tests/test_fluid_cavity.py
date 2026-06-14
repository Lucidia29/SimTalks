"""Lid-driven cavity vs Ghia, Ghia & Shin (1982) -- stage-2 CFD milestone #1.

Runs the MAC projection solver (simtalks.fluid.mac2d) to steady state at Re=100
on a 64^2 grid and checks the centreline u(y) and v(x) profiles against the
tabulated benchmark in docs/validation_data/ghia_1982_cavity.csv.

Acceptance criterion (regression guard).  The lid-driven cavity has corner
singularities at the moving lid, so different second-order schemes / corner
treatments scatter by ~1-3% in the centreline profiles and the deviation from
Ghia does NOT vanish under refinement (Ghia's 129^2 is a reference, not the
exact solution).  The defensible bar is therefore:
  * interior centreline profiles agree with Ghia within 1.2% of U_lid;
  * the recirculation extrema (u_min, v_min, v_max) match Ghia in value
    (within ~8%) and location (within ~1.5 cells);
  * the run actually reaches a steady state.
A deeper self-convergence study (32/64/128/256) lives in
scripts/cavity_ghia.py.
"""

import csv
import math
import os

import numpy as np
import pytest

from simtalks.fluid.mac2d import MACSolver2D

GHIA_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "docs", "validation_data", "ghia_1982_cavity.csv")


def _load_ghia(Re):
    uy, uv, vx, vv = [], [], [], []
    with open(GHIA_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["Re"]) != Re:
                continue
            if row["profile"] == "u_vertical":
                uy.append(float(row["coord"]))
                uv.append(float(row["value"]))
            else:
                vx.append(float(row["coord"]))
                vv.append(float(row["value"]))
    return np.array(uy), np.array(uv), np.array(vx), np.array(vv)


def _interior_maxdev(sim_coord, sim_val, ref_coord, ref_val):
    interior = (ref_coord > 1e-9) & (ref_coord < 1.0 - 1e-9)
    si = np.interp(ref_coord[interior], sim_coord, sim_val)
    return float(np.max(np.abs(si - ref_val[interior])))


@pytest.fixture(scope="module")
def cavity_re100():
    s = MACSolver2D(64, 100.0)
    info = s.run_to_steady(steady_tol=1e-6, max_steps=40000)
    yu, uu = s.centerline_u()
    xv, vv = s.centerline_v()
    return info, (yu, uu), (xv, vv)


def test_cavity_reaches_steady(cavity_re100):
    info, _, _ = cavity_re100
    assert info["residual"] < 1e-6, info
    assert info["steps"] < 40000, info


def test_cavity_centerline_profiles(cavity_re100):
    _, (yu, uu), (xv, vv) = cavity_re100
    gy, gu, gx, gv = _load_ghia(100)
    u_dev = _interior_maxdev(yu, uu, gy, gu)
    v_dev = _interior_maxdev(xv, vv, gx, gv)
    assert u_dev < 0.012, f"u centreline max dev vs Ghia = {u_dev:.4f}"
    assert v_dev < 0.012, f"v centreline max dev vs Ghia = {v_dev:.4f}"


def test_cavity_recirculation_extrema(cavity_re100):
    _, (yu, uu), (xv, vv) = cavity_re100
    # u_min along vertical centreline ~ -0.2109 @ y~0.4531 (Ghia)
    iu = int(np.argmin(uu))
    assert -0.230 < uu[iu] < -0.195, f"u_min={uu[iu]:.4f}"
    assert 0.40 < yu[iu] < 0.50, f"u_min at y={yu[iu]:.4f}"
    # v_max ~ +0.1753 @ x~0.2344 ; v_min ~ -0.2453 @ x~0.8047 (Ghia)
    ivx = int(np.argmax(vv))
    assert 0.155 < vv[ivx] < 0.195, f"v_max={vv[ivx]:.4f}"
    assert 0.19 < xv[ivx] < 0.27, f"v_max at x={xv[ivx]:.4f}"
    ivn = int(np.argmin(vv))
    assert -0.270 < vv[ivn] < -0.225, f"v_min={vv[ivn]:.4f}"
    assert 0.75 < xv[ivn] < 0.85, f"v_min at x={xv[ivn]:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
