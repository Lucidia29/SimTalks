"""Showcase case 3 rig (grouser wheel on sand) — physics + determinism gates.

Small-scale versions of the soil-bin rig in scripts/showcase/wheel_rig.py:
  1. mesh validity — the generated grouser wheel is a closed 2-manifold;
  2. static load equilibrium — at rest the bed carries the full wheel+slider
     weight through the M0.3 upstream feedback (T0-M6 generalized to a real
     multi-contact mesh + 3-body prismatic chain);
  3. driven-wheel smoke + bitwise determinism — fixed-slip run produces
     finite, sign-correct traction/torque, and two identical runs agree
     bitwise (the per-case determinism assertion from the showcase plan).
"""
import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "scripts", "showcase"))
import wheel_rig as WR


def _device():
    """cuda when available so the GPU gate exercises the coupled launches
    (sim + mbd share the device — the C-stream GPU-gate lesson); cpu local."""
    return "cuda" if wp.is_cuda_available() else "cpu"


# tiny soil bin shared by the physics tests (module-level cache: the pack +
# settle is the expensive part and is identical for both)
_CFG = dict(box_lo=(0.0, 0.0, -0.025), box_hi=(0.14, 0.10, 0.025),
            bed_top=0.030, r_p=0.004, dt=2.0e-5)
_WHEEL = dict(wheel_radius=0.030, wheel_width=0.024, n_grousers=8,
              grouser_h=0.006, wheel_mass=0.15, slider_mass=0.45)
_BED = {}


def _bed(dev):
    if dev not in _BED:
        _BED[dev] = WR.make_bed(_CFG["box_lo"], _CFG["box_hi"],
                                _CFG["bed_top"], _CFG["r_p"], device=dev,
                                dt=_CFG["dt"], settle_time=0.25)
    return _BED[dev]                      # (positions, jammed radius)


def _rig(dev, **kw):
    bed, r_p = _bed(dev)
    bed_top = WR.bed_surface_y(bed, r_p, (0.03, 0.11),
                               _WHEEL["wheel_width"] / 2)
    return WR.build_rig(bed, r_p, box_lo=_CFG["box_lo"],
                        box_hi=_CFG["box_hi"], bed_top=bed_top,
                        wheel_x0=0.07, device=dev, **{**_WHEEL, **kw})


def test_grouser_mesh_closed():
    """Every edge of the generated wheel mesh is shared by exactly two
    triangles — closed 2-manifold, no holes/duplicates (contact uses
    closest-point queries; an open seam would leak particles)."""
    v, f = WR.grouser_wheel_mesh(0.05, 0.04, n_grousers=12, grouser_h=0.009)
    edges = {}
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (min(a, b), max(a, b))
            edges[e] = edges.get(e, 0) + 1
    counts = np.array(list(edges.values()))
    assert (counts == 2).all(), \
        f"{(counts != 2).sum()} non-manifold edges of {len(counts)}"
    assert len(v) - len(edges) + len(f) == 2     # Euler characteristic, genus 0


def test_static_wheel_load_equilibrium():
    """Wheel at rest (omega=0, v=0): after settling, the soil carries the
    wheel+slider weight — <f_ext_y> == W through the full upstream chain —
    and the lugs bite a finite depth. The carriage weight goes to its ground
    prismatic, NOT the soil (rig isolation check)."""
    dev = _device()
    rig = _rig(dev)
    w_load = (_WHEEL["wheel_mass"] + _WHEEL["slider_mass"]) * WR.GRAV
    rec, _ = WR.run_rig(rig, _CFG["dt"], 22000, sample_every=250)
    m = rec["t"] > 0.30                          # settled window
    fy = float(np.mean(rec["fy"][m]))
    assert abs(fy - w_load) / w_load < 0.12, \
        f"soil carries {fy:.2f} N vs load {w_load:.2f} N"
    z = float(np.mean(WR.lug_sinkage(rig, rec["y_w"][m])))
    assert z > 0.3 * _CFG["r_p"], f"no bite: sinkage {z * 1e3:.2f} mm"
    assert z < 4 * rig["r_lug"], "wheel fell through the bed"
    # settled: wheel vertical velocity ~ 0, all states finite
    xs, vs = rig["sim"].get_state()
    assert np.isfinite(vs).all() and np.isfinite(rec["tau"]).all()


def _driven_run(dev, n_steps=9000):
    """Fixed-slip driven run at i=0.5; returns steady measures + raw state."""
    v_x = 0.06
    r_lug = _WHEEL["wheel_radius"] + _WHEEL["grouser_h"]
    omega = -v_x / (r_lug * (1.0 - 0.5))
    rig = _rig(dev, v_x=v_x, omega=omega)
    rec, _ = WR.run_rig(rig, _CFG["dt"], n_steps, sample_every=250)
    mbd = rig["mbd"]
    xs, vs = rig["sim"].get_state()
    st = mbd.get_state()
    return (rec, omega,
            mbd.f_ext.numpy().copy(), mbd.t_ext.numpy().copy(),
            st["x"].copy(), st["q"].copy(), xs.copy(), vs.copy())


def test_driven_wheel_traction_and_determinism():
    """Driven at 50% slip: the fed-back wrench is live and sign-correct —
    positive drawbar pull (thrust along +x), motor torque with the spin's
    sign (driving against soil drag), soil still carrying weight. Then the
    showcase determinism assertion: an identical second run is bitwise equal
    in wrench, body state, and particle state (atomic-free M0.3 gather)."""
    dev = _device()
    a = _driven_run(dev)
    rec, omega = a[0], a[1]
    m = rec["t"] > 0.10
    dp = float(np.mean(rec["fx"][m]))
    fy = float(np.mean(rec["fy"][m]))
    tau = float(np.mean(rec["tau"][m]))
    assert dp > 0.0, f"no forward thrust at 50% slip: DP={dp:.3f} N"
    assert fy > 0.0, f"soil not carrying the wheel: fy={fy:.3f} N"
    assert np.sign(tau) == np.sign(omega) and abs(tau) > 1e-4, \
        f"motor torque {tau:.4f} not driving against soil drag"
    assert np.isfinite(a[7]).all()

    b = _driven_run(dev)
    names = ("f_ext", "t_ext", "body_x", "body_q", "part_x", "part_v")
    for name, ra, rb in zip(names, a[2:], b[2:]):
        assert np.array_equal(ra, rb), f"{name} not bitwise-identical"
