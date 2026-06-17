"""Acceptance gate for the fp64 autodiff-ready static-sinkage forward
(simtalks/mbd_diff/diff_forward.py), per E_to_D_mbd_sinkage_diff_forward_spec.md
§8. The deliverable E transplants the D2-style frozen K-VJP adjoint onto.

  1. leaf read in-kernel   — the assembled force depends on the params leaf
                             (no baked float; perturbing kn changes f_wheel);
  2. tape-able assembly    — wp.Tape over assemble_contact_forces gives finite
                             params.grad with a nonzero kn component (and the
                             documented mu_r = 0 leak), + finite d/dx, d/dy_w;
  3. faithful x*           — run_to_rest reaches a TRUE force equilibrium
                             (|f_wheel| << W) at a sinkage near the production
                             static run (coarse tolerance);
  4. device-side observable— observable_sinkage() returns a wp.array;
  5. frozen set + bitwise determinism.

Heavy (settles a bed + runs the production static rig + relaxes the fp64 twin);
one relaxed forward is built per process and shared.
"""
import numpy as np
import warp as wp

from simtalks.multibody.diff import GroundParams, settle_bed, observe, CAL
from simtalks.multibody.diff.diff_forward import build_sinkage_forward


def _device():
    return "cuda" if wp.is_cuda_available() else "cpu"


_CACHE = {}


def _relaxed(dev):
    """A built + relaxed forward (requires_grad) + the production reference,
    shared across tests in a process."""
    if dev not in _CACHE:
        p = GroundParams()
        bed, r_p, bed_top = settle_bed(p, CAL, device=dev)
        ref = observe(p, bed, r_p, bed_top, CAL, dev)["sinkage_mm"]
        fwd = build_sinkage_forward(p, bed, r_p, bed_top, CAL,
                                    requires_grad=True, device=dev)
        fwd.run_to_rest(dt=4e-6, max_steps=6000)
        _CACHE[dev] = (fwd, ref)
    return _CACHE[dev]


def test_leaf_read_in_kernel():
    """The assembled wheel force depends on the params leaf -> kn is read
    in-kernel, not baked (spec §2 / §8.1)."""
    dev = _device()
    fwd, _ = _relaxed(dev)
    p0 = fwd.params.numpy().copy()
    _, fw0 = fwd.assemble_contact_forces(fwd.x, fwd.y_w, fwd.params)
    stiffer = wp.array(np.array([p0[0] * 1.5, p0[1], p0[2]]),
                       dtype=wp.float64, device=dev)
    _, fw1 = fwd.assemble_contact_forces(fwd.x, fwd.y_w, stiffer)
    assert float(fw0.numpy()[0]) != float(fw1.numpy()[0]), \
        "f_wheel unchanged when kn changes -> leaf not read in-kernel"


def test_assemble_tape_finite_grad():
    """wp.Tape over the assembly yields finite params.grad (kn nonzero; mu_r is
    the documented position-adjoint leak) + finite d/dx, d/dy_w (spec §8.2)."""
    dev = _device()
    fwd, _ = _relaxed(dev)
    x_leaf = wp.array(fwd.x.numpy(), dtype=wp.vec3d, requires_grad=True,
                      device=dev)
    yw_leaf = wp.array(fwd.y_w.numpy(), dtype=wp.float64, requires_grad=True,
                       device=dev)
    tape = wp.Tape()
    with tape:
        _, fw = fwd.assemble_contact_forces(x_leaf, yw_leaf, fwd.params)
    fw.grad = wp.array(np.array([1.0]), dtype=wp.float64, device=dev)
    tape.backward()
    pg = fwd.params.grad.numpy()
    assert np.isfinite(pg).all(), f"params.grad not finite: {pg}"
    assert pg[0] != 0.0, "d(f_wheel)/d(kn) is zero -> kn not on the tape"
    assert np.isfinite(x_leaf.grad.numpy()).all()
    assert float(yw_leaf.grad.numpy()[0]) != 0.0, "d(f_wheel)/d(y_w) zero"


def test_faithful_equilibrium():
    """run_to_rest reaches a true force equilibrium at a physical sinkage near
    the production static run (spec §8.3)."""
    dev = _device()
    fwd, ref = _relaxed(dev)
    s = fwd.sinkage_mm()
    assert 1.0 < s < 6.0, f"sinkage {s:.2f} mm unphysical"
    assert abs(float(fwd.f_wheel.numpy()[0])) < 0.05 * fwd.W, \
        "wheel not force-balanced at rest (not a true equilibrium)"
    # within a coarse band of the production observe sinkage (windowed avg vs
    # static equilibrium differ; this is the faithfulness sanity, not a match)
    assert abs(s - ref) / ref < 0.35, f"sinkage {s:.2f} vs production {ref:.2f}"


def test_observable_is_device_array():
    """observable_sinkage() terminates in a wp.array written device-side, value
    == the host sinkage (spec §5 / §8.4)."""
    dev = _device()
    fwd, _ = _relaxed(dev)
    out = fwd.observable_sinkage()
    assert isinstance(out, wp.array) and out.dtype == wp.float64
    assert abs(1e3 * float(out.numpy()[0]) - fwd.sinkage_mm()) < 1e-9


def test_frozen_set_and_determinism():
    """Frozen set exposed (wheel contacts > 0) + bitwise double-run determinism
    of x*, y_w, and the assembled wheel force (spec §8.5)."""
    dev = _device()
    p = GroundParams()
    bed, r_p, bed_top = settle_bed(p, CAL, device=dev)

    def run():
        f = build_sinkage_forward(p, bed, r_p, bed_top, CAL, device=dev)
        f.run_to_rest(dt=4e-6, max_steps=4000)
        fg, fw = f.assemble_contact_forces(f.x, f.y_w, f.params)
        return f, float(fw.numpy()[0])

    a, fwa = run()
    b, fwb = run()
    assert a.n_wheel_contacts > 0 and a.m > 0, "frozen set empty"
    assert np.array_equal(a.x.numpy(), b.x.numpy()), "x* not bitwise-identical"
    assert float(a.y_w.numpy()[0]) == float(b.y_w.numpy()[0]), "y_w differs"
    assert fwa == fwb, f"assembled f_wheel not bitwise-identical: {fwa} {fwb}"
