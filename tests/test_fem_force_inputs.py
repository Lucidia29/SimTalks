"""M1 input-boundary regression: reject malformed device forces before state changes."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid import FemSolid

def solid(precision):
    return FemSolid(
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        [[0, 1, 2, 3]], E=1000., nu=.25, rho=1000.,
        device="cpu", mass_precision=precision)

@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("bad", ["dtype", "short", "long", "rank"])
def test_bad_warp_force_does_not_change_state(precision, bad):
    s = solid(precision)
    dtype = wp.vec3d if precision == "float64" else wp.vec3
    expected = ValueError
    shape = (4,)
    if bad == "dtype":
        dtype = wp.vec3 if precision == "float64" else wp.vec3d
        expected = TypeError
    elif bad == "short":
        shape = (3,)
    elif bad == "long":
        shape = (5,)
    else:
        shape = (4, 1)
    force = wp.zeros(shape, dtype=dtype, device="cpu")
    before = [x.numpy().copy() for x in (s.u, s.x, s.v)]
    old_force = s.f_ext
    with pytest.raises(expected, match="f_ext"):
        s.step(1e-4, f_ext=force)
    for previous, array in zip(before, (s.u, s.x, s.v)):
        np.testing.assert_array_equal(array.numpy(), previous)
    assert s.f_ext is old_force

@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_valid_warp_force_matches_host_force_step(precision):
    a, b = solid(precision), solid(precision)
    force = np.tile([.1, -.2, .3], (4, 1))
    dtype = wp.vec3d if precision == "float64" else wp.vec3
    device_force = wp.array(force, dtype=dtype, device="cpu")
    a.step(1e-4, f_ext=device_force)
    b.step(1e-4, f_ext=force)
    for actual, expected in zip((a.u, a.x, a.v), (b.u, b.x, b.v)):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    assert a.f_ext is device_force
