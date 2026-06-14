"""GPU bit-level determinism of the variable-coefficient GMG (report §7).

The pressure-Poisson residual norm and gauge mean are now summed in a fixed
ascending order with no float atomics, so the solver is bit-reproducible on
the GPU.  This closes the n=16 last-bit drift recorded in the platform report
(case 4b: an atomic-add reduction changed the residual at the ~1e-6 level,
which changed the outer BiCGStab iteration count between GPU and CPU).

Gates:
  * GPU<->GPU double run bit-identical (the real test runs on the GPU gate;
    on a CPU-only host it still asserts the CPU path stays bit-stable);
  * CPU<->GPU parity < 1e-12 (FMA/rounding only; CUDA-only);
  * second-order MMS accuracy is unchanged -- asserted by the now
    device-adaptive tests/test_fluid_poisson{3d,_var3d}.py.
"""

import numpy as np
import pytest
import warp as wp

from simtalks.fluid.poisson_gmg import PoissonGMGVar3D
from simtalks.fluid.two_phase import TwoPhaseFluid3D

wp.init()
_CUDA = wp.is_cuda_available()


def _device():
    return "cuda" if _CUDA else "cpu"


def _varcoeff_problem(n):
    h = 1.0 / n
    xs = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    c = 1.0 + 0.3 * np.cos(np.pi * X)
    p = np.cos(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    dpdx = -np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y) * np.cos(np.pi * Z)
    dcdx = -0.3 * np.pi * np.sin(np.pi * X)
    b = c * (-3.0 * np.pi ** 2 * p) + dcdx * dpdx
    return h, c, b


def _solve_varcoeff(n, device):
    wp.init()
    h, c, b = _varcoeff_problem(n)
    s = PoissonGMGVar3D(n, h, device=device)
    s.set_coefficients(wp.array(c, dtype=wp.float64, device=device))
    sol, info = s.solve(wp.array(b, dtype=wp.float64, device=device),
                        tol=1e-12, max_cycles=60)
    return sol.numpy().copy(), info


def test_gmg_var_double_run_bitwise():
    """Same problem, same device, twice -> bit-identical (and the same cycle
    count -- the residual norm no longer drifts the convergence decision)."""
    dev = _device()
    a, ia = _solve_varcoeff(16, dev)
    b, ib = _solve_varcoeff(16, dev)
    assert ia["cycles"] == ib["cycles"], (ia["cycles"], ib["cycles"])
    assert np.array_equal(a, b), float(np.abs(a - b).max())


@pytest.mark.skipif(not _CUDA, reason="CPU/GPU parity needs CUDA")
def test_gmg_var_cpu_gpu_parity():
    cpu, _ = _solve_varcoeff(16, "cpu")
    gpu, _ = _solve_varcoeff(16, "cuda")
    rel = float(np.abs(cpu - gpu).max() / (np.abs(cpu).max() + 1e-300))
    assert rel < 1e-12, rel


def _two_phase_run(n, device, steps=40):
    wp.init()
    # the proven-stable smooth-slab config (a tanh bed, eps=0.45 in the
    # middle third) -- exercises the variable-coefficient projection without
    # a discontinuity; same shape as the case-2 / T0-15 setups
    f = TwoPhaseFluid3D(n, 1.0, 1000.0, 1e-3, 5e-4, u_superficial=0.002,
                        g=9.81, device=device)
    yc = (np.arange(n) + 0.5) * f.h
    w = 0.1
    slab = 0.5 * (np.tanh((yc - 0.25) / w) - np.tanh((yc - 0.75) / w))
    eps_y = 1.0 - (1.0 - 0.45) * slab
    eps = np.broadcast_to(eps_y[None, :, None], (n, n, n)).copy()
    f.set_porosity(eps)
    for _ in range(steps):
        f.step()
    return f.v.numpy().copy(), f.p.numpy().copy()


def test_two_phase_double_run_bitwise():
    """End-to-end §7 closure: the two-phase solver (PoissonGMGVar3D inside,
    n=16 -- the configuration that drifted on GPU) is now bit-reproducible."""
    dev = _device()
    v1, p1 = _two_phase_run(16, dev)
    v2, p2 = _two_phase_run(16, dev)
    assert np.array_equal(v1, v2), float(np.abs(v1 - v2).max())
    assert np.array_equal(p1, p2), float(np.abs(p1 - p2).max())


@pytest.mark.skipif(not _CUDA, reason="CPU/GPU parity needs CUDA")
def test_two_phase_cpu_gpu_parity():
    vc, pc = _two_phase_run(16, "cpu")
    vg, pg = _two_phase_run(16, "cuda")
    rel_v = float(np.abs(vc - vg).max() / (np.abs(vc).max() + 1e-300))
    rel_p = float(np.abs(pc - pg).max() / (np.abs(pc).max() + 1e-300))
    assert rel_v < 1e-12 and rel_p < 1e-12, (rel_v, rel_p)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
