"""T1-4 random close packing of monodisperse spheres.

The radius-growth packer jams near the random-close-packing limit. Reference:
Scott & Kilgour (1969) RCP = 0.634; common DEM/experiment band 0.63-0.65.
Slow (a few hundred relaxation steps over many growth macros), so kept as a
single modest-n case; this is the costliest T0/T1 unit test.
"""

import pytest

from simtalks.particle.generate import pack_box, packing_fraction


def test_t1_4_random_close_packing():
    lo, hi = (0, 0, 0), (0.1, 0.1, 0.1)
    x, r = pack_box(4000, lo, hi, target_phi=0.66, seed=1,
                    max_overlap=0.008)
    phi = packing_fraction(x, r, lo, hi)
    assert 0.62 <= phi <= 0.66, f"packing fraction {phi:.4f} not near RCP"


def test_packing_fraction_analytic_cubic():
    """Sanity: a simple-cubic lattice of touching spheres has phi = pi/6."""
    import numpy as np
    import math
    a, N = 0.02, 5
    g = (np.arange(N) + 0.5) * a              # half-cell centers, all inside
    x = np.array([[i, j, k] for i in g for j in g for k in g], dtype=float)
    phi = packing_fraction(x, a / 2, (0, 0, 0), (N * a, N * a, N * a), margin=0.0)
    assert abs(phi - math.pi / 6) < 1e-3, f"{phi:.4f} vs pi/6={math.pi/6:.4f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
