"""demcore.fluid — single-phase incompressible CFD core (stream C).

Standalone Cartesian-grid Navier-Stokes machinery, independent of the DEM
solver (demcore.sim) and of sim.py.  Coupling to particles (drag, P2G/G2P)
will later be attached through the FieldPlugin hook (demcore.core.plugins);
the fluid solver itself owns its own Eulerian grids and knows nothing about
particles.

Modules
-------
poisson_gmg : geometric-multigrid solver for the cell-centred, pure-Neumann
    pressure Poisson equation that arises in the fractional-step projection.
mac2d : 2-D incompressible Navier-Stokes on a MAC staggered grid via
    fractional-step projection (first consumer of poisson_gmg).
"""

from .poisson_gmg import PoissonGMG2D
from .mac2d import MACSolver2D

__all__ = ["PoissonGMG2D", "MACSolver2D"]
