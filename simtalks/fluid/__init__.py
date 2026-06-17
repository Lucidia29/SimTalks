"""simtalks.fluid — single-phase incompressible CFD core (stream C).

Standalone Cartesian-grid Navier-Stokes machinery, independent of the DEM
solver (simtalks.particle.engine) and of sim.py.  Coupling to particles (drag, P2G/G2P)
will later be attached through the FieldPlugin hook (simtalks.core.plugins);
the fluid solver itself owns its own Eulerian grids and knows nothing about
particles.

Modules
-------
poisson_gmg : geometric-multigrid solvers (2-D and 3-D, constant- and
    variable-coefficient) for the cell-centred, pure-Neumann pressure
    Poisson equation; the variable-coefficient form div(eps grad p) is
    the operator of the two-phase (porosity-weighted) projection.
mac2d : 2-D incompressible Navier-Stokes on a MAC staggered grid via
    fractional-step projection (first consumer of poisson_gmg).
mac3d : 3-D extension on the cube (lid-driven cavity geometry, selectable
    spanwise-wall condition for z-invariant cross-verification).
two_phase : porosity-weighted transient solver (Anderson-Jackson Model A,
    Patankar point-implicit drag, open-outlet column) -- the fluid side
    of unresolved CFD-DEM.
"""

from .poisson_gmg import PoissonGMG2D, PoissonGMG3D, PoissonGMGVar3D
from .mac2d import MACSolver2D
from .mac3d import MACSolver3D
from .two_phase import TwoPhaseFluid3D

__all__ = ["PoissonGMG2D", "PoissonGMG3D", "PoissonGMGVar3D",
           "MACSolver2D", "MACSolver3D", "TwoPhaseFluid3D"]
