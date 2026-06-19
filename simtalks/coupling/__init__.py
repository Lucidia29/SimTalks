"""simtalks.coupling — particle <-> field coupling layer (streams C & D).

First-class home for cross-physics force exchange, per the platform
architecture (docs/ARCHITECTURE.md).  Couplings attach to a DEMSolver through
the FieldPlugin hook (simtalks.core.plugins) and own no solver state beyond
their exchange fields.

Modules
-------
particle_fluid : fluid -> particle force coupling (stream C).  v1 one-way
    drag + buoyancy from a prescribed uniform flow (rung #2: single-sphere
    terminal velocity); the Eulerian MAC solver hookup is the next rung.
porous_drag : quasi-1D packed/fluidised-bed drag (stream C, rung #3: Ergun
    pressure drop) -- the first P2G porosity / G2P drag / momentum-sink
    back-reaction data path, on slab cells along one axis.
fluid_dem : two-way unresolved CFD-DEM (stream C, rung #4 / MVP closure):
    3-D hash-grid-gather P2G feeding the two-phase fluid solver, subcycled
    fluid stepping, G2P drag + pressure-gradient force back onto the
    particles.
particle_mbd : particle <-> rigid-body (MBD) coupling (stream D); imported
    directly by its consumers, not re-exported here.
particle_fem : particle <-> deformable-FEM coupling (stream S / feat/solid);
    one-way consistent nodal loads + two-way owned-mesh writeback (FemCoupler).
    Imported directly by its consumers, not re-exported here (same convention
    as particle_mbd).
"""

from .particle_fluid import UniformFlowDrag
from .porous_drag import PorousDrag1D
from .fluid_dem import FluidDEMCoupling

__all__ = ["UniformFlowDrag", "PorousDrag1D", "FluidDEMCoupling"]
