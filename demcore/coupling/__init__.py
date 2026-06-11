"""demcore.coupling — particle <-> field coupling layer (stream C).

First-class home for cross-physics force exchange, per the platform
architecture (docs/ARCHITECTURE.md).  Couplings attach to a DemSim through
the FieldPlugin hook (demcore.core.plugins) and own no solver state beyond
their exchange fields.

Modules
-------
particle_fluid : fluid -> particle force coupling.  v1 is one-way drag +
    buoyancy from a prescribed uniform flow (V&V rung #2: single-sphere
    terminal velocity); the Eulerian MAC solver hookup (P2G/G2P, two-way)
    is the next rung.
porous_drag : quasi-1D packed/fluidised-bed drag (V&V rung #3: Ergun
    pressure drop) -- the first P2G porosity / G2P drag / momentum-sink
    back-reaction data path, on slab cells along one axis.
"""

from .particle_fluid import UniformFlowDrag
from .porous_drag import PorousDrag1D

__all__ = ["UniformFlowDrag", "PorousDrag1D"]
