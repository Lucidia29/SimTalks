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
"""

from .particle_fluid import UniformFlowDrag

__all__ = ["UniformFlowDrag"]
