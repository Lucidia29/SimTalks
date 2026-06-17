"""Showcase case 3 rig — thin re-export of simtalks.multibody.diff.rig.

The rig core moved into simtalks (simtalks/mbd_diff/rig.py) so the differentiable
terramechanics-calibration line can import and drive it with varying contact
parameters. This shim keeps the showcase scripts importing `wheel_rig` working
unchanged. See simtalks/mbd_diff/rig.py for the implementation.
"""
from simtalks.multibody.diff.rig import (  # noqa: F401
    GRAV, RHO, SAND,
    particle_mass, grouser_wheel_mesh, bed_surface_y, make_bed, build_rig,
    capture_frame, run_rig, lug_sinkage,
)
