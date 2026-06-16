"""DEPRECATED shim → simtalks.inverse (Repack R2, 2026-06-16).

Kept so existing ``from simtalks.calibration import ...`` imports keep working.
Prefer ``from simtalks.inverse import CalibrationSpec, run_calibration``.
Removed at Repack R5. (Class CalibrationSpec → InverseSpec rename is a separate
follow-up; only the module moved here.)
"""
from simtalks import inverse as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
