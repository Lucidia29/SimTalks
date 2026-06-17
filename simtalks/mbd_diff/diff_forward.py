"""DEPRECATED shim → simtalks.multibody.diff.diff_forward (Repack R4b). Removed at R5."""
from simtalks.multibody.diff import diff_forward as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
