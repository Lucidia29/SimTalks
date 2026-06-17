"""DEPRECATED shim → simtalks.multibody.diff.params (Repack R4b). Removed at R5."""
from simtalks.multibody.diff import params as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
