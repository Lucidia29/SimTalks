"""DEPRECATED shim → simtalks.multibody.diff.diff_forward (Repack R4b). Removed at R5."""
import importlib as _il
_m = _il.import_module("simtalks.multibody.diff.diff_forward")

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
