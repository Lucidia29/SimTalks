"""DEPRECATED shim → simtalks.multibody.diff.params (Repack R4b). Removed at R5."""
import importlib as _il
_m = _il.import_module("simtalks.multibody.diff.params")

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
