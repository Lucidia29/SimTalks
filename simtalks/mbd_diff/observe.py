"""DEPRECATED shim → simtalks.multibody.diff.observe (Repack R4b). Removed at R5.

Uses importlib to fetch the *submodule* explicitly: the package __init__ rebinds
the name ``observe`` to the function, shadowing the submodule attribute.
"""
import importlib as _il
_m = _il.import_module("simtalks.multibody.diff.observe")

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
