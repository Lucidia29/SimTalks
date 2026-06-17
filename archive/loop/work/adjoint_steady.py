"""Shim: moved to simtalks.adjoint.adjoint_steady (autonomous backlog ①, 2026-06-14).

Re-exports everything for the historical loop*/ gate scripts (check_L2b,
case4b_invert, check_G0). Delete when loop*/ is cleaned up (Stage 3-A).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                 "..", "..")))
from simtalks.adjoint import adjoint_steady as _m  # noqa: E402

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
