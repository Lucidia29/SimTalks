"""Shim: moved to simtalks.adjoint.adjoint_dem (autonomous backlog ①, 2026-06-14).

Re-exports everything for the historical loop_agent/ gate scripts (check_G_dem).
Delete when loop*/ is cleaned up (Stage 3-A).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__),
                                                 "..", "..")))
from simtalks.adjoint import adjoint_dem as _m  # noqa: E402

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
