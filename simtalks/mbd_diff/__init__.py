"""mbd_diff — differentiable terramechanics-calibration line (S1-prep).

S1 (this): calibratable ground/contact leaves (params), a deterministic
forward observation model (observe: leaves -> Wong traction-slip slope +
Bekker static sinkage on the case-3 single wheel), and a central-FD golden
(fd) cross-checked Codex double-blind. Gate = double-run forward determinism
+ FD consistency + Bekker/Wong signs.

S2 (later, E): the analytic given-contact-set frozen adjoint over the same
leaves, checked vs this FD golden — reusing loop_dfem/spec/D2_preresearch.md
(same frozen-set recipe; mu is the set-changing axis the memo flags).
"""
from .params import GroundParams, LEAVES, BOUNDS
from .observe import (observe, settle_bed, OBSERVABLES, EXPECTED_SIGN, CAL)
from .fd import fd_jacobian, fd_consistency, check_signs
from .diff_forward import MbdSinkageDiffForward, build_sinkage_forward

__all__ = [
    "GroundParams", "LEAVES", "BOUNDS",
    "observe", "settle_bed", "OBSERVABLES", "EXPECTED_SIGN", "CAL",
    "fd_jacobian", "fd_consistency", "check_signs",
    "MbdSinkageDiffForward", "build_sinkage_forward",
]
