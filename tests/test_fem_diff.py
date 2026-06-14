"""D1 forward V&V —— 可微 FEM-only 前向（simtalks.solid.fem_diff）。

锁前向 + 参数叶子 (E,ν) 的正确性：观测量 L 对 E 的 FD 梯度满足线弹性恒等式
dL/dE = −L/E（任意线弹性工况成立），符号为负（E↑→挠度↓）。伴随 vs FD 的 D1 验收
（rel<1e-3）由 A 的 gate（loop_dfem/gate/check_D1.py）在 E 的伴随接上后做。
"""
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from simtalks.solid.fem_diff import d1_scene, fem_forward, DiffFemForward

DEV = "cpu"


def _scene():
    sc = d1_scene(device=DEV)
    return sc


def test_forward_runs_and_deflects():
    sc = _scene()
    out = fem_forward(sc, (1.0e7, 0.0))
    assert out["info"]["converged"]
    assert out["L"] > 0.0                      # downward load -> positive settlement


def test_param_leaf_gradient_identity_dLdE():
    # linear elastic: u ∝ 1/E => L ∝ 1/E => dL/dE = -L/E (any load case).
    # Validates the (E,nu) wp.array leaf flows into the observable.
    sc = _scene()
    E, nu = 1.0e7, 0.0
    L = fem_forward(sc, (E, nu))["L"]
    h = E * 1e-3
    Lp = fem_forward(sc, (E + h, nu))["L"]
    Lm = fem_forward(sc, (E - h, nu))["L"]
    dLdE = (Lp - Lm) / (2 * h)
    assert dLdE < 0.0                          # stiffer => less deflection
    assert abs(dLdE - (-L / E)) / abs(L / E) < 1e-3


def test_higher_E_less_deflection():
    sc = _scene()
    L1 = fem_forward(sc, (1.0e7, 0.0))["L"]
    L2 = fem_forward(sc, (2.0e7, 0.0))["L"]
    assert L2 < L1
    assert abs(L2 - 0.5 * L1) / L1 < 1e-3       # L ∝ 1/E => halves


def test_params_leaf_is_mutable_array():
    sc = _scene()
    fem = DiffFemForward(sc["nodes"], sc["elements"], E=1e7, nu=0.0, rho=sc["rho"],
                         f_ext=sc["f_ext"], fixed_nodes=sc["fixed_nodes"], device=DEV)
    assert tuple(fem.params.numpy()) == (1e7, 0.0)
    fem.set_params(2e7, 0.1)
    assert tuple(fem.params.numpy()) == (2e7, 0.1)
