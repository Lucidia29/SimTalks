"""Differentiable adjoint backends for the calibration families.

Moved into the package 2026-06-14 (autonomous backlog ①) from the scratch
`loop*/work/` dirs so the shipped package no longer sys.path-injects external
directories at runtime (BACKLOG g).  Each backend drives an in-package
differentiable forward and returns the family's gradient:

  - adjoint_steady : fluidbed_excess_dp (steady fixed-point, BiCGStab) + adjoint_step
  - adjoint_fem    : fem_deflection     (symmetric-K CG / IFT)
  - adjoint_dem    : dem_repose         (windowed pathwise ensemble)
  - adjoint_mbd    : mbd_sinkage        (given-contact-set IFT, v0 kn)

`simtalks.calibration` imports these directly (no sys.path manipulation).
"""
