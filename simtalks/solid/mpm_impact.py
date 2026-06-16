"""Explicit-dynamics impact solver (MPM) — Phase-0 MVP.

See docs/MPM_PLAN.md. Target: high-speed impact / projectile penetration into
continuous media via the Material Point Method (explicit APIC/MLS-MPM + damage
material points + multi-material grid contact).

Phase-0 (this file): an explicit MLS-MPM (Hu et al. 2018) with APIC transfer on a
regular grid + a Neo-Hookean elastic constitutive, in NVIDIA Warp. Validated by
tests/test_mpm_impact.py: momentum conservation (uniform translation), elastic
dilatational wave speed ~ sqrt((lambda+2mu)/rho), and the single-point J2 golden.
Plasticity (j2_radial_return) / damage / multi-material contact are the next
phases (docs/MPM_PLAN.md); the J2 NumPy golden here is the reference the Warp
constitutive will reproduce.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass(frozen=True)
class MpmMaterial:
    """Isotropic elastic(-plastic) material. yield_stress=None -> elastic only."""
    density: float          # rho [kg/m^3]
    youngs: float           # E [Pa]
    poisson: float          # nu
    yield_stress: float | None = None   # sigma_y [Pa] (von Mises), None = elastic

    @property
    def lame_mu(self) -> float:
        """Shear modulus G = E / (2(1+nu))."""
        return self.youngs / (2.0 * (1.0 + self.poisson))

    @property
    def lame_lambda(self) -> float:
        """Lamé's first parameter lambda = E nu / ((1+nu)(1-2nu))."""
        nu = self.poisson
        return self.youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def p_wave_speed(self) -> float:
        """Longitudinal (P-) wave speed c = sqrt((lambda + 2 mu) / rho).
        Sets the CFL bound dt <= CFL * h / c for the explicit MPM update."""
        return float(np.sqrt((self.lame_lambda + 2.0 * self.lame_mu) / self.density))


def j2_radial_return(sigma_trial: np.ndarray, yield_stress: float):
    """Von-Mises (J2) PERFECT-plasticity radial return of a trial stress tensor.

    sigma_trial: (3,3) symmetric Cauchy stress from the elastic predictor.
    Returns (sigma, dgamma): the returned stress and the (scalar) plastic
    multiplier proxy ||s_trial - s|| / (2 mu) is NOT computed here (perfect
    plasticity, no hardening); dgamma is the deviatoric over-stress fraction
    that was shed, a non-negative measure of plastic activity (0 if elastic).

    The volumetric part is unchanged; the deviator is scaled to the yield
    surface s <- s * sigma_y / sigma_vm when sigma_vm > sigma_y. This is the
    canonical radial return and is the NumPy golden the Warp kernel must match.
    """
    s = sigma_trial - np.trace(sigma_trial) / 3.0 * np.eye(3)
    s_norm = float(np.sqrt(np.tensordot(s, s)))            # ||s|| (Frobenius)
    sigma_vm = float(np.sqrt(1.5) * s_norm)                # von Mises = sqrt(3/2) ||s||
    if sigma_vm <= yield_stress or s_norm == 0.0:
        return sigma_trial.copy(), 0.0
    scale = yield_stress / sigma_vm
    sigma = (np.trace(sigma_trial) / 3.0 * np.eye(3)) + scale * s
    dgamma = (sigma_vm - yield_stress) / yield_stress      # shed over-stress fraction
    return sigma, dgamma


@wp.func
def _quad_weights(fx: float):
    """Quadratic B-spline weights for the 3 nodes nearest a 1D coord whose
    fractional offset from the base node is fx in [0.5, 1.5)."""
    a = 1.5 - fx
    b = fx - 1.0
    c = fx - 0.5
    return wp.vec3(0.5 * a * a, 0.75 - b * b, 0.5 * c * c)


@wp.kernel
def _mpm_zero_grid(grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    grid_m[i] = 0.0
    grid_v[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _mpm_p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
             C: wp.array(dtype=wp.mat33), F: wp.array(dtype=wp.mat33),
             mass: wp.array(dtype=float), vol0: wp.array(dtype=float),
             grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3),
             mu: float, lam: float, dt: float, inv_dx: float, dx: float,
             lo: wp.vec3, nx: int, ny: int, nz: int):
    p = wp.tid()
    Xp = (x[p] - lo) * inv_dx
    bx = int(wp.floor(Xp[0] - 0.5))
    by = int(wp.floor(Xp[1] - 0.5))
    bz = int(wp.floor(Xp[2] - 0.5))
    fx = Xp - wp.vec3(float(bx), float(by), float(bz))
    wx = _quad_weights(fx[0])
    wy = _quad_weights(fx[1])
    wz = _quad_weights(fx[2])

    eye = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    Fp = (eye + dt * C[p]) * F[p]            # update deformation gradient
    F[p] = Fp
    # clamp J before log: under high-speed impact / large dt an element can
    # invert (J<=0 -> NaN). Phase-0 elastic stays J~1 so this is inert here; a
    # real inversion handler (dt cut / singular-value clamp / Fe-Fp split) is a
    # later-phase task (Codex review).
    J = wp.max(wp.determinant(Fp), 1.0e-6)
    bmat = Fp * wp.transpose(Fp)             # left Cauchy-Green b = F F^T
    tau = mu * (bmat - eye) + (lam * wp.log(J)) * eye   # Neo-Hookean Kirchhoff
    Dinv = 4.0 * inv_dx * inv_dx
    affine = (-dt * vol0[p] * Dinv) * tau + mass[p] * C[p]
    mv = mass[p] * v[p]

    for i in range(3):
        for j in range(3):
            for k in range(3):
                ni = bx + i
                nj = by + j
                nk = bz + k
                if ni >= 0 and ni < nx and nj >= 0 and nj < ny and nk >= 0 and nk < nz:
                    wt = wx[i] * wy[j] * wz[k]
                    dpos = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                    idx = (ni * ny + nj) * nz + nk
                    wp.atomic_add(grid_m, idx, wt * mass[p])
                    wp.atomic_add(grid_v, idx, wt * (mv + affine * dpos))


@wp.kernel
def _mpm_grid_update(grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3),
                     gravity: wp.vec3, dt: float):
    i = wp.tid()
    m = grid_m[i]
    if m > 0.0:
        grid_v[i] = grid_v[i] / m + dt * gravity   # momentum -> velocity + g
    else:
        grid_v[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def _mpm_g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
            C: wp.array(dtype=wp.mat33), grid_v: wp.array(dtype=wp.vec3),
            dt: float, inv_dx: float, dx: float,
            lo: wp.vec3, nx: int, ny: int, nz: int):
    p = wp.tid()
    Xp = (x[p] - lo) * inv_dx
    bx = int(wp.floor(Xp[0] - 0.5))
    by = int(wp.floor(Xp[1] - 0.5))
    bz = int(wp.floor(Xp[2] - 0.5))
    fx = Xp - wp.vec3(float(bx), float(by), float(bz))
    wx = _quad_weights(fx[0])
    wy = _quad_weights(fx[1])
    wz = _quad_weights(fx[2])

    new_v = wp.vec3(0.0, 0.0, 0.0)
    new_C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    Dinv = 4.0 * inv_dx * inv_dx
    for i in range(3):
        for j in range(3):
            for k in range(3):
                ni = bx + i
                nj = by + j
                nk = bz + k
                if ni >= 0 and ni < nx and nj >= 0 and nj < ny and nk >= 0 and nk < nz:
                    wt = wx[i] * wy[j] * wz[k]
                    dpos = (wp.vec3(float(i), float(j), float(k)) - fx) * dx
                    gv = grid_v[(ni * ny + nj) * nz + nk]
                    new_v = new_v + wt * gv
                    new_C = new_C + (Dinv * wt) * wp.outer(gv, dpos)
    v[p] = new_v
    C[p] = new_C
    x[p] = x[p] + dt * new_v


class MpmImpact:
    """Explicit MLS-MPM (APIC) elastic impact solver (Phase-0 MVP).

    Pipeline per step: zero grid -> P2G (scatter mass/momentum + Neo-Hookean
    stress as the affine force; F is updated HERE from the previous step's C) ->
    grid update (momentum->velocity + gravity) -> G2P (gather velocity + APIC
    affine C, advect x). Gates in tests/test_mpm_impact.py.

    LIMITATION (Codex review): P2G/G2P skip out-of-grid nodes, so a particle
    within ~1.5 cells of a domain edge loses partition-of-unity -> silent mass/
    momentum loss. Keep particles full-stencil (call check_bounds()); ghost cells
    + grid BC/contact are a later phase. Plasticity/damage/contact: later phases.
    """

    def __init__(self, material: MpmMaterial, grid_dims, cell_size: float,
                 origin=(0.0, 0.0, 0.0), gravity=(0.0, 0.0, 0.0),
                 cfl: float = 0.3, device=None):
        self.material = material
        self.h = float(cell_size)
        self.inv_dx = 1.0 / self.h
        self.cfl = float(cfl)
        self.device = wp.get_device(device)
        self.nx, self.ny, self.nz = (int(grid_dims[0]), int(grid_dims[1]),
                                     int(grid_dims[2]))
        self.lo = tuple(float(o) for o in origin)
        self.gravity = tuple(float(g) for g in gravity)
        n_nodes = self.nx * self.ny * self.nz
        self._grid_m = wp.zeros(n_nodes, dtype=float, device=self.device)
        self._grid_v = wp.zeros(n_nodes, dtype=wp.vec3, device=self.device)
        # particles (filled by seed_block)
        self.n = 0
        self.x = self.v = self.C = self.F = self.mass = self.vol0 = None

    @property
    def dt_cfl(self) -> float:
        """Stable explicit timestep dt = cfl * h / c."""
        return self.cfl * self.h / self.material.p_wave_speed

    def seed_block(self, lo, hi, ppc_axis: int = 2, velocity=None):
        """Fill [lo,hi] with a lattice of material points, ppc_axis per cell per
        axis (ppc_axis=2 -> 8 points/cell). velocity: (3,) uniform, or an
        (n,3)-callable f(positions)->velocities, or None (rest)."""
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        sp = self.h / ppc_axis
        axes = [np.arange(lo[d] + 0.5 * sp, hi[d], sp) for d in range(3)]
        gx, gy, gz = np.meshgrid(*axes, indexing="ij")
        pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        n = len(pos)
        vol_p = sp ** 3
        m_p = self.material.density * vol_p
        if velocity is None:
            vel = np.zeros((n, 3))
        elif callable(velocity):
            vel = np.asarray(velocity(pos), float).reshape(n, 3)
        else:
            vel = np.tile(np.asarray(velocity, float), (n, 1))
        dev = self.device
        eye = np.tile(np.eye(3), (n, 1, 1))
        self.n = n
        self.x = wp.array(pos, dtype=wp.vec3, device=dev)
        self.v = wp.array(vel, dtype=wp.vec3, device=dev)
        self.C = wp.zeros(n, dtype=wp.mat33, device=dev)
        self.F = wp.array(eye, dtype=wp.mat33, device=dev)
        self.mass = wp.full(n, float(m_p), dtype=float, device=dev)
        self.vol0 = wp.full(n, float(vol_p), dtype=float, device=dev)

    def step(self, dt: float):
        mu = float(self.material.lame_mu)
        lam = float(self.material.lame_lambda)
        lo = wp.vec3(*self.lo)
        wp.launch(_mpm_zero_grid, dim=self._grid_m.shape[0],
                  inputs=[self._grid_m, self._grid_v], device=self.device)
        wp.launch(_mpm_p2g, dim=self.n,
                  inputs=[self.x, self.v, self.C, self.F, self.mass, self.vol0,
                          self._grid_m, self._grid_v, mu, lam, float(dt),
                          self.inv_dx, self.h, lo, self.nx, self.ny, self.nz],
                  device=self.device)
        wp.launch(_mpm_grid_update, dim=self._grid_m.shape[0],
                  inputs=[self._grid_m, self._grid_v, wp.vec3(*self.gravity),
                          float(dt)], device=self.device)
        wp.launch(_mpm_g2p, dim=self.n,
                  inputs=[self.x, self.v, self.C, self._grid_v, float(dt),
                          self.inv_dx, self.h, lo, self.nx, self.ny, self.nz],
                  device=self.device)

    def check_bounds(self):
        """Fail loud if any particle has drifted within the boundary band where
        the 3x3x3 stencil leaves the grid (silent mass/momentum loss, see class
        doc). Cheap host check; call after stepping when conservation matters."""
        x = self.x.numpy()
        lo = np.asarray(self.lo)
        safe_lo = lo + 0.5 * self.h
        safe_hi = lo + (np.array([self.nx, self.ny, self.nz]) - 1.5) * self.h
        if (x < safe_lo).any() or (x >= safe_hi).any():
            raise RuntimeError(
                "MPM particle entered the boundary band (full 3x3x3 stencil "
                "leaves the grid -> conservation broken). Enlarge the grid / add "
                "ghost cells / implement grid BCs before relying on this run.")

    # -- diagnostics (host) -------------------------------------------------
    def total_mass(self) -> float:
        return float(self.mass.numpy().sum())

    def total_momentum(self) -> np.ndarray:
        return (self.mass.numpy()[:, None] * self.v.numpy()).sum(axis=0)

    def kinetic_energy(self) -> float:
        v = self.v.numpy()
        return float(0.5 * (self.mass.numpy() * (v * v).sum(axis=1)).sum())

    def positions(self) -> np.ndarray:
        return self.x.numpy()

    def velocities(self) -> np.ndarray:
        return self.v.numpy()
