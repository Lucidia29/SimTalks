"""Quasi-1D porous (packed/fluidised bed) drag coupling (stream C, rung #3).

The first real two-way data path of the CFD-DEM ladder, on a 1-D column of
slab cells along one axis:

    P2G   particle volumes -> per-slab porosity eps_j        (centroid method)
    G2P   slab interstitial velocity u_j = u_s/eps_j -> per-particle drag
    G2P'  drag reaction accumulated back into a per-slab momentum sink S_j

The fluid itself is still *prescribed* (constant superficial velocity u_s, the
steady incompressible 1-D continuity solution); replacing it with the MAC
solver is the next rung -- the exchange fields built here (eps, sink) are
exactly what that solver consumes.

Drag closure (Gidaspow): interphase momentum-exchange coefficient

    eps < 0.8 (dense, Ergun-based):
        beta = 150 (1-eps)^2 mu / (eps d^2) + 1.75 (1-eps) rho_f |u_rel| / d
    eps >= 0.8 (dilute, Wen & Yu):
        beta = 0.75 Cd eps (1-eps) rho_f |u_rel| / d * eps^-2.65,
        Cd = 24/Re (1 + 0.15 Re^0.687),  Re = eps rho_f d |u_rel| / mu

per-particle force F_i = beta * V_p / (1-eps_j) * (u_j - v_i), so that the
slab sum S_j = sum_i F_i / V_cell = beta * u_rel recovers the continuum drag
density, and the steady fluid momentum balance  eps dp/dx = -S  integrates to
the Ergun pressure drop exactly (the verification of T0-14).

Independent implementation from public literature:
  - Ergun, Chem. Eng. Prog. 48 (1952): packed-bed pressure drop;
  - Wen & Yu, Chem. Eng. Prog. Symp. Ser. 62 (1966): dilute correction;
  - Gidaspow, *Multiphase Flow and Fluidization* (1994): the eps<0.8 switch
    combining both;
  - Anderson & Jackson, I&EC Fund. 6 (1967): locally-averaged two-fluid
    momentum balance (the eps grad-p form used for the pressure profile);
  - particle-centroid porosity mapping: standard in unresolved CFD-DEM
    (see e.g. the reviews of Zhu et al., Chem. Eng. Sci. 62 (2007)).
  # provenance: see register #28

Scope v1 (documented limits):
  - quasi-1D: porosity/velocity/sink vary along ONE axis only (slab cells);
    full 3-D P2G with cell-overlap volume splitting is the 3-D rung.
  - centroid method: a particle's whole volume lands in the slab containing
    its centre; choose slab thickness >= particle diameter or porosity is
    noisy at slab boundaries.
  - prescribed steady superficial velocity (no fluid solve, no transient).
  - the Gidaspow eps=0.8 switch is a hard branch on the (quasi-static)
    porosity field: the closure is continuous in magnitude scale but has a
    known kink; E-stream note -- the branch is data-dependent but on a
    slowly-varying field, and a published smooth stitch (Lu & Gidaspow 2003)
    can replace it when the differentiable path needs it.

E-stream G-rules applied from birth (same review fixes as particle_fluid):
  - G-2: closure coefficients (150, 1.75, SN pair, 2.65, 0.44) and fluid
    parameters (mu_f, rho_f, u_s) live in one wp.array block -- these are
    exactly the leaves a drag-closure calibration (PoC-3) optimises;
  - G-4: |u_rel| enters the inertial/Wen-Yu terms through a SPEED_FLOOR
    guard so the reverse-mode adjoint of wp.length at u_rel = 0 (0/0) and
    of Re^0.687 at Re = 0 (inf * 0) cannot produce NaN; eps is clamped
    >= eps_min so pow(eps, -2.65) and the (1-eps) division stay regular.
  - porosity is clamped to [eps_min, 1]; clamps are COUNTED and exposed via
    ``clamp_count()`` -- never silent (ISSUES I-3 discipline).

Usage (frozen bed):

    sim.set_state(x=..., flags=[FIX_TRANSLATION | FIX_ROTATION] * n)
    bed = PorousDrag1D(axis=1, n_cells=10, lo=0.0, hi=H, area=A,
                       rho_f=1000.0, mu_f=1e-3, u_superficial=0.01)
    sim.attach_plugin(bed)
    sim.step(dt)
    bed.porosity()        # per-slab eps_j
    bed.pressure_drop()   # integrated Delta-p over the column
"""

import numpy as np
import warp as wp

from ..core.plugins import FieldPlugin
from ..particle.engine import INACTIVE
from .particle_fluid import SPEED_FLOOR

# parameter-block layout (G-2: calibratable closure leaves in one wp.array)
_P_ERGUN_VISC = 0   # Ergun viscous coefficient (150)
_P_ERGUN_INER = 1   # Ergun inertial coefficient (1.75)
_P_SN_A = 2         # Schiller-Naumann coefficient (0.15)
_P_SN_B = 3         # Schiller-Naumann exponent (0.687)
_P_WY_EXP = 4       # Wen-Yu voidage exponent (2.65)
_P_CD_NEWTON = 5    # Newton-regime drag coefficient (0.44)
_P_MU = 6           # fluid dynamic viscosity
_P_RHO = 7          # fluid density
_P_US = 8           # superficial velocity


@wp.kernel
def _p2g_solid_volume(
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    solid: wp.array(dtype=float),
    axdir: wp.vec3,
    lo: float,
    inv_dx: float,
    n_cells: int,
):
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        return
    c = (wp.dot(x[i], axdir) - lo) * inv_dx
    j = int(wp.floor(c))
    if j < 0:
        j = 0
    if j > n_cells - 1:
        j = n_cells - 1
    r = radius[i]
    vol = (4.0 / 3.0) * 3.14159265358979 * r * r * r
    wp.atomic_add(solid, j, vol)


@wp.kernel
def _finalize_porosity(
    solid: wp.array(dtype=float),
    eps: wp.array(dtype=float),
    inv_vcell: float,
    eps_min: float,
    clamped: wp.array(dtype=wp.int32),
):
    j = wp.tid()
    e = 1.0 - solid[j] * inv_vcell
    if e < eps_min:
        e = eps_min
        wp.atomic_add(clamped, 0, 1)
    if e > 1.0:
        e = 1.0
    eps[j] = e


@wp.kernel
def _porous_drag(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    eps: wp.array(dtype=float),
    f: wp.array(dtype=wp.vec3),
    sink: wp.array(dtype=float),
    axdir: wp.vec3,
    lo: float,
    inv_dx: float,
    n_cells: int,
    params: wp.array(dtype=float),
):
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        return
    c = (wp.dot(x[i], axdir) - lo) * inv_dx
    j = int(wp.floor(c))
    if j < 0:
        j = 0
    if j > n_cells - 1:
        j = n_cells - 1

    mu_f = params[6]
    rho_f = params[7]
    u_s = params[8]

    e = eps[j]
    r = radius[i]
    d = 2.0 * r
    pi = 3.14159265358979

    # interstitial fluid velocity in this slab (along the bed axis)
    uf = axdir * (u_s / e)
    urel = uf - v[i]
    # G-4: |u_rel| only ever enters through the floored value, cutting the
    # 0/0 adjoint of wp.length and the inf adjoint of Re^0.687 at rest
    speed = wp.max(wp.length(urel), SPEED_FLOOR)

    # Gidaspow PER-PARTICLE coefficient betaF = beta/(1-eps) in the
    # multiplicative form: beta carries a (1-eps) factor in both branches,
    # so the quotient is algebraically division-free.  No (1-eps)
    # denominator survives anywhere (G-6: in the dilute limit eps -> 1 the
    # old beta/(1-eps) reconstruction is 0/0 -- fine forward under a
    # floor, but the adjoint of the floored division is garbage exactly
    # where fluidised beds operate).
    betaf = float(0.0)
    re = e * rho_f * d * speed / mu_f
    if e < 0.8:
        betaf = (params[0] * (1.0 - e) * mu_f / (e * d * d)
                 + params[1] * rho_f * speed / d)
    elif re < 1000.0:
        # pre-cancelled Wen-Yu (E-INFO-2): 0.75*(24/re)*rho_f*speed/d -> 18
        # mu/d^2, so the 24/re * speed cancellation never forms in fp32
        betaf = (18.0 * mu_f / (d * d)
                 * (1.0 + params[2] * wp.pow(re, params[3]))
                 * wp.pow(e, -params[4]))
    else:
        betaf = 0.75 * params[5] * e * rho_f * speed / d * wp.pow(e, -params[4])

    vol = (4.0 / 3.0) * pi * r * r * r
    fd = (betaf * vol) * urel

    f[i] = f[i] + fd
    # equal-and-opposite reaction on the fluid: per-slab momentum sink
    # along the bed axis [N] (divide by V_cell for density)
    wp.atomic_add(sink, j, wp.dot(fd, axdir))


class PorousDrag1D(FieldPlugin):
    """Quasi-1D packed/fluidised-bed drag through the FieldPlugin hook.

    Parameters
    ----------
    axis : int
        Bed axis (0=x, 1=y, 2=z); porosity and flow vary along it.
    n_cells : int
        Number of slab cells between ``lo`` and ``hi``.
    lo, hi : float
        Column extent along ``axis`` [m].
    area : float
        Bed cross-section normal to ``axis`` [m^2] (for cell volumes).
    rho_f, mu_f : float
        Fluid density [kg/m^3] and dynamic viscosity [Pa s].
    u_superficial : float
        Prescribed superficial velocity along ``axis`` [m/s] (positive =
        flowing toward +axis).
    eps_min : float
        Porosity clamp floor (clamps are counted, never silent).
    """

    name = "porous_drag_1d"

    def __init__(self, axis, n_cells, lo, hi, area, rho_f, mu_f,
                 u_superficial, eps_min=0.05):
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0/1/2, got {axis}")
        if n_cells < 1 or hi <= lo or area <= 0.0:
            raise ValueError("need n_cells >= 1, hi > lo, area > 0")
        if rho_f <= 0.0 or mu_f <= 0.0:
            raise ValueError("rho_f and mu_f must be positive")
        self.axis = int(axis)
        self.n_cells = int(n_cells)
        self.lo = float(lo)
        self.hi = float(hi)
        self.area = float(area)
        self.rho_f = float(rho_f)
        self.mu_f = float(mu_f)
        self.u_s = float(u_superficial)
        self.eps_min = float(eps_min)
        self.dx = (self.hi - self.lo) / self.n_cells
        self.v_cell = self.area * self.dx
        ax = [0.0, 0.0, 0.0]
        ax[self.axis] = 1.0
        self._axdir = wp.vec3(*ax)

    def register_fields(self, sim):
        dev = sim.device
        self._solid = wp.zeros(self.n_cells, dtype=float, device=dev)
        self._eps = wp.zeros(self.n_cells, dtype=float, device=dev)
        self._sink = wp.zeros(self.n_cells, dtype=float, device=dev)
        self._clamped = wp.zeros(1, dtype=wp.int32, device=dev)
        # G-2: calibratable closure/fluid parameter block; layout in _P_*
        self.params = wp.array(
            [150.0, 1.75, 0.15, 0.687, 2.65, 0.44,
             self.mu_f, self.rho_f, self.u_s],
            dtype=float, device=dev)

    def post_force(self, sim, dt):
        self._solid.zero_()
        self._sink.zero_()
        wp.launch(_p2g_solid_volume, dim=sim.n,
                  inputs=[sim.x, sim.radius, sim.flags, self._solid,
                          self._axdir, self.lo, 1.0 / self.dx, self.n_cells],
                  device=sim.device)
        wp.launch(_finalize_porosity, dim=self.n_cells,
                  inputs=[self._solid, self._eps, 1.0 / self.v_cell,
                          self.eps_min, self._clamped],
                  device=sim.device)
        wp.launch(_porous_drag, dim=sim.n,
                  inputs=[sim.x, sim.v, sim.radius, sim.flags, self._eps,
                          sim.f, self._sink, self._axdir, self.lo,
                          1.0 / self.dx, self.n_cells, self.params],
                  device=sim.device)

    # -- diagnostics (host side, outside the step loop) --------------------
    def porosity(self):
        """Per-slab porosity eps_j from the last step (numpy)."""
        return self._eps.numpy()

    def momentum_sink(self):
        """Per-slab drag density S_j [N/m^3] along the bed axis (numpy)."""
        return self._sink.numpy() / self.v_cell

    def pressure_profile(self):
        """Cumulative pressure drop at slab faces [Pa]: integrates the
        steady locally-averaged momentum balance eps dp/dx = -S."""
        s = self.momentum_sink()
        eps = self.porosity()
        dp = s / eps * self.dx                  # per-slab pressure drop
        return np.concatenate([[0.0], np.cumsum(dp)])

    def pressure_drop(self):
        """Total pressure drop over the column [Pa] (inlet minus outlet)."""
        return float(self.pressure_profile()[-1])

    def clamp_count(self):
        """Number of porosity clamps since attach (should be 0 for a
        well-resolved bed; nonzero means slabs thinner than the packing
        allows -- loud, never silent)."""
        return int(self._clamped.numpy()[0])
