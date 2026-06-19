"""Fluid -> particle drag + buoyancy coupling (stream C, v1: one-way).

A FieldPlugin that adds the hydrodynamic force from a *prescribed uniform
flow* onto every active particle at the post_force hook:

    F = 3 pi mu d (u_f - u_p) * phi(Re_p)      drag
      - rho_f V_p g                            buoyancy (optional)

with the per-particle Reynolds number Re_p = rho_f d |u_f - u_p| / mu and

    phi = 1                                    law="stokes"
    phi = 1 + 0.15 Re_p^0.687                  law="schiller-naumann"

Independent implementation from public literature:
  - Stokes drag: Stokes (1851); standard form, exact for Re -> 0.
  - Schiller & Naumann correlation: Schiller & Naumann, Z. Ver. Dtsch.
    Ing. 77 (1933), as standardised in Clift, Grace & Weber, *Bubbles,
    Drops and Particles* (1978); valid to Re ~ 800.
  - Buoyancy as -rho_f V_p g: hydrostatic pressure-gradient force of a
    quiescent fluid (Anderson & Jackson 1967 set-II decomposition reduces
    to exactly this when the fluid is uniform and static).
  # provenance: see register #27

Scope v1 (documented limits):
  - one-way: particles feel the fluid; the fluid field is prescribed and
    does not respond.  Two-way coupling to the MAC solver (volume-fraction
    P2G, drag G2P back-reaction) is the next rung.
  - uniform steady fluid velocity; no interpolation, no velocity gradients
    (hence no Saffman lift, no Faxen corrections).
  - no added mass / Basset history force: steady-drag settling only; the
    terminal velocity is unaffected, the transient is the Stokes
    relaxation of the *particle* inertia alone.
  - drag is applied per sphere, including clump members (a clump's
    hydrodynamic force is then the sum over members -- a coarse but
    conservative composite-sphere approximation).

Differentiability (E-stream rules G-1/G-3/G-4/G-6, reviewed 06-11): one
kernel, each particle writes only its own f[i] (no read-modify-write
hazards across threads), no host round-trips inside step, and the only
data branch is the INACTIVE flag guard (static over a settling run; same
pattern as every sim.py kernel).  Two review fixes baked in:
  - G-2: every calibratable scalar (SN coefficients, mu_f, rho_f, v_fluid)
    lives in a single wp.array parameter block, so wp.Tape has gradient
    leaves to attach to (PoC-3 drag-closure calibration);
  - G-4: phi(|u|) is C^1 in u, but reverse-mode differentiates term by
    term and d|u|^0.687/d|u| -> inf at |u| = 0 (adjoint inf*0 = NaN, the
    E-13 pathology).  The speed entering pow() is floored at SPEED_FLOOR;
    wp.max kills the gradient below the floor, so settling end states
    (u_rel -> 0) stay NaN-free under tape.

Usage:

    sim = DEMSolver(..., gravity=(0, -9.81, 0))
    drag = UniformFlowDrag(rho_f=1000.0, mu_f=1e-3, law="schiller-naumann")
    sim.attach_plugin(drag)
    sim.step(dt)          # drag + buoyancy now included every step
    drag.reynolds(sim)    # per-particle Re_p diagnostic (numpy)
"""

import warp as wp

from ..core.plugins import FieldPlugin
from ..particle.engine import INACTIVE

# G-4: floor on the speed entering pow(); far below any physical Stokes/SN
# velocity scale, only there to cut the inf adjoint of |u|^0.687 at u = 0.
SPEED_FLOOR = 1.0e-9

# parameter-block layout (G-2: calibratable leaves live in one wp.array)
_P_SN_A = 0      # Schiller-Naumann coefficient (0.15)
_P_SN_B = 1      # Schiller-Naumann exponent (0.687)
_P_MU = 2        # fluid dynamic viscosity
_P_RHO = 3       # fluid density
_P_VFX = 4       # uniform fluid velocity x
_P_VFY = 5       # ... y
_P_VFZ = 6       # ... z


@wp.kernel
def _uniform_drag(
    v: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    f: wp.array(dtype=wp.vec3),
    re_p: wp.array(dtype=float),
    params: wp.array(dtype=float),
    gravity: wp.vec3,
    use_sn: int,
    use_buoyancy: int,
):
    i = wp.tid()
    if (flags[i] & INACTIVE) != 0:
        re_p[i] = 0.0
        return
    mu_f = params[2]
    rho_f = params[3]
    v_fluid = wp.vec3(params[4], params[5], params[6])

    r = radius[i]
    d = 2.0 * r
    urel = v_fluid - v[i]
    speed = wp.length(urel)
    re = rho_f * d * speed / mu_f
    re_p[i] = re

    phi = 1.0
    if use_sn != 0:
        speed_safe = wp.max(speed, SPEED_FLOOR)
        re_safe = rho_f * d * speed_safe / mu_f
        phi = 1.0 + params[0] * wp.pow(re_safe, params[1])

    pi = 3.14159265358979
    fd = (3.0 * pi * mu_f * d * phi) * urel

    if use_buoyancy != 0:
        vol = (4.0 / 3.0) * pi * r * r * r
        fd = fd - rho_f * vol * gravity

    f[i] = f[i] + fd


class UniformFlowDrag(FieldPlugin):
    """One-way drag + buoyancy from a prescribed uniform flow.

    Parameters
    ----------
    rho_f : float
        Fluid density [kg/m^3].
    mu_f : float
        Fluid dynamic viscosity [Pa s].
    v_fluid : 3-tuple
        Uniform fluid velocity [m/s] (default quiescent).
    law : str
        "stokes" (exact creeping-flow drag) or "schiller-naumann"
        (finite-Re correction, valid to Re ~ 800).
    buoyancy : bool
        Add the hydrostatic -rho_f V g force (default True).
    """

    name = "uniform_flow_drag"

    def __init__(self, rho_f, mu_f, v_fluid=(0.0, 0.0, 0.0),
                 law="stokes", buoyancy=True):
        if law not in ("stokes", "schiller-naumann"):
            raise ValueError(f"unknown drag law '{law}'")
        if mu_f <= 0.0 or rho_f <= 0.0:
            raise ValueError("rho_f and mu_f must be positive")
        self.rho_f = float(rho_f)
        self.mu_f = float(mu_f)
        self.v_fluid = tuple(float(c) for c in v_fluid)
        self.law = law
        self.buoyancy = bool(buoyancy)

    def register_fields(self, sim):
        # per-particle Reynolds number, refreshed every step (diagnostic +
        # later the criterion for drag-law validity warnings)
        sim.add_field("fluid_re_p", dtype=float, default=0.0)
        # G-2: calibratable parameter block (the gradient leaves for the
        # E-stream drag-closure calibration loop); layout in _P_* above
        self.params = wp.array(
            [0.15, 0.687, self.mu_f, self.rho_f,
             self.v_fluid[0], self.v_fluid[1], self.v_fluid[2]],
            dtype=float, device=sim.device)

    def post_force(self, sim, dt):
        wp.launch(
            _uniform_drag, dim=sim.n,
            inputs=[sim.v, sim.radius, sim.flags, sim.f, sim.fluid_re_p,
                    self.params, sim.gravity,
                    1 if self.law == "schiller-naumann" else 0,
                    1 if self.buoyancy else 0],
            device=sim.device)

    # -- diagnostics --------------------------------------------------------
    def reynolds(self, sim):
        """Per-particle Reynolds number from the last step (numpy)."""
        return sim.fluid_re_p.numpy()
