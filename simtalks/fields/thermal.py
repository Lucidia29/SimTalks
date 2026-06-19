"""Per-particle temperature field with contact heat conduction (stream C).

Independent implementation from public literature:
  - Constriction (contact-spot) conductance between two spheres pressed
    together: H = 4*a*k_i*k_j/(k_i + k_j), contact radius
    a = sqrt(R_eff*delta).  Batchelor & O'Brien, Proc. R. Soc. Lond. A 355
    (1977).  Same-material limit H = 2*k_s*a.
  - Per-contact "thermal pipe" with optional series interface resistance,
    H = 4*a / (1/k_eq + R_c), and lumped-capacitance transient update:
    Feng, Han, Li & Owen, discrete thermal element / pipe-network model
    (J. Comput. Phys. 227 (2008); pipe-network & transient follow-up).
    In 3D the per-contact pipe conductance coincides with Batchelor &
    O'Brien's constriction conductance (R_c = 0 recovers it exactly).
  - One temperature DOF per particle ("thermal particle dynamics"):
    Vargas & McCarthy, AIChE J. 47 (2001).  Self-consistent when
    a << R: the constriction resistance then dominates the intra-particle
    resistance, so particles are internally near-isothermal.
  # provenance: see register #24

Reads DEMSolver state (positions, radii, flags, hash grid, material table)
and owns its own temperature/heat-rate arrays.  Two driving modes:

1. attached (standard FieldPlugin three-stage interface):
       register_fields  -> allocate temperature, expose sim.temperature
       post_force       -> heat rate from the current field (grid the step
                           just built; positions not yet integrated)
       post_integrate   -> integrate temperature from that heat rate
   so conduction advances with the mechanical dt, the flux and the state
   update sit on the two natural hook points, and the hash grid is shared
   with the mechanical step (no rebuild):

       field = ThermalField(sim, k_s=50.0, c_p=500.0)
       sim.attach_plugin(field)
       sim.step(dt)                     # mechanics + conduction together

   The mechanical (Rayleigh-bounded) dt is normally orders of magnitude
   below the conduction bound; check field.stable_dt() at setup when in
   doubt (no per-step host check -- that would violate G-1).

2. standalone on a static skeleton (thermal-only V&V, or a different
   thermal dt):

       field.step(dt)                   # default rebuilds the grid
       field.step(dt, rebuild_grid=False)   # reuse after a manual sim.step

Scope v1 (documented limits):
  - particle-particle conduction only; box walls and triangle meshes are
    adiabatic (Dirichlet/Neumann/Cauchy wall BCs are the next increment;
    fixed-temperature *particles* are supported and serve as Dirichlet
    nodes in the meantime).
  - intra-clump pairs are skipped (mechanics excludes them too); clump
    members exchange heat only through external contacts.
  - no radiation, no gas-phase conduction, no frictional heating.
  - the contact radius uses the geometric overlap of the *simulation*
    stiffness; softened stiffness inflates contact spots and therefore
    conduction (force-based contact radius is backlog).
  - explicit Euler update; use stable_dt() for the step bound.
"""

import math

import numpy as np
import warp as wp

from ..core.plugins import FieldPlugin
from ..particle.engine import INACTIVE


@wp.kernel
def conduction_heat_rate(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    flags: wp.array(dtype=wp.int32),
    clump_id: wp.array(dtype=wp.int32),
    mat: wp.array(dtype=wp.int32),
    temp: wp.array(dtype=float),
    hcoef_t: wp.array2d(dtype=float),
    max_radius: float,
    qdot: wp.array(dtype=float),
    hsum: wp.array(dtype=float),
):
    """Per-particle conducted heat rate qdot_i = sum_j H_ij (T_j - T_i).

    H_ij = hcoef[mat_i, mat_j] * a, a = sqrt(R_eff * delta).  Each side
    computes its own row from symmetric expressions, so the pairwise
    contributions are exactly antisymmetric in fp (no atomics needed).
    hsum_i = sum_j H_ij feeds the explicit-Euler stability bound.
    """
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    if (flags[i] & INACTIVE) != 0:
        qdot[i] = 0.0
        hsum[i] = 0.0
        return
    pi = x[i]
    ri = radius[i]
    ti = temp[i]
    mi = mat[i]
    ci = clump_id[i]
    q = float(0.0)
    hs = float(0.0)
    query = wp.hash_grid_query(grid, pi, ri + max_radius)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if (j != i and (flags[j] & INACTIVE) == 0
                and (ci < 0 or clump_id[j] != ci)):
            d = pi - x[j]
            dist = wp.length(d)
            rj = radius[j]
            if dist < ri + rj and dist > 1.0e-9:
                delta = ri + rj - dist
                r_eff = ri * rj / (ri + rj)
                a = wp.sqrt(r_eff * delta)
                h = hcoef_t[mi, mat[j]] * a
                q += h * (temp[j] - ti)
                hs += h
    qdot[i] = q
    hsum[i] = hs


@wp.kernel
def integrate_temperature(
    qdot: wp.array(dtype=float),
    heat_cap: wp.array(dtype=float),
    t_fixed: wp.array(dtype=wp.int32),
    flags: wp.array(dtype=wp.int32),
    dt: float,
    temp: wp.array(dtype=float),
):
    i = wp.tid()
    if t_fixed[i] != 0 or (flags[i] & INACTIVE) != 0:
        return
    temp[i] = temp[i] + dt * qdot[i] / heat_cap[i]


class ThermalField(FieldPlugin):
    """Lumped per-particle temperature field driven by contact conduction.

    A FieldPlugin: attach with ``sim.attach_plugin(field)`` to advance the
    temperature inside ``sim.step`` (post_integrate, grid reused), or call
    ``field.step(dt)`` standalone.

    Parameters
    ----------
    sim : DEMSolver
        Host simulation; positions/radii/materials/hash grid are read,
        nothing on it is written (attaching only adds the ``temperature``
        field alias).
    k_s : float or sequence
        Solid thermal conductivity [W/(m K)], scalar or one value per
        material index of `sim`.
    c_p : float or sequence
        Specific heat [J/(kg K)], scalar or one value per particle.
    t_init : float
        Initial uniform temperature [K].
    contact_resistance : float or (m, m) array
        Interface resistance coefficient R_c [m K/W] in
        H = 4 a / (1/k_eq + R_c); 0 recovers Batchelor & O'Brien.
    """

    name = "thermal_conduction"

    def __init__(self, sim, k_s, c_p, t_init=300.0, contact_resistance=0.0):
        self.sim = sim
        self._attached = None
        dev = sim.device
        n = sim.n

        m = sim._tab["mus"].shape[0]
        k_np = np.asarray(k_s, dtype=np.float64)
        if k_np.ndim == 0:
            k_np = np.full(m, float(k_s), dtype=np.float64)
        if k_np.shape != (m,):
            raise ValueError(f"k_s needs {m} per-material values, "
                             f"got shape {k_np.shape}")
        rc_np = np.asarray(contact_resistance, dtype=np.float64)
        if rc_np.ndim == 0:
            rc_np = np.full((m, m), float(contact_resistance))
        if rc_np.shape != (m, m) or not np.allclose(rc_np, rc_np.T):
            raise ValueError("contact_resistance must be scalar or a "
                             f"symmetric ({m}, {m}) table")

        # H = hcoef * a with hcoef = 4 / (1/k_eq + R_c),
        # k_eq = k_i k_j / (k_i + k_j); zero conductivity disables the pair.
        hcoef = np.zeros((m, m), dtype=np.float64)
        for a_i in range(m):
            for b_i in range(m):
                ka, kb = k_np[a_i], k_np[b_i]
                if ka > 0.0 and kb > 0.0:
                    keq = ka * kb / (ka + kb)
                    hcoef[a_i, b_i] = 4.0 / (1.0 / keq + rc_np[a_i, b_i])
        self.k_s = k_np
        self._hcoef = wp.array(hcoef.astype(np.float32), dtype=float,
                               device=dev)

        c_np = np.asarray(c_p, dtype=np.float64)
        if c_np.ndim == 0:
            c_np = np.full(n, float(c_p), dtype=np.float64)
        if c_np.shape != (n,):
            raise ValueError(f"c_p needs n={n} per-particle values, "
                             f"got shape {c_np.shape}")
        self._heat_cap_np = sim.mass.numpy().astype(np.float64) * c_np
        self.heat_cap = wp.array(self._heat_cap_np.astype(np.float32),
                                 dtype=float, device=dev)

        self.temp = wp.full(n, float(t_init), dtype=float, device=dev)
        self.t_fixed = wp.zeros(n, dtype=wp.int32, device=dev)
        self.qdot = wp.zeros(n, dtype=float, device=dev)
        self.hsum = wp.zeros(n, dtype=float, device=dev)

    # -- FieldPlugin hooks ------------------------------------------------
    def register_fields(self, sim):
        if sim is not self.sim:
            raise ValueError("attaching to a different sim than the one "
                             "this ThermalField was built for")
        self._attached = sim
        # canonical per-particle field alias for I/O / viz layers
        if not hasattr(sim, "temperature"):
            sim.temperature = self.temp
            if not hasattr(sim, "_field_names"):
                sim._field_names = []
            sim._field_names.append("temperature")

    def post_force(self, sim, dt):
        # Conduction analog of force accumulation: compute the per-particle
        # heat rate from the current temperature field.  Runs on the hash
        # grid the mechanical step built at its start, while positions are
        # still the pre-integration ones -- so grid and positions are
        # consistent (no rebuild, G-1: no host round-trip).
        self._launch_heat_rate()

    def post_integrate(self, sim, dt):
        # Advance the temperature from the heat rate computed in post_force,
        # mirroring the mechanical integrate that just ran.
        self._launch_integrate(dt)

    # -- state I/O -----------------------------------------------------
    def set_temperature(self, values):
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 0:
            arr = np.full(self.sim.n, float(values), dtype=np.float32)
        self.temp = wp.array(arr, dtype=float, device=self.sim.device)
        if self._attached is not None:
            self._attached.temperature = self.temp   # keep the alias fresh

    def get_temperature(self):
        return self.temp.numpy()

    def heat_rate(self):
        """Conducted heat rate per particle [W] from the last step."""
        return self.qdot.numpy()

    def fix_temperature(self, indices, values=None):
        """Hold the listed particles at fixed temperature (Dirichlet
        nodes); they still conduct into their neighbours."""
        mask = self.t_fixed.numpy()
        mask[np.asarray(indices, dtype=np.int64)] = 1
        self.t_fixed = wp.array(mask, dtype=wp.int32, device=self.sim.device)
        if values is not None:
            t = self.temp.numpy()
            t[np.asarray(indices, dtype=np.int64)] = values
            self.set_temperature(t)

    def release_temperature(self, indices):
        mask = self.t_fixed.numpy()
        mask[np.asarray(indices, dtype=np.int64)] = 0
        self.t_fixed = wp.array(mask, dtype=wp.int32, device=self.sim.device)

    # -- stepping --------------------------------------------------------
    def _launch_heat_rate(self):
        s = self.sim
        wp.launch(conduction_heat_rate, dim=s.n,
                  inputs=[s.grid.id, s.x, s.radius, s.flags, s.clump_id,
                          s.mat, self.temp, self._hcoef, s.max_radius,
                          self.qdot, self.hsum],
                  device=s.device)

    def _launch_integrate(self, dt):
        s = self.sim
        wp.launch(integrate_temperature, dim=s.n,
                  inputs=[self.qdot, self.heat_cap, self.t_fixed, s.flags,
                          float(dt), self.temp],
                  device=s.device)

    def step(self, dt, rebuild_grid=True):
        """One explicit conduction step (standalone driving).  Default
        rebuilds the hash grid (safe for thermal-only use); pass
        rebuild_grid=False right after sim.step(dt) to reuse the grid the
        mechanical step just built.  Same two phases the FieldPlugin hooks
        split across post_force (heat rate) and post_integrate (integrate)."""
        s = self.sim
        if rebuild_grid:
            s.grid.build(points=s.x, radius=2.0 * s.max_radius)
        self._launch_heat_rate()
        self._launch_integrate(dt)

    def stable_dt(self, safety=0.5, rebuild_grid=True):
        """Explicit-Euler bound from the current contact graph:
        dt <= safety * min_i(C_i / sum_j H_ij) (Gershgorin).  Returns
        math.inf when nothing conducts."""
        s = self.sim
        if rebuild_grid:
            s.grid.build(points=s.x, radius=2.0 * s.max_radius)
        self._launch_heat_rate()
        hs = self.hsum.numpy().astype(np.float64)
        free = (self.t_fixed.numpy() == 0) & (hs > 0.0)
        if not free.any():
            return math.inf
        return float(safety * np.min(self._heat_cap_np[free] / hs[free]))

    # -- audits ----------------------------------------------------------
    def thermal_energy(self):
        """Total sensible heat sum_i C_i T_i [J] in float64 (audit;
        constant in an adiabatic system)."""
        t = self.temp.numpy().astype(np.float64)
        return float(np.sum(self._heat_cap_np * t))
