"""Minimal DEM core on NVIDIA Warp (CPU/GPU, same code).

Independent implementation from public literature:
  - Linear spring-dashpot contact: Cundall & Strack, Geotechnique 29 (1979)
  - Hertz normal contact: Hertz (1882); Johnson, Contact Mechanics (1985)
  - Semi-implicit (symplectic) Euler time integration

Scope (PoC): monodisperse spheres, axis-aligned box walls, history-free
viscous tangential force with Coulomb cap. No bond/rolling/thermal models.
"""

import math

import numpy as np
import warp as wp

wp.init()

MODEL_LINEAR = 0
MODEL_HERTZ = 1


@wp.func
def contact_force(
    delta: float,
    n: wp.vec3,
    vrel: wp.vec3,
    m_eff: float,
    r_eff: float,
    model: int,
    kn: float,
    cn: float,
    e_star: float,
    beta: float,
    mu: float,
    ct: float,
) -> wp.vec3:
    """Force on particle i. n points from the other body toward i.

    vrel = v_i - v_other. Returns zero vector when delta <= 0.
    """
    f = wp.vec3(0.0, 0.0, 0.0)
    if delta > 0.0:
        vn = wp.dot(vrel, n)  # negative while approaching
        dn = -vn              # overlap rate
        fn = float(0.0)
        if model == MODEL_LINEAR:
            fn = kn * delta + cn * dn
        else:
            # Hertz: F = (4/3) E* sqrt(R_eff) delta^(3/2), viscous term scaled
            # by sqrt of instantaneous Hertz stiffness (Tsuji-type form)
            k_hz = 4.0 / 3.0 * e_star * wp.sqrt(r_eff * delta)
            fn = k_hz * delta
            if beta > 0.0:
                fn = fn + beta * wp.sqrt(m_eff * k_hz) * dn
        f = fn * n
        # history-free tangential: viscous, Coulomb-capped
        if mu > 0.0:
            vt = vrel - vn * n
            vt_mag = wp.length(vt)
            if vt_mag > 1.0e-9 and fn > 0.0:
                ft = ct * vt_mag
                f_cap = mu * fn
                if ft > f_cap:
                    ft = f_cap
                f = f - (ft / vt_mag) * vt
    return f


@wp.kernel
def compute_forces(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    radius: float,
    mass: float,
    model: int,
    kn: float,
    cn: float,
    e_star: float,
    beta: float,
    mu: float,
    ct: float,
    box_lo: wp.vec3,
    box_hi: wp.vec3,
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    xi = x[i]
    vi = v[i]
    fi = wp.vec3(0.0, 0.0, 0.0)

    # particle-particle contacts
    d_contact = 2.0 * radius
    query = wp.hash_grid_query(grid, xi, d_contact)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j != i:
            d = xi - x[j]
            dist = wp.length(d)
            if dist < d_contact and dist > 1.0e-9:
                nrm = d / dist
                fi += contact_force(
                    d_contact - dist, nrm, vi - v[j],
                    mass * 0.5, radius * 0.5,
                    model, kn, cn, e_star, beta, mu, ct)

    # axis-aligned box walls (m_eff = mass, r_eff = radius for sphere-plane)
    fi += contact_force(radius - (xi[0] - box_lo[0]), wp.vec3(1.0, 0.0, 0.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)
    fi += contact_force(radius - (box_hi[0] - xi[0]), wp.vec3(-1.0, 0.0, 0.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)
    fi += contact_force(radius - (xi[1] - box_lo[1]), wp.vec3(0.0, 1.0, 0.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)
    fi += contact_force(radius - (box_hi[1] - xi[1]), wp.vec3(0.0, -1.0, 0.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)
    fi += contact_force(radius - (xi[2] - box_lo[2]), wp.vec3(0.0, 0.0, 1.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)
    fi += contact_force(radius - (box_hi[2] - xi[2]), wp.vec3(0.0, 0.0, -1.0), vi,
                        mass, radius, model, kn, cn, e_star, beta, mu, ct)

    f[i] = fi


@wp.kernel
def integrate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    inv_mass: float,
    gravity: wp.vec3,
    dt: float,
):
    i = wp.tid()
    v[i] = v[i] + (f[i] * inv_mass + gravity) * dt
    x[i] = x[i] + v[i] * dt


class DemSim:
    def __init__(self, n, radius, mass, box_lo, box_hi, model="linear",
                 kn=0.0, cn=0.0, e_star=0.0, beta=0.0, mu=0.0, ct=0.0,
                 gravity=(0.0, -9.81, 0.0), device=None):
        self.device = wp.get_device(device)
        self.n = n
        self.radius = float(radius)
        self.mass = float(mass)
        self.model = {"linear": MODEL_LINEAR, "hertz": MODEL_HERTZ}[model]
        self.kn, self.cn = float(kn), float(cn)
        self.e_star, self.beta = float(e_star), float(beta)
        self.mu, self.ct = float(mu), float(ct)
        self.box_lo = wp.vec3(*box_lo)
        self.box_hi = wp.vec3(*box_hi)
        self.gravity = wp.vec3(*gravity)

        self.x = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.v = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.f = wp.zeros(n, dtype=wp.vec3, device=self.device)

        dim = min(128, max(8, int(math.ceil(n ** (1.0 / 3.0)))))
        self.grid = wp.HashGrid(dim, dim, dim, device=self.device)

    def set_state(self, x, v):
        self.x = wp.array(np.asarray(x, dtype=np.float32), dtype=wp.vec3,
                          device=self.device)
        self.v = wp.array(np.asarray(v, dtype=np.float32), dtype=wp.vec3,
                          device=self.device)

    def get_state(self):
        return self.x.numpy(), self.v.numpy()

    def step(self, dt):
        self.grid.build(points=self.x, radius=2.0 * self.radius)
        wp.launch(compute_forces, dim=self.n,
                  inputs=[self.grid.id, self.x, self.v, self.f,
                          self.radius, self.mass, self.model,
                          self.kn, self.cn, self.e_star, self.beta,
                          self.mu, self.ct, self.box_lo, self.box_hi],
                  device=self.device)
        wp.launch(integrate, dim=self.n,
                  inputs=[self.x, self.v, self.f,
                          1.0 / self.mass, self.gravity, float(dt)],
                  device=self.device)

    def synchronize(self):
        wp.synchronize_device(self.device)
