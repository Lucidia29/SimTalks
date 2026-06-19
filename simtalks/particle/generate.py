"""Particle generation: volume packing, disk injector, packing measurement.

pack_box uses the radius-growth (expansion) method: seed many small spheres,
then grow their radius while DEM-relaxing overlaps, until the target solid
fraction or jamming. This reaches random close packing (~0.64), unlike a
poured bed (~0.60). Reference method family: Lubachevsky & Stillinger (1990);
He, Ekere & Cai (1999). Returns positions + radius for a fixed-n DEMSolver.
pack_poly is the polydisperse variant: prescribed radii, proportional scale
growth to s=1, loud failure on jamming (radii are never silently shrunk).

DiskInjector activates pre-allocated INACTIVE particles (fixed-n design, see
docs/result_format_spec.md) in batches on a jittered disk lattice. Overlap-free
birth is guaranteed geometrically: lattice spacing > 2r within a batch, and a
minimum time between batches so the previous batch clears the spawn plane.
"""

import math

import numpy as np

from .engine import DEMSolver, INACTIVE, REMOVED, EMPTY_SLOT


def packing_fraction(x, radius, lo, hi, margin=None):
    """Solid fraction of spheres whose centers lie in the interior box
    [lo+margin, hi-margin]. margin defaults to 2x the max radius to avoid
    wall boundary bias."""
    x = np.asarray(x)
    r = np.broadcast_to(np.asarray(radius, dtype=float), (len(x),))
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if margin is None:
        margin = 2.0 * float(np.max(r))
    ilo, ihi = lo + margin, hi - margin
    inside = np.all((x >= ilo) & (x <= ihi), axis=1)
    vol_box = np.prod(ihi - ilo)
    vol_solid = (4.0 / 3.0 * math.pi * r[inside] ** 3).sum()
    return float(vol_solid / vol_box)


def _mean_overlap_ratio(x, r, lo, hi):
    """Mean center-overlap / (ri+rj) over overlapping pairs, via a numpy cell
    list. r is a scalar or per-particle array. 0 = no interpenetration; the
    jamming target keeps this very small."""
    r = np.broadcast_to(np.asarray(r, dtype=float), (len(x),))
    cell = 2.0 * float(r.max())
    idx = np.floor((x - lo) / cell).astype(np.int64)
    buckets = {}
    for i, c in enumerate(map(tuple, idx)):
        buckets.setdefault(c, []).append(i)
    tot, cnt = 0.0, 0
    for c, members in buckets.items():
        neigh = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    neigh += buckets.get((c[0]+dx, c[1]+dy, c[2]+dz), [])
        for i in members:
            for j in neigh:
                if j > i:
                    d = math.dist(x[i], x[j])
                    s = r[i] + r[j]
                    if d < s:
                        tot += (s - d) / s
                        cnt += 1
    return (tot / cnt) if cnt else 0.0


def pack_box(n, box_lo, box_hi, target_radius=None, target_phi=0.64,
             seed=0, device=None, max_macro=120, relax_steps=200,
             grow_rate=1.03, max_overlap=0.02, verbose=False):
    """Pack n spheres into the box by radius growth to the jamming point.

    Grows the radius while DEM-relaxing, stopping when the mean pair overlap
    can no longer be kept below `max_overlap` (jamming) or target_phi/radius
    is reached. Returns (positions[n,3], radius_final). The returned phi at
    jamming approximates random close packing for monodisperse spheres.
    """
    lo = np.asarray(box_lo, dtype=float)
    hi = np.asarray(box_hi, dtype=float)
    rng = np.random.default_rng(seed)
    vol_box = float(np.prod(hi - lo))
    r = (0.18 * vol_box / (n * 4.0 / 3.0 * math.pi)) ** (1.0 / 3.0)
    cap = target_radius if target_radius else float("inf")
    x = lo + rng.random((n, 3)) * (hi - lo)

    mass = 1.0
    kn = 1e4
    cn = 2.0 * 1.0 * math.sqrt(kn * mass / 2.0)   # critically damped
    dt = 0.10 * math.sqrt(mass / kn)
    best_x, best_r, best_phi = x.astype(np.float32), r, 0.0
    for macro in range(max_macro):
        sim = DEMSolver(n=n, radius=r, mass=mass, box_lo=tuple(lo),
                     box_hi=tuple(hi), model="linear", kn=kn, cn=cn,
                     open_faces=(False,) * 6,   # packer needs a closed box
                     gravity=(0.0, 0.0, 0.0), device=device, k_slots=32)
        sim.set_state(x=x, v=np.zeros((n, 3)))
        for _ in range(relax_steps):
            sim.step(dt)
        x = np.clip(sim.get_state()[0].astype(np.float64), lo + r, hi - r)

        ov = _mean_overlap_ratio(x, r, lo, hi)
        phi = packing_fraction(x, r, lo, hi)
        if verbose:
            print(f"macro {macro}: r={r:.4e} phi={phi:.4f} overlap={ov:.4f}")
        if ov <= max_overlap:
            best_x, best_r, best_phi = x.astype(np.float32), r, phi
        if ov > max_overlap or r >= cap or phi >= target_phi:
            break
        # slow the growth once contacts engage so we land on the jamming phi
        rate = grow_rate if ov < 0.002 else 1.0 + 0.2 * (grow_rate - 1.0)
        r = min(r * rate, cap)

    return best_x, best_r


def pack_poly(radii, box_lo, box_hi, seed=0, device=None, max_macro=200,
              relax_steps=200, grow_rate=1.03, max_overlap=0.02,
              verbose=False):
    """Pack spheres with PRESCRIBED radii (polydisperse) by scale growth.

    Same radius-growth relaxation as pack_box, but all radii grow
    proportionally (s * radii) from a dilute seed scale to s = 1, so the
    final radii are exactly the prescribed ones (LS-style growth handles
    arbitrary size mixtures; Lubachevsky & Stillinger 1990). Transient
    overlap above tolerance pauses growth for extra relaxation; if the
    overlap cannot be relaxed away the assembly is jammed and a
    RuntimeError is raised — sizes are never silently shrunk.
    Returns positions[n, 3] (float32).
    """
    radii = np.asarray(radii, dtype=float)
    n = len(radii)
    lo = np.asarray(box_lo, dtype=float)
    hi = np.asarray(box_hi, dtype=float)
    vol_box = float(np.prod(hi - lo))
    vol_solid = float((4.0 / 3.0 * math.pi * radii ** 3).sum())
    phi_target = vol_solid / vol_box
    if phi_target >= 0.74:
        raise ValueError(
            f"prescribed radii demand phi={phi_target:.3f} >= 0.74 "
            "(close-packing bound) — reduce count, shrink sizes or "
            "enlarge the region")
    edge = hi - lo
    r_max = float(radii.max())
    if (2.0 * r_max >= edge).any():
        ax = int(np.argmin(edge))
        raise ValueError(
            f"largest sphere (diameter {2.0 * r_max:.4g}) does not fit the "
            f"region (smallest edge {float(edge[ax]):.4g} on axis {ax}) — "
            "the per-particle wall clip would otherwise silently push it "
            "through the wall")
    rng = np.random.default_rng(seed)
    # dilute start (phi ~ 0.18 like pack_box), capped so dilute targets
    # still get growth headroom to relax initial random overlaps
    s = min((0.18 * vol_box / vol_solid) ** (1.0 / 3.0), 0.6)
    x = lo + rng.random((n, 3)) * (hi - lo)

    mass = 1.0
    kn = 1e4
    cn = 2.0 * 1.0 * math.sqrt(kn * mass / 2.0)   # critically damped
    dt = 0.10 * math.sqrt(mass / kn)
    stall = 0
    for macro in range(max_macro):
        r_now = s * radii
        sim = DEMSolver(n=n, radius=r_now, mass=mass, box_lo=tuple(lo),
                     box_hi=tuple(hi), model="linear", kn=kn, cn=cn,
                     open_faces=(False,) * 6,   # packer needs a closed box
                     gravity=(0.0, 0.0, 0.0), device=device, k_slots=32)
        sim.set_state(x=x, v=np.zeros((n, 3)))
        for _ in range(relax_steps):
            sim.step(dt)
        x = np.clip(sim.get_state()[0].astype(np.float64),
                    lo + r_now[:, None], hi - r_now[:, None])

        ov = _mean_overlap_ratio(x, r_now, lo, hi)
        phi = packing_fraction(x, r_now, lo, hi)
        if verbose:
            print(f"macro {macro}: s={s:.4f} phi={phi:.4f} overlap={ov:.4f}")
        if s >= 1.0 and ov <= max_overlap:
            return x.astype(np.float32)
        if ov > max_overlap:
            stall += 1
            if stall >= 8:
                raise RuntimeError(
                    f"polydisperse packing jammed at scale {s:.3f} "
                    f"(phi={phi:.3f}, overlap={ov:.3f}) before reaching the "
                    f"prescribed radii (target phi={phi_target:.3f}) — "
                    "reduce count, shrink sizes or enlarge the region")
            continue          # relax more at the same scale
        stall = 0
        # slow the growth once contacts engage, as in pack_box
        rate = grow_rate if ov < 0.002 else 1.0 + 0.2 * (grow_rate - 1.0)
        s = min(s * rate, 1.0)
    raise RuntimeError(
        f"pack_poly did not converge within {max_macro} macro iterations "
        f"(scale {s:.3f}, target phi={phi_target:.3f})")


def park_inactive(sim, indices, anchor=None):
    """Park the given particles outside the domain and mark them INACTIVE.
    They form a sparse line so they never contact each other."""
    x = sim.x.numpy()
    fl = sim.flags.numpy()
    r = float(sim.max_radius)
    if anchor is None:
        hi = np.array([sim.box_hi[0], sim.box_hi[1], sim.box_hi[2]])
        anchor = hi + 10.0 * r
    for k, i in enumerate(indices):
        x[i] = anchor + np.array([3.0 * r * k, 0.0, 0.0])
        fl[i] |= INACTIVE
    import warp as wp
    sim.x = wp.array(x, dtype=wp.vec3, device=sim.device)
    sim.flags = wp.array(fl, dtype=wp.int32, device=sim.device)


class DiskInjector:
    """Factory: activates parked particles through a circular face source.

    center/axis define the disk; particles spawn on a jittered lattice on the
    disk and leave along `direction`. Overlap-free by construction: in-batch
    lattice spacing >= spacing_factor*2r; consecutive batches are separated
    by at least (spacing_factor*2r)/speed.

    Generation rate is exactly one of:
      rate      — particles/second (number quota);
      mass_rate — kg/second (mass quota, drawn down particle-by-particle
                  from the pool's actual masses — exact for polydisperse
                  streams to within one particle mass).
    The factory is open on [start_time, end_time]; quotas only accumulate
    while open.

    recycle=True re-pools THIS factory's own particles after they are
    deleted through an open domain face (flags REMOVED), enabling unbounded
    total throughput with a bounded particle count (steady-state conveying).
    Own-source restriction keeps the overlap-free birth guarantee (recycled
    radii <= this source's pitch radius) and never touches bonded particles.

    Dev-stage implementation does a host round-trip of x/v/flags on each
    spawn event; on-device batching is BACKLOG.
    """

    def __init__(self, sim, center, radius, direction=(0.0, -1.0, 0.0),
                 speed=1.0, rate=None, mass_rate=None, particle_radius=None,
                 spacing_factor=1.1, seed=0, start_time=0.0, end_time=None,
                 recycle=False):
        if (rate is None) == (mass_rate is None):
            raise ValueError("injector needs exactly one of rate / mass_rate")
        self.sim = sim
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        d = np.asarray(direction, dtype=float)
        self.dir = d / np.linalg.norm(d)
        self.speed = float(speed)
        self.rate = float(rate) if rate is not None else None
        self.mass_rate = float(mass_rate) if mass_rate is not None else None
        self.start_time = float(start_time)
        self.end_time = float(end_time) if end_time is not None else None
        self.recycle = bool(recycle)
        self.rng = np.random.default_rng(seed)
        r = float(particle_radius if particle_radius else sim.max_radius)
        self.r = r
        # lattice over the disk's bounding square
        pitch = spacing_factor * 2.0 * r
        ax = np.array([1.0, 0.0, 0.0])
        if abs(self.dir @ ax) > 0.9:
            ax = np.array([0.0, 1.0, 0.0])
        self.u = np.cross(self.dir, ax)
        self.u /= np.linalg.norm(self.u)
        self.w = np.cross(self.dir, self.u)
        g = np.arange(-self.radius + r, self.radius - r + 1e-12, pitch)
        pts = [(a, b) for a in g for b in g if a*a + b*b <= (self.radius - r)**2]
        self.lattice = np.array(pts) if pts else np.zeros((0, 2))
        self.capacity = len(self.lattice)
        self.min_batch_gap = pitch / self.speed   # clearance time between batches
        self.pitch = pitch
        self._quota = 0.0
        self._mass_quota = 0.0
        self._last_batch_t = -1e30
        # pool of parked-awaiting-injection indices, consumed in order;
        # REMOVED (deleted through an open face) particles are NOT adoptable
        # — a factory may only re-emit its own removals via recycle
        fl = sim.flags.numpy()
        self.pool = [int(i) for i in
                     np.where((fl & (INACTIVE | REMOVED)) == INACTIVE)[0]]
        self._mass_np = sim.mass.numpy()     # static per-particle masses
        self.injected = 0
        self.injected_mass = 0.0
        self.recycled = 0

    @property
    def pool(self):
        return self._pool

    @pool.setter
    def pool(self, indices):
        """Assigning a pool also fixes ownership: recycling never crosses
        sources (the runner narrows the constructor's all-INACTIVE scan to
        this source's slice)."""
        self._pool = [int(i) for i in indices]
        self._owned = frozenset(self._pool)

    def _recycle_pool(self):
        """Re-pool own particles deleted through open faces (REMOVED).
        Requires the full INACTIVE|REMOVED signature — never adopts a live
        particle whatever its flag history."""
        sim = self.sim
        fl = sim.flags.numpy()
        both = INACTIVE | REMOVED
        rec = [int(i) for i in np.where((fl & both) == both)[0]
               if i in self._owned]
        if not rec:
            return 0
        for i in rec:
            fl[i] &= ~REMOVED          # stays INACTIVE until respawned
        import warp as wp
        sim.flags = wp.array(fl, dtype=wp.int32, device=sim.device)
        self.pool.extend(rec)
        self.recycled += len(rec)
        return len(rec)

    def unmet_demand(self):
        """Quota accumulated while the factory was open but not yet spawned
        (particles in rate mode, kg in mass_rate mode). The exact measure of
        rate shortfall — nonzero means throughput was limited by disk
        capacity, pool depth, or (recycle factories) the exit rate."""
        return (self._mass_quota if self.mass_rate is not None
                else self._quota)

    def _spawn_count(self):
        """Particles affordable from the current quota, capped by lattice
        capacity and pool depth. Mass mode draws down actual pool masses."""
        cap = min(self.capacity, len(self.pool))
        if self.mass_rate is None:
            return min(int(self._quota), cap)
        take, acc = 0, 0.0
        while take < cap:
            m_next = float(self._mass_np[self.pool[take]])
            if acc + m_next > self._mass_quota:
                break
            acc += m_next
            take += 1
        return take

    def update(self, t, dt):
        """Call once per step (or every few steps) with current time."""
        if t < self.start_time or (self.end_time is not None
                                   and t > self.end_time):
            return 0
        if self.mass_rate is not None:
            self._mass_quota += self.mass_rate * dt
        else:
            self._quota += self.rate * dt
        if self.recycle and not self.pool:
            self._recycle_pool()
        if not self.pool or t - self._last_batch_t < self.min_batch_gap:
            return 0
        n_spawn = self._spawn_count()
        if n_spawn == 0:
            return 0
        sel = self.rng.permutation(self.capacity)[:n_spawn]
        sim = self.sim
        x = sim.x.numpy()
        v = sim.v.numpy()
        fl = sim.flags.numpy()
        ids = sim.ids.numpy()
        xi_t = sim.xi_t.numpy()
        th_r = sim.th_r.numpy()
        batch_mass = 0.0
        for kidx in sel:
            i = self.pool.pop(0)
            a, b = self.lattice[kidx]
            jit = self.rng.uniform(-0.2, 0.2, 2) * (self.pitch - 2 * self.r)
            p = (self.center + (a + jit[0]) * self.u + (b + jit[1]) * self.w)
            x[i] = p
            v[i] = self.dir * self.speed
            fl[i] &= ~(INACTIVE | REMOVED)
            # birth with a clean contact history: geometric pruning never
            # frees hi-face wall slots at the parking position (the wall
            # test is an infinite plane), so a recycled particle would
            # otherwise respawn with its previous life's friction springs
            ids[i, :] = EMPTY_SLOT
            xi_t[i, :] = 0.0
            th_r[i, :] = 0.0
            batch_mass += float(self._mass_np[i])
        import warp as wp
        sim.x = wp.array(x, dtype=wp.vec3, device=sim.device)
        sim.v = wp.array(v, dtype=wp.vec3, device=sim.device)
        sim.flags = wp.array(fl, dtype=wp.int32, device=sim.device)
        sim.ids = wp.array(ids, dtype=wp.int32, device=sim.device)
        sim.xi_t = wp.array(xi_t, dtype=wp.vec3, device=sim.device)
        sim.th_r = wp.array(th_r, dtype=wp.vec3, device=sim.device)
        if self.mass_rate is not None:
            self._mass_quota -= batch_mass
        else:
            self._quota -= n_spawn
        self._last_batch_t = t
        self.injected += n_spawn
        self.injected_mass += batch_mass
        return n_spawn


# -- multi-sphere clump templates ------------------------------------------
#
# A ClumpTemplate is a rigid multi-sphere SHAPE in its own body frame; stamping
# it places many world-space copies (member spheres) that DEMSolver.bind_clumps
# then rigidifies. The clump rigid-body dynamics, inertia tensor and contact
# path are already implemented and V&V'd in simtalks.particle.engine (see test_clumps.py);
# this layer is pure placement geometry — it adds no new physics.

def _quat_rotate(q, v):
    """Rotate vectors `v` (..,3) by quaternion(s) `q` (..,4) in (x,y,z,w)
    order — the same convention as warp's wp.quat / wp.quat_rotate used by the
    clump kernels. Vectorised, no SciPy dependency."""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    u = q[..., :3]
    w = q[..., 3:4]
    uv = np.cross(u, v)
    return v + 2.0 * w * uv + 2.0 * np.cross(u, uv)


def _random_unit_quats(k, rng):
    """k uniformly-random orientation quaternions (x,y,z,w) — Shoemake (1992)."""
    u = rng.random((k, 3))
    q = np.column_stack([
        np.sqrt(1 - u[:, 0]) * np.sin(2 * np.pi * u[:, 1]),
        np.sqrt(1 - u[:, 0]) * np.cos(2 * np.pi * u[:, 1]),
        np.sqrt(u[:, 0]) * np.sin(2 * np.pi * u[:, 2]),
        np.sqrt(u[:, 0]) * np.cos(2 * np.pi * u[:, 2]),
    ])
    return q


class ClumpTemplate:
    """A rigid sphere cluster defined in its body frame, COM-centered.

    `offsets` (k,3) are the member-sphere centers and `radii` (k,) their radii.
    On construction the offsets are shifted so the body origin is the
    mass-weighted centroid (sphere mass proportional to r^3), matching
    DEMSolver.bind_clumps which derives the COM from the placed members. The body
    axes are left as given (the shape factories orient simple shapes sensibly).
    """

    def __init__(self, offsets, radii, name=""):
        off = np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
        rad = np.asarray(radii, dtype=np.float64).reshape(-1)
        if len(off) != len(rad):
            raise ValueError("offsets and radii must have equal length")
        if len(off) < 1:
            raise ValueError("a clump template needs at least one sphere")
        if np.any(rad <= 0.0):
            raise ValueError("clump member radii must be positive")
        m = rad ** 3                         # mass up to the common rho factor
        com = (m[:, None] * off).sum(0) / m.sum()
        self.offsets = off - com
        self.radii = rad
        self.name = name

    @property
    def n_spheres(self):
        return len(self.radii)

    @property
    def bounding_radius(self):
        """Smallest sphere about the COM containing every member sphere."""
        return float((np.linalg.norm(self.offsets, axis=1) + self.radii).max())

    # --- common shape factories (equal-radius unless noted) ----------------

    @classmethod
    def dumbbell(cls, radius, separation=None, name="dumbbell"):
        """Two equal spheres; `separation` is the center distance (default
        2*radius => just touching)."""
        s = float(separation) if separation is not None else 2.0 * radius
        return cls([[-s / 2, 0, 0], [s / 2, 0, 0]], [radius, radius], name)

    @classmethod
    def linear(cls, radius, n, overlap=0.0, name=None):
        """`n` equal spheres along x; center pitch = 2 r (1 - overlap),
        overlap in [0, 1) lets consecutive spheres interpenetrate."""
        if n < 2:
            raise ValueError("linear clump needs n >= 2")
        if not 0.0 <= overlap < 1.0:
            raise ValueError("overlap must be in [0, 1)")
        pitch = 2.0 * radius * (1.0 - overlap)
        xs = (np.arange(n) - (n - 1) / 2.0) * pitch
        offs = np.column_stack([xs, np.zeros(n), np.zeros(n)])
        return cls(offs, np.full(n, radius), name or f"linear{n}")

    @classmethod
    def triangle(cls, radius, name="triangle"):
        """Three equal touching spheres at the corners of an equilateral
        triangle (edge = 2 radius), in the z=0 plane."""
        rc = 2.0 * radius / math.sqrt(3.0)        # circumradius for edge 2r
        ang = np.array([0.0, 2.0, 4.0]) * math.pi / 3.0
        offs = np.column_stack([rc * np.cos(ang), rc * np.sin(ang),
                                np.zeros(3)])
        return cls(offs, np.full(3, radius), name)

    @classmethod
    def tetrahedron(cls, radius, name="tetrahedron"):
        """Four equal touching spheres at the vertices of a regular
        tetrahedron (every edge = 2 radius)."""
        verts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
                         dtype=np.float64)
        # raw pairwise distance is 2*sqrt(2); scale so edge = 2 radius
        offs = verts * (radius / math.sqrt(2.0))
        return cls(offs, np.full(4, radius), name)


def stamp_clumps(template, positions, orientations=None, rng=None):
    """Place K copies of `template` into world space.

    positions:    (K,3) clump COM world positions.
    orientations: None (all identity), the string "random" (uniform random
                  orientations, needs `rng`), or a (K,4) array of (x,y,z,w)
                  quaternions.
    Returns (member_xyz (M,3), member_radii (M,), clump_id (M,)) with M =
    K * template.n_spheres and clump_id in 0..K-1 — ready to append to a
    DEMSolver and rigidify with bind_clumps. Members of copy c carry clump id c.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    k = len(pos)
    nsp = template.n_spheres
    if orientations is None:
        quats = np.tile([0.0, 0.0, 0.0, 1.0], (k, 1))
    elif isinstance(orientations, str):
        if orientations != "random":
            raise ValueError("orientations string must be 'random'")
        if rng is None:
            raise ValueError("random orientations need an rng")
        quats = _random_unit_quats(k, rng)
    else:
        quats = np.asarray(orientations, dtype=np.float64).reshape(-1, 4)
        if len(quats) != k:
            raise ValueError("orientations length must equal positions length")

    member_xyz = np.empty((k * nsp, 3))
    member_r = np.empty(k * nsp)
    clump_id = np.empty(k * nsp, dtype=np.int32)
    for c in range(k):
        rotated = _quat_rotate(quats[c], template.offsets)   # (nsp,3)
        sl = slice(c * nsp, (c + 1) * nsp)
        member_xyz[sl] = pos[c] + rotated
        member_r[sl] = template.radii
        clump_id[sl] = c
    return member_xyz, member_r, clump_id


def assemble_clump_sources(sources):
    """Concatenate several stamped clump sources into one DEMSolver-ready batch.

    `sources`: list of (member_xyz, member_radii, clump_id_local) tuples, each
    as returned by stamp_clumps (clump ids local to that source, 0..Kc-1).
    Returns (member_xyz (M,3), member_radii (M,), clump_id_global (M,)) with
    clump ids offset so every clump across all sources is unique — the array
    to hand DEMSolver.bind_clumps. Free (non-clump) spheres are not part of this;
    append them separately with clump id -1.
    """
    xyz_parts, r_parts, id_parts = [], [], []
    offset = 0
    for member_xyz, member_r, cid_local in sources:
        cid = np.asarray(cid_local, dtype=np.int64)
        xyz_parts.append(np.asarray(member_xyz, dtype=np.float64).reshape(-1, 3))
        r_parts.append(np.asarray(member_r, dtype=np.float64).reshape(-1))
        id_parts.append(cid + offset)
        offset += (int(cid.max()) + 1) if len(cid) else 0
    if not xyz_parts:
        return (np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int32))
    return (np.vstack(xyz_parts), np.concatenate(r_parts),
            np.concatenate(id_parts).astype(np.int32))
