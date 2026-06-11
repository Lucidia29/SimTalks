"""Particle generation: volume packing, disk injector, packing measurement.

pack_box uses the radius-growth (expansion) method: seed many small spheres,
then grow their radius while DEM-relaxing overlaps, until the target solid
fraction or jamming. This reaches random close packing (~0.64), unlike a
poured bed (~0.60). Reference method family: Lubachevsky & Stillinger (1990);
He, Ekere & Cai (1999). Returns positions + radius for a fixed-n DemSim.
pack_poly is the polydisperse variant: prescribed radii, proportional scale
growth to s=1, loud failure on jamming (radii are never silently shrunk).

DiskInjector activates pre-allocated INACTIVE particles (fixed-n design, see
docs/result_format_spec.md) in batches on a jittered disk lattice. Overlap-free
birth is guaranteed geometrically: lattice spacing > 2r within a batch, and a
minimum time between batches so the previous batch clears the spawn plane.
"""

import math

import numpy as np

from .sim import DemSim, INACTIVE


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
        sim = DemSim(n=n, radius=r, mass=mass, box_lo=tuple(lo),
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
        sim = DemSim(n=n, radius=r_now, mass=mass, box_lo=tuple(lo),
                     box_hi=tuple(hi), model="linear", kn=kn, cn=cn,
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
    """Activates parked particles through a circular face source.

    center/axis define the disk; particles spawn on a jittered lattice on the
    disk and leave along -axis... actually along `direction` (default -axis is
    gravity-ward only if you choose it). rate is particles/second on average.
    Overlap-free by construction: in-batch lattice spacing >= spacing_factor*2r;
    consecutive batches are separated by at least (spacing_factor*2r)/speed.

    Dev-stage implementation does a host round-trip of x/v/flags on each spawn
    event; production batching on-device comes with the HDF5/IO phase.
    """

    def __init__(self, sim, center, radius, direction=(0.0, -1.0, 0.0),
                 speed=1.0, rate=100.0, particle_radius=None,
                 spacing_factor=1.1, seed=0):
        self.sim = sim
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        d = np.asarray(direction, dtype=float)
        self.dir = d / np.linalg.norm(d)
        self.speed = float(speed)
        self.rate = float(rate)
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
        self._last_batch_t = -1e30
        # pool of inactive particle indices, consumed in order
        fl = sim.flags.numpy()
        self.pool = [int(i) for i in np.where(fl & INACTIVE)[0]]
        self.injected = 0

    def update(self, t, dt):
        """Call once per step (or every few steps) with current time."""
        self._quota += self.rate * dt
        if (self._quota < 1.0 or not self.pool
                or t - self._last_batch_t < self.min_batch_gap):
            return 0
        n_spawn = min(int(self._quota), self.capacity, len(self.pool))
        if n_spawn == 0:
            return 0
        sel = self.rng.permutation(self.capacity)[:n_spawn]
        sim = self.sim
        x = sim.x.numpy()
        v = sim.v.numpy()
        fl = sim.flags.numpy()
        for kidx in sel:
            i = self.pool.pop(0)
            a, b = self.lattice[kidx]
            jit = self.rng.uniform(-0.2, 0.2, 2) * (self.pitch - 2 * self.r)
            p = (self.center + (a + jit[0]) * self.u + (b + jit[1]) * self.w)
            x[i] = p
            v[i] = self.dir * self.speed
            fl[i] &= ~INACTIVE
        import warp as wp
        sim.x = wp.array(x, dtype=wp.vec3, device=sim.device)
        sim.v = wp.array(v, dtype=wp.vec3, device=sim.device)
        sim.flags = wp.array(fl, dtype=wp.int32, device=sim.device)
        self._quota -= n_spawn
        self._last_batch_t = t
        self.injected += n_spawn
        return n_spawn
