"""Scene executor: declarative Scene -> DEMSolver -> frames + machine-readable
RunReport. The imperative counterpart of simtalks.schema; the only place an
agent-facing JSON becomes solver calls.
"""

import json
import math
import os

import numpy as np

from .schema import Scene
from .particle.engine import DEMSolver, INACTIVE, stable_timestep
from .particle.generate import (pack_box, pack_poly, park_inactive, DiskInjector,
                       ClumpTemplate, stamp_clumps, assemble_clump_sources)
from .io.h5io import H5Writer
from .io.meshio import load_stl
from .particle.psd import sample_radii


def _beta_from_restitution(e):
    ln = math.log(e)
    return -ln / math.sqrt(ln * ln + math.pi * math.pi)


def _materials_to_dicts(scene: Scene):
    out = []
    for m in scene.materials:
        d = {"mu": m.friction, "mu_r": m.rolling_friction}
        if m.ct is not None:
            d["ct"] = m.ct
        if scene.contact_model.type == "linear":
            d["kn"] = m.kn
            if m.cn is not None:
                d["cn"] = m.cn
            if m.kt is not None:
                d["kt"] = m.kt
        else:
            d["E"] = m.young
            d["nu"] = m.poisson
            if m.restitution is not None:
                d["beta"] = _beta_from_restitution(m.restitution)
        out.append(d)
    return out


def _build_clump_template(spec):
    if spec.shape == "explicit":
        return ClumpTemplate(spec.offsets, spec.radii, name=spec.name)
    if spec.shape == "dumbbell":
        return ClumpTemplate.dumbbell(
            spec.radius, separation=spec.separation, name=spec.name)
    if spec.shape == "linear":
        return ClumpTemplate.linear(
            spec.radius, spec.n, overlap=spec.overlap or 0.0, name=spec.name)
    if spec.shape == "triangle":
        return ClumpTemplate.triangle(spec.radius, name=spec.name)
    if spec.shape == "tetrahedron":
        return ClumpTemplate.tetrahedron(spec.radius, name=spec.name)
    raise ValueError(f"unknown clump template shape {spec.shape}")  # pragma: no cover


def build(scene: Scene):
    """Construct DEMSolver + injector plan from a validated Scene."""
    mat_index = {m.name: i for i, m in enumerate(scene.materials)}
    densities = {m.name: m.density for m in scene.materials}
    clump_templates = {
        spec.name: _build_clump_template(spec)
        for spec in scene.clump_templates
    }

    # --- resolve particle sources -> initial arrays + injector specs -------
    xs, rs, ms, mats, vs = [], [], [], [], []
    injector_specs = []
    clump_sources = []
    clump_mass_parts = []
    clump_mat_parts = []
    for src in scene.particles:
        if src.kind == "explicit":
            pos = np.asarray(src.positions, dtype=np.float64)
            n_s = len(pos)
            xs.append(pos)
            vs.append(np.asarray(src.velocities, dtype=np.float64)
                      if src.velocities is not None else np.zeros((n_s, 3)))
            r_s = (np.asarray(src.radii, dtype=np.float64)
                   if src.radii is not None else np.full(n_s, src.radius))
            rs.append(r_s)
            rho = densities[src.material]
            ms.append(4 / 3 * math.pi * r_s**3 * rho)
            mats.append(np.full(n_s, mat_index[src.material], dtype=np.int32))
        elif src.kind == "packed_bed":
            if src.size is not None:
                # independent child streams: radii sampling vs packer placement
                ss = np.random.SeedSequence(src.seed).spawn(2)
                r_s = sample_radii(src.size, src.count,
                                   rng=np.random.default_rng(ss[0]))
                pos = pack_poly(r_s, src.region_lo, src.region_hi, seed=ss[1])
            else:
                phi = src.target_phi if src.target_phi is not None else 0.64
                pos, r_pack = pack_box(src.count, src.region_lo,
                                       src.region_hi,
                                       target_phi=phi, seed=src.seed)
                r_s = np.full(len(pos), r_pack)
            xs.append(np.asarray(pos, dtype=np.float64))
            vs.append(np.zeros((len(pos), 3)))
            rs.append(r_s)
            rho = densities[src.material]
            ms.append(4 / 3 * math.pi * r_s**3 * rho)
            mats.append(np.full(len(pos), mat_index[src.material], dtype=np.int32))
        elif src.kind == "clump":
            rng = (np.random.default_rng(src.seed)
                   if src.orientations == "random" else None)
            stamped = stamp_clumps(
                clump_templates[src.template],
                src.positions,
                orientations=src.orientations,
                rng=rng)
            clump_sources.append(stamped)
            r_s = stamped[1]
            rho = densities[src.material]
            clump_mass_parts.append(4 / 3 * math.pi * r_s**3 * rho)
            clump_mat_parts.append(
                np.full(len(r_s), mat_index[src.material], dtype=np.int32))
        elif src.kind == "injector":
            injector_specs.append(src)
        else:                                            # pragma: no cover
            raise ValueError(f"unknown source kind {src.kind}")

    clump_start = int(sum(len(a) for a in xs))
    clump_member_ids = np.zeros(0, dtype=np.int32)
    if clump_sources:
        member_xyz, member_r, clump_member_ids = assemble_clump_sources(
            clump_sources)
        xs.append(member_xyz)
        vs.append(np.zeros((len(member_xyz), 3)))
        rs.append(member_r)
        ms.append(np.concatenate(clump_mass_parts))
        mats.append(np.concatenate(clump_mat_parts))

    n_static = int(sum(len(a) for a in xs))
    n_inject = int(sum(s.count for s in injector_specs))
    n = n_static + n_inject
    if n == 0:
        raise ValueError("scene has no particles")

    x = np.vstack(xs) if xs else np.zeros((0, 3))
    v = np.vstack(vs) if vs else np.zeros((0, 3))
    r = np.concatenate(rs) if rs else np.zeros(0)
    m = np.concatenate(ms) if ms else np.zeros(0)
    mt = np.concatenate(mats) if mats else np.zeros(0, dtype=np.int32)
    # parked injector particles appended at the end; per-spec radii sampled
    # here so masses/inertia are final before DEMSolver construction
    injector_radii = []
    for s in injector_specs:
        rho = densities[s.material]
        if s.size is not None:
            # spawned child stream: keeps radii independent of the
            # DiskInjector placement stream (which consumes raw s.seed)
            child = np.random.SeedSequence(s.seed).spawn(1)[0]
            r_s = sample_radii(s.size, s.count,
                               rng=np.random.default_rng(child))
        else:
            r_s = np.full(s.count, s.radius)
        injector_radii.append(r_s)
        x = np.vstack([x, np.zeros((s.count, 3))])
        v = np.vstack([v, np.zeros((s.count, 3))])
        r = np.concatenate([r, r_s])
        m = np.concatenate([m, 4 / 3 * math.pi * r_s**3 * rho])
        mt = np.concatenate([mt, np.full(s.count, mat_index[s.material],
                                         dtype=np.int32)])

    # --- mesh boundaries (any count, each with material + rigid motion) ----
    mesh_specs = []
    for mb in scene.mesh_boundaries:
        mv, mf = load_stl(mb.stl_path)
        mv = mv + np.asarray(mb.translate, dtype=np.float32)
        mesh_specs.append({"vertices": mv, "faces": mf,
                           "material": mat_index[mb.material],
                           "velocity": mb.velocity, "omega": mb.omega,
                           "pivot": mb.pivot})

    # contact-history slots sized from the PSD spread: a large sphere coated
    # by the smallest ones carries far more than the monodisperse kissing
    # number (surface cap packing ~0.9069 -> N ~ 1.814/(1-cos t),
    # sin t = r_min/(r_max+r_min)). Monodisperse keeps the default 16.
    build_warnings = []
    k_slots = 16
    ratio = float(r.max() / r.min())
    if ratio > 1.001:
        sin_t = 1.0 / (1.0 + ratio)
        n_est = 1.814 / (1.0 - math.sqrt(1.0 - sin_t * sin_t))
        k_slots = int(min(64, max(16, math.ceil(n_est) + 4)))  # +4 walls/mesh
        if math.ceil(n_est) + 4 > 64:
            build_warnings.append(
                f"size ratio r_max/r_min = {ratio:.2f}: largest particles "
                f"can geometrically carry ~{n_est:.0f} contacts but "
                "contact-history slots are capped at 64 — excess contacts "
                "degrade to history-free friction (slot-overflow counter "
                "is BACKLOG)")

    bonds = scene.bonds
    liquid_bridge = (scene.liquid_bridge.model_dump()
                     if scene.liquid_bridge else None)
    # L1->L2 ABI factory boundary: assemble the DEM solver spec (scene -> __init__
    # kwargs) and construct through the Solver ABI factory, not the raw constructor.
    # Scene orchestration below (set_state / clumps / injectors / bonds) is NOT part
    # of the spec — it stays in the executor.
    dem_spec = dict(
        n=n, radius=r, mass=m,
        box_lo=scene.domain.lo, box_hi=scene.domain.hi,
        model=scene.contact_model.type,
        k_slots=k_slots,
        materials=_materials_to_dicts(scene), mat=mt,
        wall_material=mat_index[scene.domain.wall_material],
        meshes=mesh_specs,
        periodic=scene.domain.periodic,
        open_faces=scene.domain.open_faces,
        bond_kn=bonds.kn if bonds else 0.0,
        bond_ks=(bonds.ks if bonds and bonds.ks else None),
        bond_sigma_c=bonds.sigma_c if bonds else 1e30,
        bond_tau_c=bonds.tau_c if bonds else 1e30,
        bond_lambda=bonds.radius_factor if bonds else 1.0,
        global_damping=scene.solver.global_damping,
        liquid_bridge=liquid_bridge,
        gravity=scene.solver.gravity,
        device=scene.solver.device,
    )
    sim = DEMSolver.from_spec(dem_spec)
    sim.set_state(x=x, v=v)
    if len(clump_member_ids):
        clump_ids = np.full(n, -1, dtype=np.int32)
        stop = clump_start + len(clump_member_ids)
        clump_ids[clump_start:stop] = clump_member_ids
        sim.bind_clumps(clump_ids)
    # surfaced into the RunReport by run(); build() keeps its 2-tuple return
    sim._build_warnings = build_warnings

    injectors = []
    if injector_specs:
        base = n_static
        for k_src, (s, r_s) in enumerate(zip(injector_specs, injector_radii)):
            idx = range(base, base + s.count)
            # stagger parking lines per source: park_inactive restarts its
            # x-offset enumeration every call, so a shared anchor would park
            # the k-th particles of two sources at coincident coordinates
            anchor = (np.array([sim.box_hi[0], sim.box_hi[1], sim.box_hi[2]])
                      + 10.0 * sim.max_radius)
            anchor[1] += 3.0 * sim.max_radius * k_src
            park_inactive(sim, idx, anchor=anchor)
            # lattice pitch from the largest radius in this source keeps
            # birth overlap-free for every sampled pair
            inj = DiskInjector(sim, center=s.center, radius=s.disk_radius,
                               direction=s.direction, speed=s.speed,
                               rate=s.rate, mass_rate=s.mass_rate,
                               particle_radius=float(r_s.max()),
                               seed=s.seed, start_time=s.start_time,
                               end_time=s.end_time, recycle=s.recycle)
            inj.pool = [int(i) for i in idx]
            injectors.append(inj)
            base += s.count

    if bonds:
        nb = sim.bond_particles(gap_factor=bonds.gap_factor)
        if nb == 0:
            raise ValueError("bond spec given but no bonds created")

    return sim, injectors


def _auto_dt(scene: Scene, sim):
    if scene.solver.dt != "auto":
        return float(scene.solver.dt)
    r_min = float(sim.radius.numpy().min())
    m_min = float(sim.mass.numpy().min())
    if scene.contact_model.type == "linear":
        kn_max = max(m_.kn for m_ in scene.materials)
        dt = stable_timestep("linear", radius=r_min, mass=m_min, kn=kn_max)
    else:
        g_min = min(m_.young / (2 * (1 + m_.poisson)) for m_ in scene.materials)
        rho_max = max(m_.density for m_ in scene.materials)
        dt = stable_timestep("hertz", radius=r_min, density=rho_max,
                             shear_modulus=g_min)
    # bonds are usually the stiffest elements; schema allows ks > kn
    if scene.bonds:
        k_stiffest = max(scene.bonds.kn,
                         scene.bonds.ks or 0.4 * scene.bonds.kn)
        k_ax = k_stiffest * math.pi * r_min**2
        dt = min(dt, 0.2 * math.sqrt((m_min / 2.0) / k_ax))
    return dt


def _is_shortfall(demanded, residual, atom):
    """No-silent-truncation reporting predicate (project rule; cf. ISSUES I-3).

    True iff the factory left at least one *emittable unit* of demand unmet.
    ``atom`` is the smallest emittable unit — 1.0 in particle-rate mode, the
    lightest pooled particle mass in mass-rate mode. A residual below one atom
    legitimately idles (you cannot emit a fraction of a particle), so it is
    not a shortfall. Crucially there is NO relative (percent-of-demand) gate:
    the prior ``residual / demanded > 0.05`` test silently swallowed sub-5%
    losses, whose absolute magnitude scales with demand (e.g. 400 of 10000).
    """
    return demanded > 0 and residual > 1e-9 and residual >= atom


def run(scene: Scene, progress=None, return_sim=False):
    """Execute a Scene. Returns a machine-readable report dict
    (or (report, sim) when return_sim=True, e.g. for the MCP server)."""
    sim, injectors = build(scene)
    dt = _auto_dt(scene, sim)
    steps = int(round(scene.solver.duration / dt))
    if steps == 0:
        raise ValueError("duration must produce at least one step (duration >= dt/2)")
    out_dir = scene.output.directory
    if scene.output.frame_interval > 0:
        frame_every = int(round(scene.output.frame_interval / dt))
        if frame_every == 0:
            raise ValueError("frame_interval 必须 ≥ dt")
    else:
        frame_every = 0
    h5_writer = None
    needs_h5 = "h5" in scene.output.formats
    has_output_dir = bool(frame_every) or needs_h5
    if has_output_dir:
        os.makedirs(out_dir, exist_ok=True)
    if needs_h5:
        h5_writer = H5Writer(os.path.join(out_dir, "result.h5"),
                             sim, scene.description)

    frames = []
    e_hist = []
    try:
        for s_i in range(steps):
            sim.step(dt)
            for inj in injectors:
                inj.update(sim.time, dt)
            if frame_every and (s_i + 1) % frame_every == 0:
                k = len(frames)
                if "vtp" in scene.output.formats:
                    from .io.viz import dump_frame
                    xs, vs_ = sim.get_state()
                    mask = (sim.flags.numpy() & INACTIVE) == 0
                    dump_frame(os.path.join(out_dir, f"frame_{k:04d}.vtp"),
                               xs[mask], sim.radius.numpy()[mask], vs_[mask])
                if h5_writer is not None:
                    h5_writer.write_frame(sim)
                e = sim.energy()
                e["time"] = sim.time
                e_hist.append(e)
                frames.append({"index": k, "time": sim.time})
                if progress:
                    progress(s_i + 1, steps, e)

        xs, vs_ = sim.get_state()
        mask = (sim.flags.numpy() & INACTIVE) == 0
        speed = np.linalg.norm(vs_[mask], axis=1) if mask.any() else np.zeros(1)
        e = sim.energy()
        report = {
            "scene": scene.description,
            "n_particles": int(sim.n),
            "n_active": int(mask.sum()),
            "steps": steps, "dt": dt, "duration": sim.time,
            "bonds_intact": sim.bond_count() if sim.has_bonds else None,
            "final": {
                "ke": e["ke"], "pe_contact": e["pe_contact"],
                "max_speed": float(speed.max()),
                "finite": bool(np.isfinite(xs).all() and np.isfinite(vs_).all()),
            },
            "removed": sim.removed_count(),
            "slot_overflow": sim.slot_overflow_count(),
            "frames": frames,
            "energy_history": e_hist,
            "output_dir": out_dir if has_output_dir else None,
        }
        if injectors:
            report["injectors"] = [
                {"center": list(inj.center), "injected": inj.injected,
                 "injected_mass": inj.injected_mass,
                 "recycled": inj.recycled, "parked": len(inj.pool)}
                for inj in injectors]
        # agent-readable warnings (no silent caps). Shortfall is judged by
        # the residual quota — the exact unmet demand accumulated while the
        # factory was open — not by pool state (a recycle factory's parked
        # pool is by design, but its rate shortfall is still a shortfall)
        warnings = list(getattr(sim, "_build_warnings", []))
        if report["slot_overflow"] > 0:
            warnings.append(
                f"{report['slot_overflow']} particle-particle contact-sides "
                "ran history-free at the final step because the contact-history"
                " table overflowed (coordination number > k_slots); both sides "
                "degrade together so forces stay Newton-consistent, but their "
                "tangential/rolling history is lost. Raise k_slots if this is "
                "large.")
        for inj in injectors:
            center = tuple(round(c, 3) for c in inj.center)
            t_close = (min(inj.end_time, sim.time)
                       if inj.end_time is not None else sim.time)
            open_t = t_close - inj.start_time
            if open_t <= 0:
                warnings.append(
                    f"injector at {center}: factory never opened "
                    f"(start_time {inj.start_time:g} s >= run end "
                    f"{sim.time:.4g} s); injected 0")
                continue
            if inj.mass_rate is not None:
                demanded, unit = inj.mass_rate * open_t, "kg"
                # smallest emittable unit: a residual below the LIGHTEST
                # available particle legitimately idles (can't emit a
                # fraction of a particle). min, not max — max hid shortfalls
                # up to the heaviest pooled particle.
                owned_masses = [inj._mass_np[i] for i in inj._owned]
                atom = float(min(owned_masses)) if owned_masses else 0.0
            else:
                demanded, unit = inj.rate * open_t, "particles"
                atom = 1.0
            residual = inj.unmet_demand()
            if _is_shortfall(demanded, residual, atom):
                warnings.append(
                    f"injector at {center}: unmet demand {residual:.4g} "
                    f"{unit} of {demanded:.4g} requested while open — "
                    f"throughput limited by disk capacity "
                    f"({inj.capacity}/batch), pool depth"
                    + (", or exit/recycle rate" if inj.recycle else "")
                    + f"; injected {inj.injected}, {len(inj.pool)} parked")
        if warnings:
            report["warnings"] = warnings
        if has_output_dir:
            with open(os.path.join(out_dir, "report.json"), "w",
                      encoding="utf-8") as f:
                json.dump(report, f, indent=1)
        if return_sim:
            return report, sim
        return report
    finally:
        if h5_writer is not None:
            h5_writer.close()


def run_json(scene_json, progress=None):
    """Validate + run a scene given as JSON text or dict (agent entry point)."""
    if isinstance(scene_json, str):
        scene = Scene.model_validate_json(scene_json)
    else:
        scene = Scene.model_validate(scene_json)
    return run(scene, progress=progress)
