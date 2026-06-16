"""T3 industrial case: screw conveyor, replicated from an EDEM benchmark deck.

300k spheres (R=2.25mm) in a hopper-fed inclined screw conveyor; the screw
rotates at 300 deg/s about its inclined axis. Initial particle state is the
EDEM snapshot at t=3.0s; simtalks then advances `--duration` seconds with the
SAME physics (Hertz-Mindlin no-slip + standard rolling friction) and the same
fixed dt (4e-6 s, 6.3% Rayleigh) for an apples-to-apples wall-time
comparison against EDEM / other DEM codes on this exact deck.

    python scripts/case_screw_conveyor.py --case <edem_case_dir> \
        --device cuda --duration 10
"""

import argparse
import json
import math
import os
import time as wall

import numpy as np

from simtalks.sim import DemSim
from simtalks.edem_import import load_edem_case

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "report_screw")
DEFAULT_CASE = (r"C:\Users\Rui\Documents\WXWork\1688850548834625\Cache\File"
                r"\2026-02\GPU_efficiency_test_edem\GPU_efficiency_test_edem")


def build(case, device=None, k_slots=12, mesh_gate=True):
    bulk, equip = case["materials"]
    e_pp = case["interactions"][("BulkMaterial 1", "BulkMaterial 1")]
    # both EDEM interaction rows are identical (e=0.3, mu_s=0.3, mu_r=0.1),
    # and our series/min/geo-mean pair-combination rules reproduce per-pair
    # values exactly for identical-per-material inputs.
    def to_mat(m):
        e_mod = 2.0 * m["shear_mod"] * (1.0 + m["poisson"])
        ln = math.log(e_pp["restitution"])
        beta = -ln / math.sqrt(ln * ln + math.pi * math.pi)
        return {"E": e_mod, "nu": m["poisson"], "beta": beta,
                "mu": e_pp["mu_s"], "mu_r": e_pp["mu_r"]}

    r_p = case["particle_radius"]
    rho = bulk["density"]
    mass = 4.0 / 3.0 * math.pi * r_p**3 * rho
    n = len(case["position"])

    meshes = [{"vertices": m["vertices"], "faces": m["faces"], "material": 1,
               "omega": tuple(m["omega"]), "pivot": tuple(m["pivot"])}
              for m in case["meshes"]]

    sim = DemSim(
        n=n, radius=r_p, mass=mass,
        box_lo=tuple(case["domain_lo"]), box_hi=tuple(case["domain_hi"]),
        model="hertz",
        materials=[to_mat(bulk), to_mat(equip)],
        mat=np.zeros(n, dtype=np.int32), wall_material=1,
        meshes=meshes,
        # EDEM domain semantics: no box walls, leaving the domain = deletion
        open_faces=(True,) * 6,
        # opt into the mesh broad-phase gate (prescribed screw motion; validated
        # bitwise-identical to the BVH path on this exact mesh). --gate off
        # disables it for the A/B speedup measurement.
        mesh_gate=mesh_gate,
        gravity=tuple(case["gravity"]),
        device=device, k_slots=k_slots,
    )
    sim.set_state(x=case["position"], v=case["velocity"],
                  w=case["angular_velocity"])
    return sim, mass


def pack_case(case, path):
    """Compact, portable snapshot of the imported case (~12 MB vs 245 MB)."""
    blobs = {"gravity": case["gravity"], "particle_radius":
             np.float64(case["particle_radius"]),
             "domain_lo": case["domain_lo"], "domain_hi": case["domain_hi"],
             "time": np.float64(case["time"]),
             "position": case["position"].astype(np.float32),
             "velocity": case["velocity"].astype(np.float32),
             "angular_velocity": case["angular_velocity"].astype(np.float32),
             "mat_bulk": np.array([case["materials"][0]["poisson"],
                                   case["materials"][0]["shear_mod"],
                                   case["materials"][0]["density"]]),
             "mat_equip": np.array([case["materials"][1]["poisson"],
                                    case["materials"][1]["shear_mod"],
                                    case["materials"][1]["density"]]),
             "inter": np.array([
                 case["interactions"][("BulkMaterial 1", "BulkMaterial 1")][k]
                 for k in ("restitution", "mu_s", "mu_r")]),
             "n_mesh": np.int32(len(case["meshes"]))}
    for i, m in enumerate(case["meshes"]):
        blobs[f"mesh{i}_v"] = m["vertices"].astype(np.float32)
        blobs[f"mesh{i}_f"] = m["faces"]
        blobs[f"mesh{i}_omega"] = m["omega"]
        blobs[f"mesh{i}_pivot"] = m["pivot"]
    np.savez_compressed(path, **blobs)


def unpack_case(path):
    d = np.load(path)
    inter = {"restitution": float(d["inter"][0]), "mu_s": float(d["inter"][1]),
             "mu_r": float(d["inter"][2])}
    case = {"time": float(d["time"]), "gravity": d["gravity"],
            "particle_radius": float(d["particle_radius"]),
            "domain_lo": d["domain_lo"], "domain_hi": d["domain_hi"],
            "position": d["position"], "velocity": d["velocity"],
            "angular_velocity": d["angular_velocity"],
            "materials": [
                {"name": "BulkMaterial 1", "poisson": float(d["mat_bulk"][0]),
                 "shear_mod": float(d["mat_bulk"][1]),
                 "density": float(d["mat_bulk"][2])},
                {"name": "EquipMaterial 1", "poisson": float(d["mat_equip"][0]),
                 "shear_mod": float(d["mat_equip"][1]),
                 "density": float(d["mat_equip"][2])}],
            "interactions": {("BulkMaterial 1", "BulkMaterial 1"): inter,
                             ("BulkMaterial 1", "EquipMaterial 1"): inter},
            "meshes": [{"vertices": d[f"mesh{i}_v"], "faces": d[f"mesh{i}_f"],
                        "omega": d[f"mesh{i}_omega"],
                        "pivot": d[f"mesh{i}_pivot"],
                        "moving": bool(np.abs(d[f"mesh{i}_omega"]).max() > 0)}
                       for i in range(int(d["n_mesh"]))]}
    return case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=DEFAULT_CASE)
    ap.add_argument("--pack", default=None,
                    help="write portable npz of the case and exit")
    ap.add_argument("--from-pack", default=None,
                    help="build from a packed npz instead of the EDEM dir")
    ap.add_argument("--device", default=None)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=4e-6,
                    help="EDEM used fixed 4e-6 s")
    ap.add_argument("--mesh-every", type=int, default=5,
                    help="screw BVH refit cadence (steps)")
    ap.add_argument("--gate", choices=["on", "off"], default="on",
                    help="mesh broad-phase gate (on=fast; off=BVH, for A/B speedup)")
    ap.add_argument("--k-slots", type=int, default=12,
                    help="contact-history slots/particle (sweep for overflow study)")
    ap.add_argument("--frame-interval", type=float, default=0.5,
                    help="VTP dump interval (sim s)")
    ap.add_argument("--metrics-interval", type=float, default=0.05,
                    help="progress/metrics interval (sim s)")
    ap.add_argument("--grid-domain", action="store_true", default=True,
                    help="size hash grid to domain/cell (profile win)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="run only N steps (sanity mode)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.from_pack:
        case = unpack_case(args.from_pack)
    else:
        case = load_edem_case(args.case, time=3.0)
    if args.pack:
        pack_case(case, args.pack)
        print(f"packed -> {args.pack}")
        return
    print(f"loaded EDEM snapshot t={case['time']:.6f}s "
          f"n={len(case['position'])}")
    sim, mass = build(case, device=args.device, k_slots=args.k_slots,
                      mesh_gate=(args.gate == "on"))
    sim.mesh_advance_every = max(1, args.mesh_every)
    print(f"mesh_gate={args.gate}  k_slots={args.k_slots}")
    # screw flight tip surface speed = |omega| * r_tip (a particle steadily
    # driven by the flight cannot exceed this; |v| above it = energy injection)
    om = np.asarray(case["meshes"][1]["omega"], float)
    piv = np.asarray(case["meshes"][1]["pivot"], float)
    sv = case["meshes"][1]["vertices"].astype(float) - piv
    ax_hat = om / (np.linalg.norm(om) + 1e-30)
    r_perp = np.linalg.norm(sv - np.outer(sv @ ax_hat, ax_hat), axis=1)
    flight_speed = float(np.linalg.norm(om) * r_perp.max())
    print(f"flight tip surface speed = {flight_speed:.3f} m/s")
    if args.grid_domain:
        import warp as wp
        cell = 2.0 * float(sim.max_radius)
        lo = np.array(case["domain_lo"]); hi = np.array(case["domain_hi"])
        dims = [int(min(256, max(8, math.ceil((hi[a] - lo[a]) / cell))))
                for a in range(3)]
        sim.grid = wp.HashGrid(dims[0], dims[1], dims[2], device=sim.device)
        print("hash grid dims:", dims)
    dt = args.dt
    steps = args.smoke if args.smoke else int(round(args.duration / dt))
    frame_every = (int(round(args.frame_interval / dt))
                   if args.frame_interval > 0 else 0)
    metrics_every = (int(round(args.metrics_interval / dt))
                     if args.metrics_interval > 0 else 0)

    # conveying metric: axial progress along the screw axis
    axis = -case["meshes"][1]["omega"]
    axis = axis / np.linalg.norm(axis)
    x0 = sim.get_state()[0]
    s0 = x0 @ axis.astype(np.float32)
    s_mid = float(np.quantile(s0, 0.99) + 0.05)   # plane ahead of the bed

    print(f"steps={steps} dt={dt:g} mesh_every={sim.mesh_advance_every} "
          f"axis={np.round(axis,4)} s_mid={s_mid:.3f}")
    metrics = []
    t0 = wall.perf_counter()
    t_last = t0
    last_metric_step = 0
    for s_i in range(steps):
        sim.step(dt)
        if metrics_every and (s_i + 1) % metrics_every == 0:
            xs, vs = sim.get_state()
            fin = bool(np.isfinite(xs).all())
            conveyed = int((xs @ axis.astype(np.float32) > s_mid).sum())
            speed = np.linalg.norm(vs, axis=1)
            now = wall.perf_counter()
            rate = (s_i + 1 - last_metric_step) * sim.n / (now - t_last)
            t_last = now
            last_metric_step = s_i + 1
            removed = sim.removed_count()
            p50, p90, p99 = np.percentile(speed, [50, 90, 99])
            n_fast = int((speed > flight_speed).sum())   # particles above flight speed
            # velocity decomposition about the screw axis: axial(=conveying) /
            # circumferential(=spinning with the screw) / radial. Discriminates
            # "spins with screw" (circ dominates) from "axial churning" (|axial|
            # there but net ~0) vs EDEM's axial-with-net-forward.
            axf = axis.astype(np.float32)
            vax = vs @ axf                               # signed axial
            rel = xs - piv.astype(np.float32)
            rvec = rel - np.outer(rel @ axf, axf)        # radial position from axis
            rhat = rvec / (np.linalg.norm(rvec, axis=1, keepdims=True) + 1e-9)
            chat = np.cross(np.broadcast_to(axf, rhat.shape), rhat)
            v_circ = (vs * chat).sum(1)
            v_rad = (vs * rhat).sum(1)
            mean_vax = float(vax.mean())                 # NET axial (conveying)
            abs_ax = float(np.abs(vax).mean())
            abs_circ = float(np.abs(v_circ).mean())
            abs_rad = float(np.abs(v_rad).mean())
            frac_fwd = float((vax > 0.01).mean())
            metrics.append({"t": round(sim.time, 4), "conveyed": conveyed,
                            "removed": removed,
                            "max_v": float(speed.max()),
                            "mean_v": float(speed.mean()),
                            "p50": float(p50), "p90": float(p90), "p99": float(p99),
                            "n_above_flight": n_fast,
                            "mean_vax": mean_vax, "frac_fwd": frac_fwd,
                            "abs_axial": abs_ax, "abs_circ": abs_circ,
                            "abs_radial": abs_rad,
                            "pps": rate, "finite": fin})
            print(f"t={sim.time:7.3f}s conveyed={conveyed:6d} rem={removed:6d} "
                  f"net_vax={mean_vax:+.4f} fwd={frac_fwd:.0%} "
                  f"|ax|/|circ|/|rad|={abs_ax:.3f}/{abs_circ:.3f}/{abs_rad:.3f} "
                  f"|v|p90/max={p90:.3f}/{speed.max():.2f} pps={rate:,.0f}",
                  flush=True)
            if not fin:
                print("NON-FINITE STATE — aborting")
                break
        if frame_every and (s_i + 1) % frame_every == 0:
            try:
                from simtalks.viz import dump_frame
                xs, vs = sim.get_state()
                dump_frame(os.path.join(
                    OUT, f"screw_{(s_i+1)//frame_every:04d}.vtp"),
                    xs, case["particle_radius"], vs)
            except Exception as exc:   # never silently lose frames
                print(f"FRAME DUMP FAILED at t={sim.time:.3f}: {exc}",
                      flush=True)
    sim.synchronize()
    elapsed = wall.perf_counter() - t0

    summary = {
        "n": sim.n, "steps": steps, "dt": dt,
        "sim_time": steps * dt, "wall_s": round(elapsed, 1),
        "particle_steps_per_s": round(sim.n * steps / elapsed),
        "wall_per_sim_second": round(elapsed / (steps * dt), 1),
        "mesh_advance_every": sim.mesh_advance_every,
        "device": str(sim.device), "metrics": metrics,
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}))


if __name__ == "__main__":
    main()
