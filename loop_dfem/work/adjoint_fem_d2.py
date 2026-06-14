"""D2 — gradient through the DEM->FEM coupling: dL/dE under a frozen DEM contact
load, by the same fixed-point adjoint as D1.

WHY D2 == D1 + frozen load (D2_preresearch.md verdict, E-confirmed):
For theta = E with a ONE-WAY rigid mesh, the assembled FEM nodal load _fem_fext
is a DETACHED constant: the active set / contact point / barycentric routing are
all decided against the rigid mesh and the DEM material -- none depend on the FEM
E (particle_fem.py:9-14 static guard; sim.py:541 active set is pure geometry).
So  d f_ext / dE = 0  exactly, and the frozen-contact-set adjoint IS the true
total derivative -- no missing d(set)/dE term, no contact-freeze module needed
(that is only for the position/mu axes).  D2 is therefore the D1 K-VJP CG adjoint
with f_ext = the frozen DEM load.

SEAM (D2_preresearch §5 risk #1, E-verified in code):
The production FemCoupler is fp32 end to end -- it wraps FemSolid (fp32, bakes
float(lam/mu) -> material structurally NON-differentiable, fem_explicit.py:470)
and assembles _fem_fext in fp32 (particle_fem.py:340/397).  So we must NOT
differentiate the coupler.  We use it ONLY to PRODUCE the load (settle the DEM on
the rigid mesh), snapshot _fem_fext, cast to fp64 once, and differentiate a FRESH
fp64 DiffFemForward with that constant load.  The adjoint path is fp64 throughout.

COMMON-MODE (E finding): the D2 gate is  adjoint dL/dE  vs  central-FD dL/dE, BOTH
consuming the identical frozen fp64 load.  Any error in the load value (its fp32
origin, any face mis-routing) is therefore common-mode and CANCELS in the
comparison -- it shifts L's value, not the E-sensitivity.  The ONLY thing that
breaks the gate is differentiating the wrong (fp32 FemSolid) forward.  (Load
fidelity matters for D3 physical calibration, not for the D2 self-consistency.)

Guardrails (D2_preresearch §5): (1) bidirectional=False one-way rigid mesh;
(2) non-marginal -- every active contact interior, min|delta| comfortably > 0;
(3) MODEL_LINEAR first (no Hertz sqrt kink); (4) detached fp64 f_ext into a fp64
DiffFemForward; (5) ask FEM-S if the _fem_fext snapshot interface is unclear.

Reuses adjoint_fem.fem_adjoint_grad (the D1 symmetric-K CG adjoint) unchanged.
Smoke gate G2: frozen adjoint dL/dE vs central FD (same frozen load) rel << 1e-3.
"""
import math
import sys
from pathlib import Path

import numpy as np
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from simtalks.solid.fem_explicit import FemSolid                  # noqa: E402
from simtalks.coupling.particle_fem import FemCoupler             # noqa: E402
from simtalks.sim import DemSim                                   # noqa: E402
from scripts.fem_coupling_ref import column_with_particles       # noqa: E402
from adjoint_fem import fem_adjoint_grad, fem_forward            # noqa: E402

wp.init()
DEV = "cpu"


def build_frozen_load(kn=1.0e2, cn=None, mu=0.0, dt=1.0e-5, max_steps=60000,
                      settle_vtol=1.0e-5, check_every=500, fem_E=1.0e5,
                      verbose=True):
    """Settle a small DEM pack on the FEM column's top face through the
    production one-way FemCoupler, then snapshot the assembled nodal load.

    Returns (column, f_ext_fp64 [n_node,3], diag).  The coupler/FemSolid are fp32
    and used ONLY to produce the load; the returned f_ext is a detached fp64
    constant (theta-independent: one-way rigid mesh).

    kn soft enough that the settled overlap delta = m g / kn is comfortably > 0
    (guardrail 2: away from grazing); cn defaults to ~critical 2*sqrt(m*kn).
    """
    scene = column_with_particles()
    col = scene.column
    n_p = scene.particle_positions.shape[0]
    r_p = scene.particle_radius
    if cn is None:
        cn = 2.0 * math.sqrt(scene.particle_mass * kn)   # ~critical -> fast settle

    sim = DemSim(
        n=n_p, radius=r_p, mass=scene.particle_mass,
        box_lo=(-1.0, -1.0, -1.0), box_hi=(1.0, 1.0, 1.0),
        model="linear", kn=kn, cn=cn, mu=mu,
        open_faces=(False,) * 6, gravity=scene.gravity,
        meshes=[scene.dem_mesh], device=DEV)
    sim.x = wp.array(scene.particle_positions.astype(np.float32),
                     dtype=wp.vec3, device=DEV)

    fem32 = FemSolid(col.nodes, col.elements, E=fem_E, nu=0.0, rho=1000.0,
                     fixed_nodes=col.bottom_nodes.astype(np.int32),
                     device=DEV, global_damping=1000.0)
    coupler = FemCoupler(fem32)                       # bidirectional=False default
    bound = coupler.bind(sim, 0, vertex_to_node=col.vertex_to_node.astype(np.int32))
    if bound is not None:
        coupler = bound
    assert coupler.bidirectional is False, "guardrail 1: one-way only"
    sim.register_coupler(coupler)
    mesh0 = sim.meshes[0].points.numpy().tobytes()    # one-way: must stay frozen

    vmax = float("inf")
    steps_done = 0
    for blk in range(max_steps // check_every):
        for _ in range(check_every):
            sim.step(dt)
        steps_done += check_every
        vmax = float(np.max(np.linalg.norm(sim.v.numpy(), axis=1)))
        if verbose:
            print(f"  settle step {steps_done:6d}  max|v|={vmax:.3e}")
        if vmax < settle_vtol:
            break

    # --- snapshot the assembled nodal load (the detached constant) ----------
    f_ext32 = coupler._fem_fext.numpy()               # = fem32.f_ext (fp32)
    f_ext64 = np.ascontiguousarray(f_ext32, dtype=np.float64)

    # --- guardrail diagnostics ----------------------------------------------
    yp = sim.x.numpy()[:, 1].astype(np.float64)       # particle-center y
    delta = r_p - yp                                  # penetration below top (y=0)
    one_way_ok = (sim.meshes[0].points.numpy().tobytes() == mesh0)
    total_load = f_ext64.sum(axis=0)
    weight = n_p * scene.particle_mass * abs(scene.gravity[1])
    diag = {
        "kn": kn, "n_particles": n_p, "steps": steps_done, "vmax": vmax,
        "min_delta": float(delta.min()), "max_delta": float(delta.max()),
        "n_active": int((delta > 0).sum()),
        "total_load_y": float(total_load[1]),
        "weight": float(weight),
        "load_vs_weight_rel": abs(abs(total_load[1]) - weight) / max(weight, 1e-30),
        "one_way_mesh_frozen": one_way_ok,
        "n_loaded_nodes": int((np.linalg.norm(f_ext64, axis=1) > 0).sum()),
    }
    return col, f_ext64, diag


def d2_scene(col, f_ext64, rho=1000.0, device=DEV):
    """Scene dict for fem_adjoint_grad / fem_forward: the FEM column + the frozen
    DEM load.  Probe = top-centre node, axis = Y (the load direction)."""
    nodes = np.ascontiguousarray(col.nodes, np.float64)
    top = np.asarray(col.top_nodes, np.int64)
    # top-centre node = top node nearest the column axis (min x^2+z^2)
    rad2 = nodes[top, 0] ** 2 + nodes[top, 2] ** 2
    probe = int(top[int(np.argmin(rad2))])
    return {"nodes": nodes, "elements": np.ascontiguousarray(col.elements, np.int64),
            "rho": rho, "f_ext": f_ext64,
            "fixed_nodes": np.ascontiguousarray(col.bottom_nodes, np.int64),
            "probe_node": probe, "probe_axis": 1, "device": device}


def _central_fd_dLdE(scene, E, nu, h_rel):
    h = E * h_rel
    Lp = fem_forward(scene, (E + h, nu))["L"]
    Lm = fem_forward(scene, (E - h, nu))["L"]
    return (Lp - Lm) / (2.0 * h)


def main(E=1.0e7, nu=0.0):
    print("=" * 72)
    print("D2 — dL/dE through DEM->FEM coupling (frozen contact load)")
    print("=" * 72)
    print("[1] settle DEM pack on the FEM top face via one-way FemCoupler ...")
    col, f_ext64, diag = build_frozen_load()
    print(f"  particles={diag['n_particles']} active={diag['n_active']} "
          f"settled steps={diag['steps']} max|v|={diag['vmax']:.2e}")
    print(f"  min|delta|={diag['min_delta']:.3e}  max|delta|={diag['max_delta']:.3e} "
          f"(guardrail 2: non-marginal, comfortably > 0)")
    print(f"  total load_y={diag['total_load_y']:.4e}  weight={diag['weight']:.4e} "
          f"rel={diag['load_vs_weight_rel']:.2e}  (force-balance sanity)")
    print(f"  one-way mesh frozen (bitwise): {diag['one_way_mesh_frozen']}")
    print(f"  f_ext dtype = {f_ext64.dtype} (guardrail 4: detached fp64 constant)")

    scene = d2_scene(col, f_ext64)
    print(f"  probe node = {scene['probe_node']} axis = {scene['probe_axis']} (Y)")

    print("\n[2] fixed-point adjoint (D1 symmetric-K CG, REUSED) ...")
    r = fem_adjoint_grad(scene, theta=(E, nu))
    print(f"  rest: steps={r['rest_info']['steps']} vmax={r['rest_info']['vmax']:.2e}")
    print(f"  CG: {r['cg_iters']} iters, rel-res {r['cg_res']:.2e}")
    print(f"  symmetry self-check <Kv,w>=<v,Kw> rel = {r['sym_rel']:.2e}  (K, not leapfrog J)")
    print(f"  SPD witness v^T K v = {r['spd_witness']:.3e}")
    print(f"  L = {r['L']:.10e}   dL/dE(adjoint) = {r['dL_dE']:.10e}")

    print("\n[3] central FD on E (same frozen load -> common-mode) ...")
    fds = {}
    for h_rel in (1e-2, 1e-3, 1e-4):
        fds[h_rel] = _central_fd_dLdE(scene, E, nu, h_rel)
        print(f"  h_rel={h_rel:.0e}  FD dL/dE = {fds[h_rel]:.10e}")
    fd_conv = fds[1e-4]
    rel = abs(r["dL_dE"] - fd_conv) / max(abs(r["dL_dE"]), abs(fd_conv), 1e-300)

    print("-" * 72)
    print(f"  dL/dE adjoint = {r['dL_dE']:.10e}")
    print(f"  dL/dE FD(1e-4)= {fd_conv:.10e}   rel = {rel:.2e}")
    gate = (rel < 1e-3 and r["sym_rel"] < 1e-5 and r["dL_dE"] < 0.0
            and r["spd_witness"] > 0.0 and diag["min_delta"] > 0.0
            and diag["one_way_mesh_frozen"] and diag["n_active"] == diag["n_particles"])
    print(f"  D2-G2 SMOKE (adjoint vs FD rel<1e-3, sym<1e-5, sign<0, SPD, "
          f"non-marginal, one-way): {'PASS' if gate else 'FAIL'}")
    print(f"  ADJOINT_D2 dL/dE={r['dL_dE']:.10e} rel_fd={rel:.2e} "
          f"min_delta={diag['min_delta']:.2e} n_active={diag['n_active']}")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
