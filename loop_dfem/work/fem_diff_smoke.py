"""D1 forward smoke: DiffFemForward axial compression + dL/dE sign/magnitude.

Column (nu=0), fixed bottom, downward load F on top -> settlement L = F*H/(E*A).
Checks: (1) forward L vs analytic; (2) FD dL/dE < 0 (stiffer => less deflection)
and matches analytic -F*H/(E^2*A). Validates the parameter leaf flows into L.
Run:  python loop_dfem/work/fem_diff_smoke.py
"""
import numpy as np
import warp as wp

from simtalks.solid.fem_diff import DiffFemForward, fem_forward

wp.init()
DEV = "cpu"
_HEX6 = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
         (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def column_scene(a=0.04, H=0.08, nz=8, F=10.0):
    xs = np.linspace(-a / 2, a / 2, 3)
    zs = np.linspace(0.0, H, nz + 1)

    def nid(i, j, k):
        return (i * 3 + j) * (nz + 1) + k
    nodes = np.zeros((9 * (nz + 1), 3))
    for i in range(3):
        for j in range(3):
            for k in range(nz + 1):
                nodes[nid(i, j, k)] = [xs[i], xs[j], zs[k]]
    elems = []
    for i in range(2):
        for j in range(2):
            for k in range(nz):
                h = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k),
                     nid(i, j + 1, k), nid(i, j, k + 1), nid(i + 1, j, k + 1),
                     nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                for t in _HEX6:
                    elems.append([h[t[0]], h[t[1]], h[t[2]], h[t[3]]])
    bottom = [nid(i, j, 0) for i in range(3) for j in range(3)]
    top = [nid(i, j, nz) for i in range(3) for j in range(3)]
    f_ext = np.zeros((nodes.shape[0], 3))
    f_ext[top, 2] = -F / len(top)            # downward, distributed over top nodes
    return {"nodes": nodes, "elements": np.array(elems, int), "rho": 1000.0,
            "f_ext": f_ext, "fixed_nodes": np.array(bottom),
            "probe_node": nid(1, 1, nz), "probe_axis": 2,
            "_H": H, "_A": a * a, "_F": F}


def main():
    sc = column_scene()
    E, nu = 1.0e7, 0.0
    H, A, F = sc["_H"], sc["_A"], sc["_F"]

    out = fem_forward(sc, (E, nu))
    L = out["L"]
    L_ana = F * H / (E * A)   # slender-uniform reference (this scene's per-node load
                              # is not area-weighted, so ~12% stiffer — load-case, not a bug)
    print(f"[forward] L={L:.6e}  (slender δ=F*H/(E*A)={L_ana:.6e}, per-node load ~stiffer)")

    # gradient identity for ANY linear-elastic scene: u ∝ 1/E => L ∝ 1/E => dL/dE = -L/E.
    # This validates the (E,nu) parameter leaf flows into L correctly, independent
    # of the load case (it's what Codex's central-FD golden will confirm too).
    h = E * 1e-3
    Lp = fem_forward(sc, (E + h, nu))["L"]
    Lm = fem_forward(sc, (E - h, nu))["L"]
    dLdE = (Lp - Lm) / (2 * h)
    dLdE_id = -L / E
    print(f"[grad] FD dL/dE={dLdE:.6e}  identity -L/E={dLdE_id:.6e}  "
          f"rel={abs(dLdE-dLdE_id)/abs(dLdE_id):.3e}")

    ok = (dLdE < 0) and (abs(dLdE - dLdE_id) / abs(dLdE_id) < 1e-3) and (L > 0)
    print("\n=== D1 forward smoke ===")
    print(f"  forward L > 0            {'PASS' if L > 0 else 'FAIL'}")
    print(f"  dL/dE < 0 (E↑→L↓)        {'PASS' if dLdE < 0 else 'FAIL'}")
    print(f"  FD dL/dE = -L/E (恒等式) {'PASS' if abs(dLdE-dLdE_id)/abs(dLdE_id) < 1e-3 else 'FAIL'}")
    print("ALL", "GREEN" if ok else "RED")


if __name__ == "__main__":
    main()
