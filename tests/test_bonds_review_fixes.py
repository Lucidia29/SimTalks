"""Regression guards for the D6 adversarial-review findings (bond kernel).

  1. CRITICAL twist sign: a bonded-pair torsional oscillator must be
     energy-bounded and oscillate at omega = sqrt(ksb*J / I_red);
  2. HIGH periodic bonds: minimum image keeps a stretched bond pulling the
     pair together across the periodic seam (no sign flip on wrap);
  3. HIGH inactive bonds: bonds to parked particles exert no force;
  4. HIGH checkpoint: periodic flags and mesh boundary survive save/load.
"""

import math

import numpy as np
import pytest

from simtalks.particle.engine import DEMSolver, INACTIVE

R = 0.005
RHO = 2500.0
MASS = 4.0 / 3.0 * math.pi * R**3 * RHO
INERTIA = 0.4 * MASS * R * R


def test_torsional_oscillator_bounded_and_frequency():
    bond_kn = 2e8
    ksb = 0.4 * bond_kn
    sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=1e4, bond_kn=bond_kn,
                 gravity=(0.0, 0.0, 0.0))
    sim.set_state(x=[[0.5 - R, 0.5, 0.5], [0.5 + R, 0.5, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]],
                  w=[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    assert sim.bond_particles() == 1

    j_mom = 0.5 * math.pi * R**4
    k_twist = ksb * j_mom                  # torque per relative twist angle
    i_red = INERTIA / 2.0                  # reduced inertia of the pair
    omega_ana = math.sqrt(k_twist / i_red)
    dt = 0.05 / omega_ana                  # ~125 steps per period

    wx, t = [], []
    n_steps = int(6.0 * 2.0 * math.pi / omega_ana / dt)   # ~6 periods
    for s in range(n_steps):
        sim.step(dt)
        ww = sim.get_rotation()
        wx.append(ww[0][0] - ww[1][0])
        t.append(sim.time)
    wx = np.array(wx)

    # bounded (the inverted-sign bug exploded to ~1e8 within milliseconds)
    assert np.abs(wx).max() < 2.5, f"twist blew up: max {np.abs(wx).max():.2e}"
    assert sim.bond_count() == 1, "bond spuriously broke"
    # frequency from zero crossings
    crossings = np.where(np.diff(np.sign(wx)))[0]
    assert len(crossings) >= 8
    period = 2.0 * np.mean(np.diff(np.array(t)[crossings]))
    omega_meas = 2.0 * math.pi / period
    err = abs(omega_meas - omega_ana) / omega_ana
    assert err < 0.05, f"omega {omega_meas:.1f} vs {omega_ana:.1f} ({err:.1%})"


def test_bond_across_periodic_seam_pulls_together():
    L = 0.2
    bond_kn = 1e7
    sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS,
                 box_lo=(0, 0, 0), box_hi=(L, L, L),
                 model="linear", kn=1e4, bond_kn=bond_kn,
                 periodic=(True, False, False), gravity=(0.0, 0.0, 0.0))
    # bonded pair straddling the x seam: one near hi face, one wrapped near
    # lo. Incremental BPM bonds are stress-free at creation (rest length =
    # creation distance), so tension must be built by RELATIVE MOTION:
    # start them separating in the minimum-image sense.
    x0 = [[L - 1.25 * R, 0.1, 0.1], [1.25 * R, 0.1, 0.1]]
    sim.set_state(x=x0, v=[[-0.1, 0, 0], [0.1, 0, 0]])
    nb = sim.bond_particles(gap_factor=0.60)
    assert nb == 1, "bond across seam not created (minimum image in creation?)"

    # without minimum image the raw bond vector points the long way: the
    # separating motion reads as approach, builds compression, and pushes
    # the pair further apart. With the fix, tension reverses the motion
    # within ~half an axial oscillation period.
    k_ax = bond_kn * math.pi * R * R
    dt = 0.05 * math.sqrt(MASS / k_ax)
    for _ in range(60):
        sim.step(dt)
    _, vs = sim.get_state()
    assert vs[0][0] > 1e-3, f"v0x={vs[0][0]:.3e} (expected pulled back +x)"
    assert vs[1][0] < -1e-3, f"v1x={vs[1][0]:.3e} (expected pulled back -x)"
    assert sim.bond_count() == 1


def test_bond_to_inactive_particle_is_frozen():
    sim = DEMSolver(open_faces=(False,) * 6, n=2, radius=R, mass=MASS, box_lo=(0, 0, 0), box_hi=(1, 1, 1),
                 model="linear", kn=1e4, bond_kn=1e8,
                 gravity=(0.0, 0.0, 0.0))
    # stretched bond, then park particle 1
    sim.set_state(x=[[0.5 - R, 0.5, 0.5], [0.5 + R + 0.3 * R, 0.5, 0.5]],
                  v=[[0, 0, 0], [0, 0, 0]])
    assert sim.bond_particles(gap_factor=0.3) == 1
    fl = sim.flags.numpy()
    fl[1] |= INACTIVE
    import warp as wp
    sim.flags = wp.array(fl, dtype=wp.int32, device=sim.device)

    dt = 1e-6
    for _ in range(200):
        sim.step(dt)
    xs, vs = sim.get_state()
    assert np.abs(vs[0]).max() < 1e-12, f"force leaked from frozen bond: {vs[0]}"
    assert np.allclose(xs[1], [0.5 + R + 0.3 * R, 0.5, 0.5])


def test_checkpoint_preserves_periodic_and_mesh(tmp_path):
    import os
    V = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]],
                 dtype=np.float32)
    F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    sim = DEMSolver(open_faces=(False,) * 6, n=1, radius=R, mass=MASS, box_lo=(-2, -1, -2),
                 box_hi=(2, 5, 2), model="linear", kn=1e4,
                 periodic=(True, False, True),
                 mesh_vertices=V, mesh_faces=F, gravity=(0.0, -9.81, 0.0))
    sim.set_state(x=[[0.0, 0.3, 0.0]], v=[[0, 0, 0]])
    sim.set_mesh_motion(velocity=(0.1, 0, 0), omega=(0, 0.5, 0),
                        pivot=(0, 0, 0))
    ck = os.path.join(tmp_path, "pm.npz")
    sim.save(ck)
    b = DEMSolver.load(ck)
    assert (b.periodic[0], b.periodic[1], b.periodic[2]) == (1, 0, 1)
    assert b.mesh is not None and b.mesh_id != 0
    assert np.allclose(b.mesh.points.numpy(), V)
    assert abs(b.mesh_vel[0] - 0.1) < 1e-6      # wp.vec3 is fp32
    assert abs(b.mesh_omega[1] - 0.5) < 1e-6
    # both advance identically for a few steps
    for _ in range(100):
        sim.step(2e-5)
        b.step(2e-5)
    assert np.array_equal(sim.get_state()[0], b.get_state()[0])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
