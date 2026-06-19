"""T1-9: FCC packing -- geometry + contact-detection verification.

Phase-1 (probe-independent) anchors, pinned against the case script
``scripts/case_fcc_triaxial.py`` (the script is the deliverable; these
tests pin its analytical outputs):

  Anchor A (pure geometry, no sim):
    - packing fraction = pi/(3 sqrt2) = 0.74048
    - interior spheres each have exactly 12 nearest neighbours
  Anchor B (simtalks contact detection, runs sim):
    - activated coordination number Z = 12 for interior spheres
      (contact kernel finds every FCC neighbour; k_slots=16 > 12 so no
       contact is lost to slot overflow)

Phase-2 anchors (isotropic bulk modulus K vs Hertz-FCC, triaxial
peak/dilatancy) need wall stress = MeshReactionProbe force / plate area and
land once A commits the §6 coupler path (ISSUES I-6). The triaxial cell
scaffold (six prescribed-velocity plates) is smoke-tested here for
containment so it is ready to load against in Phase 2.
"""

import math
import os
import sys

import numpy as np
import pytest

# the case script is the single source of truth for the generator + measures
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import case_fcc_triaxial as fcc          # noqa: E402

from simtalks.particle.engine import DEMSolver, OPEN_ALL  # noqa: E402


# ---------------------------------------------------------------------------

class TestFccGeometry:
    """Anchor A: generator geometry is exact FCC (pure numpy, no sim)."""

    def test_packing_fraction(self):
        """Nominal FCC packing fraction = pi/(3 sqrt2) = 0.74048."""
        pos = fcc.make_fcc_lattice(fcc.NX, fcc.NY, fcc.NZ, fcc.A_CELL)
        phi = fcc.packing_fraction(len(pos), fcc.R_NOM, fcc.A_CELL,
                                   fcc.NX, fcc.NY, fcc.NZ)
        assert phi == pytest.approx(fcc.PHI_FCC, abs=1e-4), (
            f"packing fraction {phi:.6f} vs analytical {fcc.PHI_FCC:.6f}")

    def test_interior_nearest_neighbours_are_12(self):
        """Every interior sphere has exactly 12 nearest neighbours at d."""
        pos = fcc.make_fcc_lattice(fcc.NX, fcc.NY, fcc.NZ, fcc.A_CELL)
        nn = fcc.nearest_neighbour_counts(pos, fcc.D_NN)
        interior = fcc.interior_mask(pos, fcc.INTERIOR_MARGIN)
        assert interior.sum() > 0, "no interior spheres -- lattice too small"
        assert np.all(nn[interior] == fcc.Z_FCC), (
            f"interior NN counts not all 12: "
            f"min={nn[interior].min()}, max={nn[interior].max()}")

    def test_second_shell_not_counted(self):
        """Cutoff separates the 12 NN (d) from the 6 second neighbours (a)."""
        pos = fcc.make_fcc_lattice(fcc.NX, fcc.NY, fcc.NZ, fcc.A_CELL)
        # second-nearest distance is a = d*sqrt2; a tol that admitted it
        # would push counts to 18. Confirm the default tol keeps it at 12.
        nn = fcc.nearest_neighbour_counts(pos, fcc.D_NN, tol=0.02)
        interior = fcc.interior_mask(pos, fcc.INTERIOR_MARGIN)
        assert np.all(nn[interior] == 12)


class TestFccContactDetection:
    """Anchor B: simtalks's contact kernel recovers Z = 12 on the lattice."""

    N_SETTLE = 5     # frozen lattice: contacts fill on step 1, never break

    def _run(self):
        # frozen positions => the contact kernel sees the exact FCC geometry
        # with zero dynamics, so Z is the pure detection result (no transient).
        sim, pos, radii = fcc.build_case(freeze=True)
        for _ in range(self.N_SETTLE):
            sim.step(fcc.DT)
        z = fcc.coordination_numbers(sim)
        interior = fcc.interior_mask(pos, fcc.INTERIOR_MARGIN)
        return z, interior, sim

    def test_interior_coordination_is_12(self):
        """Mean interior coordination recovers the FCC value 12."""
        z, interior, _ = self._run()
        zi = z[interior]
        assert zi.mean() == pytest.approx(12.0, abs=0.1), (
            f"interior Z mean {zi.mean():.4f} != 12")
        assert np.all(zi == 12), (
            f"not every interior sphere has Z=12: "
            f"min={zi.min()}, max={zi.max()}")

    def test_no_slot_overflow(self):
        """k_slots=16 > 12: no interior sphere saturates the contact table.

        A maxed table (Z == k_slots) would mean neighbours were silently
        dropped to history-free response -- the failure this anchor guards.
        """
        z, interior, sim = self._run()
        assert sim.k_slots == fcc.K_SLOTS
        assert z[interior].max() < sim.k_slots, (
            f"contact table saturated (Z={z[interior].max()} == "
            f"k_slots={sim.k_slots}); neighbours may be lost")


class TestTriaxialCellScaffold:
    """Phase-2 scaffold: six mesh plates contain the packing (smoke test)."""

    def test_plates_contain_particles_under_gravity(self):
        """A FCC block dropped inside six static plates stays contained --
        no particle leaks past a plate to the guard box and gets deleted.
        This proves the mesh plates act as triaxial walls before Phase-2
        displacement-controlled loading drives them."""
        pos = fcc.make_fcc_lattice(3, 3, 3, fcc.A_CELL)   # 108 spheres, fast
        n = len(pos)
        r = fcc.R_NOM
        radii = np.full(n, r)
        mass = (4.0 / 3.0) * math.pi * radii ** 3 * fcc.RHO
        half = np.abs(pos).max(axis=0) + 2.0 * r          # plate half-extents
        meshes = fcc.build_triaxial_cell(pos, r, half, plate_vel=0.0)

        guard = tuple(half + 0.5 * fcc.A_CELL)            # OPEN guard box
        sim = DEMSolver(
            n=n, radius=radii, mass=mass,
            box_lo=tuple(-np.array(guard)), box_hi=guard,
            open_faces=OPEN_ALL,
            model="linear", kn=fcc.KN, cn=fcc.CN, kt=fcc.KT, ct=fcc.CT,
            mu=fcc.MU, mu_r=fcc.MU_R,
            gravity=(0.0, -9.81, 0.0),
            meshes=meshes, k_slots=fcc.K_SLOTS, device="cpu")
        sim.set_state(x=pos, v=np.zeros_like(pos))

        for _ in range(200):
            sim.step(5.0e-5)

        assert sim.removed_count() == 0, (
            f"{sim.removed_count()} particles leaked past the plates to the "
            f"guard box -- triaxial cell is not sealed")
        xf = sim.get_state()[0]
        # every particle still within the plate cell (+ one radius tolerance)
        assert np.all(np.abs(xf) <= half + r + 1e-6), (
            "a particle is outside the plate cell")


class TestFccPhase2:
    """Anchor C: simtalks Hertz reproduces the FCC bulk constitutive law.

    Static multi-point isotropic compression read through A's section-6
    MeshReactionProbe: wall stress sigma = |F_normal|/plate_area. Verifies
    the Hertz p ~ delta^1.5 law and that the measured pressure tracks the
    FCC affine (Voigt) upper bound from below. Uses nx=6 (32 interior
    spheres) -- nx=5 leaves only 4 interior spheres, far too noisy to fit
    the exponent (slope swings to ~2). ~60 s on CPU.
    """

    def test_hertz_pressure_overlap_law(self):
        result = fcc.run_phase2()          # nx=6, 6 levels, default settle
        # Hertz constitutive exponent: p ~ delta^1.5
        assert 1.35 <= result["slope"] <= 1.6, (
            f"p ~ delta^{result['slope']:.3f}, expected ~1.5 (Hertz)")
        # affine Voigt form is an upper bound -> measured/analytical in (0,1];
        # FCC is highly coordinated so it sits near the bound (~0.8)
        assert 0.6 <= result["ratio_mean"] <= 1.0, (
            f"pressure ratio {result['ratio_mean']:.3f} outside affine band")
        # six plates should read nearly equal stress (isotropy)
        assert result["spread_max"] < 0.15, (
            f"plate stress spread {result['spread_max']:.3f} too anisotropic")
