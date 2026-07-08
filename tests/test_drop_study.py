import math

import numpy as np

from scripts.fem_ref import distorted_cube
from simtalks.solid import FemSolid
from simtalks.solid.drop_study import (
    DropCase,
    RigidPlaneTarget,
    WeightDropContactCase,
    WeightDropEquivalentCase,
    _ElementGroupPeakObserver,
    _RegionPeakObserver,
    impact_velocity_from_height,
    lenovo_h112_contact_cases,
    lenovo_h112_equivalent_cases,
    lenovo_h112_weight_drop_spec,
    lenovo_h117_bare_system_cases,
    rigid_plane_contact,
    run_equivalent_weight_drop,
    run_fem_drop_study,
    run_weight_drop_contact,
    steel_plate_target,
    von_mises_stress,
)


def _small_body():
    mesh = distorted_cube()
    nodes = mesh.nodes * 0.02 + np.array([0.0, 0.0, 0.006])
    return FemSolid(nodes, mesh.elements, E=1.0e6, nu=0.0, rho=1000.0,
                    device="cpu")


class _FakeConn:
    def numpy(self):
        return np.asarray([
            [0, 1, 0, 1],
            [0, 1, 0, 1],
        ], dtype=np.int64)


class _FakeFemForRegionObserver:
    n_node = 2
    n_elem = 2
    conn = _FakeConn()


def test_height_to_impact_velocity_matches_free_fall():
    assert impact_velocity_from_height(0.25) == math.sqrt(2.0 * 9.81 * 0.25)
    assert 2.20 < impact_velocity_from_height(0.25) < 2.23


def test_lenovo_h112_constants_are_machine_readable():
    spec = lenovo_h112_weight_drop_spec()
    assert spec["block_size_m"] == (0.100, 0.050, 0.020)
    assert spec["impactor_mass_kg"] == 2.5
    assert spec["impactor_radius_m"] == 0.0425
    assert spec["drop_height_m"] == 0.25
    assert "no_glass_crack" in spec["acceptance"]
    assert "upside_down_rear_edge" in spec["locations"]


def test_lenovo_h112_equivalent_cases_preserve_impulse_constants():
    cases = lenovo_h112_equivalent_cases()
    assert len(cases) == 4
    first = cases[0]
    assert first.impactor_mass_kg == 2.5
    assert first.drop_height_m == 0.25
    assert math.isclose(first.impact_speed(), impact_velocity_from_height(0.25))
    assert math.isclose(first.impulse(), 2.5 * impact_velocity_from_height(0.25))
    assert first.peak_force() > 0.0


def test_lenovo_h112_contact_cases_preserve_block_and_impactor_constants():
    cases = lenovo_h112_contact_cases()
    assert len(cases) == 4
    first = cases[0]
    assert first.impactor_mass_kg == 2.5
    assert first.impactor_radius_m == 0.0425
    assert first.drop_height_m == 0.25
    assert first.block_size_m == (0.100, 0.050, 0.020)
    assert math.isclose(first.impact_speed(), impact_velocity_from_height(0.25))


def test_lenovo_h117_case_expansion_matches_ppt_counts():
    cases = lenovo_h117_bare_system_cases()
    assert len(cases) == 29
    assert sum(c.cycles for c in cases if c.mode.startswith("mode2")) == 40
    assert sum(1 for c in cases if c.standard == "H1-17 TCO Corner Drop") == 8
    assert {c.height_m for c in cases} == {0.075, 0.15, 0.30, 0.45}
    tco = [c for c in cases if c.standard == "H1-17 TCO Corner Drop"]
    assert all(c.surface == "steel_plate" for c in tco)


def test_lenovo_h117_convertible_modes_expand_explicitly():
    modes = ("stand", "tent", "tablet")
    cases = lenovo_h117_bare_system_cases(product_modes=modes)
    assert len(cases) == 29 * len(modes)
    assert {c.product_mode for c in cases} == set(modes)


def test_rigid_plane_contact_pushes_out_of_target_halfspace():
    target = RigidPlaneTarget(stiffness=100.0, damping=10.0)
    pos = np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 0.2]])
    vel = np.array([[1.0, 0.0, -2.0], [0.0, 0.0, -2.0]])
    state = rigid_plane_contact(pos, vel, target)
    assert state.active_nodes == 1
    assert state.max_penetration == 0.1
    assert state.forces[0, 2] > 0.0
    assert state.total_force[2] > 0.0
    assert np.allclose(state.forces[1], 0.0)


def test_friction_is_regularized_near_zero_slip():
    target = RigidPlaneTarget(stiffness=100.0, friction=0.5,
                              friction_regularization_mps=1.0e-3)
    pos = np.array([[0.0, 0.0, -0.1]])
    slow = np.array([[1.0e-6, 0.0, -1.0]])
    fast = np.array([[1.0, 0.0, -1.0]])
    f_slow = rigid_plane_contact(pos, slow, target).forces[0]
    f_fast = rigid_plane_contact(pos, fast, target).forces[0]
    assert abs(f_slow[0]) < abs(f_fast[0])
    assert abs(f_slow[0]) < 0.01 * abs(f_slow[2])


def test_von_mises_uniaxial_stress():
    sig = np.zeros((1, 3, 3))
    sig[0, 0, 0] = 12.3
    assert math.isclose(von_mises_stress(sig)[0], 12.3)


def test_fem_drop_study_records_contact_and_finite_histories():
    fem = _small_body()
    case = DropCase(
        name="small_elastic_body_drop",
        target=steel_plate_target(stiffness=2.0e5, damping=20.0, friction=0.0),
        impact_velocity_mps=0.8,
        gravity=(0.0, 0.0, 0.0),
        duration_s=0.018,
        safety=0.3,
        record_interval=5,
    )
    result = run_fem_drop_study(fem, case)
    assert result.finite
    assert result.peak_contact_force > 0.0
    assert result.max_penetration > 0.0
    assert result.peak_von_mises >= 0.0
    assert result.histories["time"].shape == result.histories["contact_force"].shape
    assert np.isfinite(result.histories["kinetic_energy"]).all()
    assert np.isfinite(result.histories["strain_energy"]).all()


def test_fem_drop_study_tracks_temporal_region_peaks():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = DropCase(
        name="small_region_drop",
        target=steel_plate_target(stiffness=2.0e5, damping=20.0, friction=0.0),
        impact_velocity_mps=0.8,
        gravity=(0.0, 0.0, 0.0),
        duration_s=0.002,
        safety=0.3,
    )
    result = run_fem_drop_study(fem, case, region_nodes={"top_patch": top})
    region = result.histories["region_response_peak"]["top_patch"]
    assert region["node_count"] == len(top)
    assert region["temporal_mode"] == "peak_over_steps"
    assert region["max_displacement_m"] >= region["mean_displacement_m"] >= 0.0
    assert region["max_von_mises_Pa"] >= 0.0


def test_fem_drop_study_tracks_temporal_element_group_peaks():
    fem = _small_body()
    case = DropCase(
        name="small_material_group_drop",
        target=steel_plate_target(stiffness=2.0e5, damping=20.0, friction=0.0),
        impact_velocity_mps=0.8,
        gravity=(0.0, 0.0, 0.0),
        duration_s=0.002,
        safety=0.3,
    )
    result = run_fem_drop_study(
        fem, case, element_groups={"all_material": np.arange(fem.n_elem)})
    group = result.histories["element_group_response_peak"]["all_material"]
    assert group["element_count"] == fem.n_elem
    assert group["temporal_mode"] == "peak_over_steps"
    assert group["max_von_mises_Pa"] >= group["mean_von_mises_Pa"] >= 0.0
    assert group["max_principal_tensile_stress_Pa"] >= 0.0


def test_peak_metrics_do_not_depend_on_record_interval():
    def run(interval):
        fem = _small_body()
        case = DropCase(
            name=f"interval_{interval}",
            target=steel_plate_target(stiffness=2.0e5, damping=20.0,
                                      friction=0.0),
            impact_velocity_mps=0.8,
            gravity=(0.0, 0.0, 0.0),
            duration_s=0.018,
            safety=0.3,
            record_interval=interval,
        )
        return run_fem_drop_study(fem, case)

    dense = run(1)
    sparse = run(11)
    assert math.isclose(dense.peak_contact_force, sparse.peak_contact_force,
                        rel_tol=1e-6)
    assert math.isclose(dense.peak_von_mises, sparse.peak_von_mises,
                        rel_tol=1e-6)
    assert math.isclose(dense.peak_acceleration, sparse.peak_acceleration,
                        rel_tol=1e-6)


def test_contact_stiffness_reduces_automatic_timestep():
    def dt_for_stiffness(stiffness):
        fem = _small_body()
        case = DropCase(
            name=f"stiffness_{stiffness}",
            target=steel_plate_target(stiffness=stiffness, damping=0.0,
                                      friction=0.0),
            impact_velocity_mps=0.0,
            gravity=(0.0, 0.0, 0.0),
            duration_s=1e-6,
            safety=0.3,
        )
        return run_fem_drop_study(fem, case, steps=1).dt

    low = dt_for_stiffness(2.0e5)
    high = dt_for_stiffness(2.0e8)
    assert high < low
    assert math.isclose(high / low, math.sqrt(2.0e5 / 2.0e8),
                        rel_tol=1e-6)


def test_equivalent_weight_drop_runs_on_selected_nodes():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropEquivalentCase(
        name="h112_equivalent_smoke",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        pulse_duration_s=1e-3,
        duration_s=0.003,
        safety=0.3,
        record_interval=3,
    )
    result = run_equivalent_weight_drop(fem, case, top)
    assert result.finite
    assert result.peak_contact_force > 0.0
    assert math.isclose(result.peak_contact_force, case.peak_force(), rel_tol=0.10)
    assert result.peak_von_mises >= 0.0


def test_equivalent_weight_drop_includes_body_gravity():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropEquivalentCase(
        name="h112_body_gravity",
        impactor_mass_kg=0.0,
        drop_height_m=0.0,
        pulse_duration_s=1e-3,
        gravity=(0.0, 0.0, -9.81),
        duration_s=0.002,
        safety=0.3,
        record_interval=3,
    )
    result = run_equivalent_weight_drop(fem, case, top)
    assert result.finite
    assert result.peak_contact_force == 0.0
    assert result.final_kinetic_energy > 0.0
    assert result.peak_acceleration > 0.0


def test_equivalent_weight_drop_can_include_support_contact():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropEquivalentCase(
        name="h112_with_support",
        pulse_duration_s=1e-3,
        duration_s=0.003,
        safety=0.3,
    )
    target = steel_plate_target(stiffness=2.0e5, damping=20.0, friction=0.0)
    result = run_equivalent_weight_drop(fem, case, top, target=target)
    assert result.finite
    assert "support_contact_force" in result.histories
    assert "penetration" in result.histories


def test_equivalent_weight_drop_tracks_temporal_region_peaks():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropEquivalentCase(
        name="h112_equivalent_region_peak",
        pulse_duration_s=1e-3,
        duration_s=0.003,
        safety=0.3,
    )
    result = run_equivalent_weight_drop(
        fem, case, top, region_nodes={"top_patch": top})
    region = result.histories["region_response_peak"]["top_patch"]
    assert region["node_count"] == len(top)
    assert region["temporal_mode"] == "peak_over_steps"
    assert region["max_speed_mps"] >= region["mean_speed_mps"] >= 0.0
    assert region["max_von_mises_Pa"] >= 0.0


def test_region_peak_observer_means_use_temporal_envelopes():
    fem = _FakeFemForRegionObserver()
    initial = np.zeros((2, 3), dtype=np.float64)
    observer = _RegionPeakObserver(fem, {"patch": [0, 1]}, initial)

    pos = initial.copy()
    pos[0, 0] = 2.0
    vel = initial.copy()
    vel[0, 0] = 4.0
    observer.update(pos, vel, np.asarray([10.0, 0.0]))

    pos = initial.copy()
    pos[1, 0] = 2.0
    vel = initial.copy()
    vel[1, 0] = 6.0
    observer.update(pos, vel, np.asarray([0.0, 20.0]))

    region = observer.response()["patch"]
    assert region["max_displacement_m"] == 2.0
    assert region["mean_displacement_m"] == 2.0
    assert region["max_speed_mps"] == 6.0
    assert region["mean_speed_mps"] == 5.0
    assert region["max_von_mises_Pa"] == 20.0
    assert region["mean_von_mises_Pa"] == 15.0


def test_element_group_peak_observer_means_use_temporal_envelopes():
    fem = _FakeFemForRegionObserver()
    observer = _ElementGroupPeakObserver(fem, {"material": [0, 1]})

    stress = np.zeros((2, 3, 3), dtype=np.float64)
    stress[0, 0, 0] = 2.0
    observer.update(stress, np.asarray([10.0, 0.0]))

    stress = np.zeros((2, 3, 3), dtype=np.float64)
    stress[1, 0, 0] = 5.0
    observer.update(stress, np.asarray([0.0, 20.0]))

    group = observer.response()["material"]
    assert group["max_von_mises_Pa"] == 20.0
    assert group["mean_von_mises_Pa"] == 15.0
    assert group["max_principal_tensile_stress_Pa"] == 5.0
    assert group["mean_principal_tensile_stress_Pa"] == 3.5


def test_weight_drop_contact_generates_impactor_block_patch_histories():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(
        name="h112_contact_v1_smoke",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=20.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=20.0,
        duration_s=0.003,
        safety=0.3,
        record_interval=3,
    )
    target = steel_plate_target(stiffness=2.0e5, damping=20.0, friction=0.0)
    result = run_weight_drop_contact(fem, case, top, target=target)
    assert result.finite
    assert result.peak_contact_force > 0.0
    assert result.max_penetration >= 0.0
    assert np.max(result.histories["impactor_block_force"]) > 0.0
    assert np.max(result.histories["block_patch_force"]) > 0.0
    assert "support_contact_force" in result.histories
    assert result.histories["impactor_velocity"][0] > 2.0
    energy = result.histories["total_tracked_energy"]
    assert np.isfinite(energy).all()
    initial_ke = 0.5 * case.impactor_mass_kg * case.impact_speed() ** 2
    assert math.isclose(energy[0], initial_ke, rel_tol=1e-12)
    assert "contact_spring_energy" in result.histories
    assert np.max(result.histories["contact_spring_energy"]) > 0.0


def test_weight_drop_contact_spatial_footprint_records_node_contact():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(
        name="h112_contact_spatial_footprint",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.030, 0.030, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=20.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=20.0,
        duration_s=0.003,
        safety=0.3,
        record_interval=2,
    )
    result = run_weight_drop_contact(
        fem, case, top, target=None, spatial_footprint=True)
    assert result.histories["block_patch_contact_model"] == "spatial_footprint_v2"
    assert result.histories["block_patch_contact_weighting"] == "uniform_node_footprint_v2"
    contact_nodes = result.histories["block_patch_contact_node_ids"]
    assert contact_nodes.ndim == 1
    assert contact_nodes.size >= top.size
    np.testing.assert_allclose(
        np.sum(result.histories["block_patch_contact_weights"]), 1.0)
    assert np.max(result.histories["block_patch_active_nodes"]) > 0
    assert np.max(result.histories["block_patch_max_compression"]) >= np.max(
        result.histories["block_patch_compression"])
    assert np.max(result.histories["block_patch_force"]) > 0.0


def test_weight_drop_contact_block_rotation_records_tilt_state():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.020, 0.0, 0.0],
        [0.0, 0.020, 0.0],
        [0.020, 0.020, 0.0],
        [0.0, 0.0, 0.020],
        [0.010, 0.0, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 4], [1, 3, 2, 5]], dtype=np.int64)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_spatial_rotation",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.030, 0.030, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=20.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=20.0,
        duration_s=0.003,
        safety=0.3,
        record_interval=2,
    )
    result = run_weight_drop_contact(
        fem, case, [4], target=None, spatial_footprint=True,
        block_rotation=True)
    assert result.histories["block_patch_contact_model"] == "spatial_footprint_rotation_v3"
    assert result.histories["block_rotation_enabled"] is True
    assert set(result.histories["block_patch_contact_node_ids"]) == {4, 5}
    assert result.histories["block_rotational_inertia_axis1_kgm2"] > 0.0
    assert result.histories["block_rotational_inertia_axis2_kgm2"] > 0.0
    assert result.histories["block_rotation_axis1_rad"].shape == result.histories["time"].shape
    assert result.histories["block_patch_torque_axis1_Nm"].shape == result.histories["time"].shape
    assert np.max(np.abs(result.histories["block_patch_torque_axis2_Nm"])) > 0.0
    assert np.max(np.abs(result.histories["block_rotation_axis2_rad"])) > 0.0
    assert np.isfinite(result.histories["block_rotational_kinetic_energy"]).all()


def test_weight_drop_contact_surface_area_weights_from_boundary_face():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.020],
        [0.020, 0.0, 0.020],
        [0.0, 0.020, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 3]], dtype=np.int64)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_surface_area_weights",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.050, 0.050, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(
        fem, case, [1, 2, 3], target=None, spatial_footprint=True,
        block_rotation=True, surface_area_weights=True, steps=1)
    assert result.histories["block_patch_contact_model"] == "surface_area_rotation_v4"
    assert result.histories["block_patch_contact_weighting"] == "surface_tributary_area_v4"
    assert set(result.histories["block_patch_contact_node_ids"]) == {1, 2, 3}
    np.testing.assert_allclose(
        result.histories["block_patch_contact_weights"],
        np.full(3, 1.0 / 3.0),
    )
    np.testing.assert_allclose(
        result.histories["block_patch_contact_areas_m2"],
        np.full(3, (0.5 * 0.020 * 0.020) / 3.0),
    )
    assert math.isclose(
        result.histories["block_patch_contact_area_total_m2"],
        0.5 * 0.020 * 0.020,
        rel_tol=1.0e-6,
    )


def test_weight_drop_contact_spherical_impactor_records_contact_geometry():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.020],
        [0.020, 0.0, 0.020],
        [0.0, 0.020, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 3]], dtype=np.int32)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_spherical_impactor",
        impactor_mass_kg=2.5,
        impactor_radius_m=0.0425,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.050, 0.050, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(
        fem, case, [1, 2, 3], target=None, spatial_footprint=True,
        block_rotation=True, surface_area_weights=True,
        spherical_impactor=True, steps=1)
    assert result.histories["block_patch_contact_model"] == (
        "sphere_block_surface_area_rotation_v5")
    assert result.histories["block_patch_contact_weighting"] == (
        "surface_tributary_area_v5")
    assert result.histories["impactor_contact_model"] == (
        "spherical_impactor_point_contact_v5")
    assert result.histories["sphere_block_contact_enabled"] is True
    assert result.histories["impactor_radius_m"] == 0.0425
    assert result.histories["sphere_center_position"].shape[1] == 3
    assert result.histories["sphere_block_contact_point"].shape == (
        result.histories["sphere_center_position"].shape)
    offset = (
        result.histories["sphere_block_contact_point"][0]
        - result.histories["sphere_center_position"][0]
    )
    np.testing.assert_allclose(offset, [0.0, 0.0, -case.impactor_radius_m])
    np.testing.assert_allclose(
        result.histories["sphere_block_force"],
        result.histories["impactor_block_force"],
    )


def test_weight_drop_contact_six_dof_records_full_block_state():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.020],
        [0.020, 0.0, 0.020],
        [0.0, 0.020, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 3]], dtype=np.int32)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_six_dof",
        impactor_mass_kg=2.5,
        impactor_radius_m=0.0425,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.050, 0.050, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(
        fem, case, [1, 2, 3], target=None, spatial_footprint=True,
        surface_area_weights=True, spherical_impactor=True,
        block_six_dof=True, steps=1)

    assert result.histories["block_patch_contact_model"] == (
        "six_dof_sphere_block_surface_area_contact_v6")
    assert result.histories["block_patch_contact_weighting"] == (
        "surface_tributary_area_v6")
    assert result.histories["impactor_contact_model"] == (
        "spherical_impactor_top_face_contact_v6")
    assert result.histories["block_six_dof_enabled"] is True
    assert result.histories["block_tangential_penalty_enabled"] is True
    assert result.histories["block_translation"].shape[1] == 3
    assert result.histories["block_rotation_vector_rad"].shape[1] == 3
    assert result.histories["block_patch_force_vector"].shape[1] == 3
    assert result.histories["block_patch_torque_vector_Nm"].shape[1] == 3
    assert result.histories["block_rotational_inertia_axis3_kgm2"] > 0.0
    assert np.isfinite(result.histories["block_patch_tangential_force"]).all()
    assert np.isfinite(
        result.histories["block_patch_normal_spring_energy"]).all()
    assert np.isfinite(
        result.histories["block_patch_tangential_spring_energy"]).all()
    assert result.histories["block_patch_pressure_available"] is True
    assert np.isfinite(result.histories["block_patch_active_contact_area_m2"]).all()
    assert np.isfinite(result.histories["block_patch_mean_pressure_Pa"]).all()
    assert np.isfinite(result.histories["block_patch_max_pressure_Pa"]).all()
    assert np.max(result.histories["block_patch_max_pressure_Pa"]) >= np.max(
        result.histories["block_patch_mean_pressure_Pa"])
    assert np.max(result.histories["sphere_block_force"]) > 0.0
    assert np.max(result.histories["block_patch_force"]) >= np.max(
        result.histories["block_patch_normal_force"])


def test_weight_drop_contact_surface_area_weights_fallback_when_surface_missing():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.020, 0.0, 0.0],
        [0.0, 0.020, 0.0],
        [0.020, 0.020, 0.0],
        [0.0, 0.0, 0.020],
        [0.010, 0.0, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 4], [1, 3, 2, 5]], dtype=np.int64)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_surface_area_fallback",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.030, 0.030, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(
        fem, case, [4], target=None, spatial_footprint=True,
        block_rotation=True, surface_area_weights=True, steps=1)
    assert result.histories["block_patch_contact_model"] == "surface_area_rotation_v4"
    assert result.histories["block_patch_contact_weighting"] == "uniform_node_area_fallback_v4"
    assert result.histories["block_patch_contact_area_total_m2"] == 0.0
    np.testing.assert_allclose(
        result.histories["block_patch_contact_weights"],
        np.full(2, 0.5),
    )


def test_weight_drop_contact_six_dof_pressure_unavailable_on_area_fallback():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.020, 0.0, 0.0],
        [0.0, 0.020, 0.0],
        [0.020, 0.020, 0.0],
        [0.0, 0.0, 0.020],
        [0.010, 0.0, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 4], [1, 3, 2, 5]], dtype=np.int64)
    fem = FemSolid(nodes, elems, E=1.0e6, nu=0.0, rho=1000.0,
                   device="cpu")
    case = WeightDropContactCase(
        name="h112_contact_six_dof_pressure_fallback",
        impactor_mass_kg=2.5,
        impactor_radius_m=0.0425,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        block_size_m=(0.030, 0.030, 0.020),
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(
        fem, case, [4], target=None, spatial_footprint=True,
        surface_area_weights=True, spherical_impactor=True,
        block_six_dof=True, steps=1)

    assert result.histories["block_patch_contact_weighting"] == (
        "uniform_node_area_fallback_v6")
    assert result.histories["block_patch_pressure_available"] is False
    assert result.histories["block_patch_contact_area_total_m2"] == 0.0
    np.testing.assert_allclose(
        result.histories["block_patch_mean_pressure_Pa"], 0.0)
    np.testing.assert_allclose(
        result.histories["block_patch_max_pressure_Pa"], 0.0)


def test_weight_drop_contact_dt_uses_lightest_weighted_contact_node():
    nodes = np.array([
        [0.0, 0.0, 0.0],
        [0.020, 0.0, 0.0],
        [0.0, 0.020, 0.0],
        [0.020, 0.020, 0.0],
        [0.0, 0.0, 0.020],
        [0.010, 0.0, 0.020],
    ], dtype=np.float64)
    elems = np.array([[0, 1, 2, 4], [1, 3, 2, 5]], dtype=np.int64)
    fem = FemSolid(
        nodes,
        elems,
        E=np.asarray([1.0e3, 1.0e3]),
        nu=np.asarray([0.0, 0.0]),
        rho=np.asarray([1.0, 1000.0]),
        device="cpu",
    )
    case = WeightDropContactCase(
        name="h112_contact_node_cfl",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=1.0e6,
        block_size_m=(0.030, 0.030, 0.020),
        impactor_block_stiffness=1.0,
        impactor_block_damping=0.0,
        block_patch_stiffness=1.0e6,
        block_patch_damping=0.0,
        duration_s=0.003,
        safety=0.3,
    )
    result = run_weight_drop_contact(
        fem, case, [4], target=None, spatial_footprint=True,
        dt=1.0, steps=1)
    contact_nodes = result.histories["block_patch_contact_node_ids"]
    weights = result.histories["block_patch_contact_weights"]
    expected = case.safety * np.min(
        np.sqrt(fem.m_node.numpy()[contact_nodes] / (
            case.block_patch_stiffness * weights)))
    assert math.isclose(result.dt, float(expected), rel_tol=1.0e-12)


def test_weight_drop_contact_rotation_requires_spatial_footprint():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(name="bad_rotation_mode")
    try:
        run_weight_drop_contact(fem, case, top, block_rotation=True)
    except ValueError as exc:
        assert "requires spatial_footprint" in str(exc)
    else:
        raise AssertionError("block_rotation without spatial footprint should fail")


def test_weight_drop_contact_six_dof_requires_spatial_footprint():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(name="bad_six_dof_mode")
    try:
        run_weight_drop_contact(fem, case, top, block_six_dof=True)
    except ValueError as exc:
        assert "block_six_dof requires spatial_footprint" in str(exc)
    else:
        raise AssertionError("block_six_dof without spatial footprint should fail")


def test_weight_drop_contact_surface_area_weights_requires_spatial_footprint():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(name="bad_area_weight_mode")
    try:
        run_weight_drop_contact(fem, case, top, surface_area_weights=True)
    except ValueError as exc:
        assert "requires spatial_footprint" in str(exc)
    else:
        raise AssertionError("surface_area_weights without spatial footprint should fail")


def test_weight_drop_contact_has_no_pair_damping_before_contact():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(
        name="h112_contact_no_precontact_damping",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=500.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=500.0,
        duration_s=1.0e-5,
        safety=0.3,
        record_interval=1,
    )
    result = run_weight_drop_contact(fem, case, top, target=None, steps=1)
    assert result.histories["impactor_block_penetration"][0] == 0.0
    assert result.histories["impactor_block_force"][0] == 0.0
    assert result.histories["block_patch_compression"][0] == 0.0
    assert result.histories["block_patch_force"][0] == 0.0


def test_weight_drop_contact_final_sample_preserves_active_force():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(
        name="h112_contact_final_sample",
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=20.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=20.0,
        duration_s=0.003,
        safety=0.3,
    )
    result = run_weight_drop_contact(fem, case, top, steps=1)
    assert result.histories["impactor_block_penetration"][-1] > 0.0
    assert result.histories["impactor_block_force"][-1] > 0.0


def test_block_footprint_nodes_selection():
    from simtalks.solid.drop_study import _block_footprint_nodes, _footprint_axes
    xs = np.linspace(-0.1, 0.1, 5)
    ys = np.linspace(-0.1, 0.1, 5)
    nodes = []
    for x in xs:
        for y in ys:
            nodes.append([x, y, 0.0])
    nodes = np.asarray(nodes)
    seeds = np.array([12])
    
    axis1, axis2 = _footprint_axes(nodes[seeds], np.array([0.0, 0.0, -1.0]))
    assert np.allclose(axis1, [1.0, 0.0, 0.0])
    assert np.allclose(axis2, [0.0, -1.0, 0.0]) or np.allclose(axis2, [0.0, 1.0, 0.0])
    
    selected = _block_footprint_nodes(
        nodes, seeds, np.array([0.0, 0.0, -1.0]), (0.1, 0.05, 0.02)
    )
    expected = {7, 12, 17}
    assert set(selected) == expected


def test_block_footprint_nodes_do_not_select_opposite_thin_cover():
    from simtalks.solid.drop_study import _block_footprint_nodes
    nodes = np.array([
        [-0.02, 0.0, 0.003],
        [0.0, 0.0, 0.003],
        [0.02, 0.0, 0.003],
        [-0.02, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.02, 0.0, 0.0],
    ], dtype=np.float64)
    selected = _block_footprint_nodes(
        nodes,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0.0, 0.0, -1.0]),
        (0.100, 0.050, 0.020),
    )
    assert set(selected) == {0, 1, 2}


def test_weight_drop_contact_conserves_energy_without_damping():
    fem = _small_body()
    zmax = np.max(fem.positions()[:, 2])
    top = np.flatnonzero(fem.positions()[:, 2] >= zmax - 1e-12)
    case = WeightDropContactCase(
        name="h112_contact_conservation",
        impactor_mass_kg=2.5,
        drop_height_m=0.25,
        block_mass_kg=0.10,
        impactor_block_stiffness=2.0e5,
        impactor_block_damping=0.0,
        block_patch_stiffness=2.0e5,
        block_patch_damping=0.0,
        duration_s=0.003,
        safety=0.1,
        record_interval=1,
    )
    result = run_weight_drop_contact(fem, case, top, target=None)
    energy = result.histories["total_tracked_energy"]
    initial_energy = energy[0]
    max_energy = np.max(energy)
    min_energy = np.min(energy)
    relative_drift = (max_energy - min_energy) / initial_energy
    assert relative_drift < 0.01


def test_footprint_axes_with_tilted_normal():
    from simtalks.solid.drop_study import _footprint_axes
    pts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, -1.0],
    ])
    n = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
    axis1, axis2 = _footprint_axes(pts, n)
    assert math.isclose(float(axis1 @ n), 0.0, abs_tol=1e-12)
    assert math.isclose(float(axis2 @ n), 0.0, abs_tol=1e-12)
    assert math.isclose(float(axis1 @ axis2), 0.0, abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(axis1)), 1.0, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(axis2)), 1.0, rel_tol=1e-12)
