"""CPU/CUDA acceptance of asynchronous corotational state safety."""
import numpy as np
import pytest
import warp as wp
from simtalks.solid.fem_explicit import FemSolid
import simtalks.solid.resident_corotational as rc
from simtalks.solid.resident_corotational_drop import ResidentCorotationalPlaneDrop


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA required for CUDA gate")
    return request.param


def make_solid(device, *, two=False, driven=False):
    X = np.vstack([np.zeros(3), np.eye(3)])
    conn = [[0, 1, 2, 3]]
    if two:
        X = np.vstack([X, X+[2., 0., 0.]])
        conn.append([4, 5, 6, 7])
    s = FemSolid(X, conn, E=1e7, nu=.25, rho=1000.,
                 kinematics="corotational", mass_precision="float64",
                 device=device, global_damping=0.,
                 fixed_nodes=[i for i in range(len(X)) if i % 4 != 3] if driven else None)
    return s


def put(array, values):
    wp.copy(array, wp.array(values, dtype=array.dtype, device=array.device))


def state(s):
    return [a.numpy().copy() for a in (s.x, s.u, s.v)]


def unchanged(s, before):
    for a, b in zip((s.x, s.u, s.v), before):
        np.testing.assert_array_equal(a.numpy(), b)


@pytest.mark.parametrize("driven", [False, True])
def test_twenty_step_equivalence_to_repaired_synchronous(device, driven):
    a, b = [make_solid(device, driven=driven) for _ in range(2)]
    R = np.array([[.5, -np.sqrt(3)/2, 0], [np.sqrt(3)/2, .5, 0], [0, 0, 1.]])
    x = a._X_host @ (R @ np.diag([1.001, .9995, 1.0002])).T
    v = np.array([[.01, .02, 0], [-.01, .01, .02], [.02, 0, -.01], [.01, -.01, .01]])
    for s in (a, b):
        s.set_state(x=x, v=v)
        if driven:
            s.set_driven_velocity([3], v[3])
    ext = wp.array([[.1, -.2, .3]]*4, dtype=wp.vec3d, device=device)
    r = rc.ResidentCorotationalStepper(b, velocity_precision="float32", time_scheme="legacy_kick_drift")
    for _ in range(20):
        a.step(1.e-5, f_ext=ext)
        r.step(1.e-5, ext)
    r.check()
    np.testing.assert_allclose(b.u.numpy(), a.u.numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(b.v.numpy(), a.v.numpy(), rtol=0, atol=1e-7)
    np.testing.assert_array_equal(b.x.numpy(), a.x.numpy())


@pytest.mark.parametrize("J", [0., -.2, 5.e-6])
@pytest.mark.parametrize("stage", [0, 1])
def test_jacobian_reject_and_persist(device, J, stage):
    s = make_solid(device, driven=True)
    if stage == 0:
        u = np.zeros((4,3)); u[3,2] = J-1.
        put(s.u, u)
        dt = 1e-6
    else:
        s.set_driven_velocity([3], [0, 0, -2.])
        dt = (1.-J)/2.
    r = rc.ResidentCorotationalStepper(s)
    before = state(s)
    for _ in range(4):
        r.step(dt)
        with pytest.raises(rc.ResidentCorotationalError) as caught:
            r.check()
        e = caught.value
        assert e.step_index == 0 and e.element_id == 0 and e.node_id == -1
        assert e.stage == ("pre_force", "post_integrate")[stage]
        assert e.jacobian == pytest.approx(J, abs=1e-7)
        unchanged(s, before)


@pytest.mark.parametrize("field", ["x", "u", "v", "f_ext", "f_int"])
def test_pre_nonfinite_fields(device, field, monkeypatch):
    s = make_solid(device)
    r = rc.ResidentCorotationalStepper(s)
    f = wp.zeros(4, dtype=wp.vec3d, device=device)
    arr = f if field == "f_ext" else getattr(s, field)
    bad = arr.numpy().copy(); bad[1, 0] = np.nan
    if field == "f_int":
        # Controlled assembly-output fault: check actual pre-stage ordering.
        original = wp.launch
        def launch(kernel, *args, **kw):
            result = original(kernel, *args, **kw)
            if kernel is rc._guarded_gather:
                put(s.f_int, bad)
            return result
        monkeypatch.setattr(wp, "launch", launch)
    else:
        put(arr, bad)
    before = state(s)
    r.step(1e-5, f)
    with pytest.raises(rc.ResidentCorotationalError) as caught:
        r.check()
    e = caught.value
    assert e.step_index == 0 and e.stage == "pre_force"
    if field == "u":
        assert e.element_id == 0 and np.isnan(e.jacobian)
    else:
        assert e.node_id == 1 and e.element_id == -1 and np.isnan(e.jacobian)
    unchanged(s, before)


@pytest.mark.parametrize("field", ["x_new", "u_new", "v_new"])
def test_trial_nonfinite_is_not_committed(device, field):
    s = make_solid(device)
    r = rc.ResidentCorotationalStepper(s)
    f = r._force_array(None)
    before = state(s)
    r._validate(f)
    r._trial(1e-5, f)
    arr = getattr(s, field)
    bad = arr.numpy().copy(); bad[2,1] = np.inf
    put(arr, bad)
    r._post_and_commit(f)
    for _ in range(4):
        with pytest.raises(rc.ResidentCorotationalError) as caught:
            r.check()
        assert caught.value.step_index == 0
        assert caught.value.stage == "post_integrate"
        unchanged(s, before)
        r.step(1e-5)


def test_lowest_element_reports_its_own_j_and_beats_node_fault(device):
    s = make_solid(device, two=True)
    u = np.zeros((8,3)); u[3,2] = -1.+5e-6; u[7,2] = -1.5
    put(s.u, u)
    v = s.v.numpy(); v[0,0] = np.nan; put(s.v, v)
    r = rc.ResidentCorotationalStepper(s)
    r.step(1e-5)
    with pytest.raises(rc.ResidentCorotationalError) as caught:
        r.check()
    e = caught.value
    assert (e.step_index, e.element_id, e.node_id) == (0, 0, -1)
    assert e.jacobian == pytest.approx(5e-6, abs=1e-12)


def test_lowest_node_is_deterministic(device):
    s = make_solid(device)
    v = s.v.numpy(); v[[1,3],1] = np.nan; put(s.v,v)
    r = rc.ResidentCorotationalStepper(s)
    r.step(1e-5)
    with pytest.raises(rc.ResidentCorotationalError) as caught:
        r.check()
    assert caught.value.node_id == 1


def test_first_nonzero_step_is_immutable_even_after_a_new_pre_fault(device):
    s = make_solid(device, driven=True)
    s.set_driven_velocity([3], [0,0,-2.])
    r = rc.ResidentCorotationalStepper(s)
    r.step(.2); r.step(.2); r.check()
    before = state(s)
    r.step(.2)
    with pytest.raises(rc.ResidentCorotationalError) as caught:
        r.check()
    assert caught.value.step_index == 2 and caught.value.stage == "post_integrate"
    unchanged(s, before)
    # Invalid new force cannot replace the earlier post error.
    f = wp.full(4, wp.vec3d(float("nan"), 0., 0.), dtype=wp.vec3d, device=device)
    for _ in range(3):
        r.step(.2, f)
        with pytest.raises(rc.ResidentCorotationalError) as caught:
            r.check()
        assert caught.value.step_index == 2 and caught.value.stage == "post_integrate"
        unchanged(s, before)


def test_binding_and_one_shot_ownership(device):
    s = make_solid(device)
    r = rc.ResidentCorotationalStepper(s)
    with pytest.raises(RuntimeError, match="owner"):
        rc.ResidentCorotationalStepper(s)
    s.u = wp.zeros(4, dtype=wp.vec3d, device=device)
    with pytest.raises(RuntimeError, match="rebound"):
        r.step(1e-5)


def test_stream_change_rejected(device):
    if device == "cpu":
        return
    s = make_solid(device)
    r = rc.ResidentCorotationalStepper(s)
    with wp.ScopedStream(wp.Stream(device)):
        with pytest.raises(RuntimeError, match="stream"):
            r.step(1e-5)


def test_runner_failure_cannot_export_history_or_frames(device, monkeypatch):
    s = make_solid(device)
    v = s.v.numpy(); v[0,0] = np.nan; put(s.v,v)
    run = ResidentCorotationalPlaneDrop(
        s, point=(0,0,0), normal=(0,1,0), stiffness=100.,
        dt=1e-5, steps=4, frame_interval=1)
    for i in range(4):
        run.advance(i)
    run.finish()
    original = wp.array.numpy
    touched = []
    def numpy(array, *args, **kw):
        if array is run.history or array is run.frame_x or array is run.frame_u or array is run.frame_v:
            touched.append(array)
        return original(array, *args, **kw)
    monkeypatch.setattr(wp.array, "numpy", numpy)
    with pytest.raises(rc.ResidentCorotationalError):
        run.extract()
    assert touched == []


def test_input_and_lifecycle_validation(device):
    s = make_solid(device)
    run = ResidentCorotationalPlaneDrop(
        s, point=(0,0,0), normal=(0,1,0), stiffness=100.,
        dt=1e-5, steps=2, frame_interval=1)
    with pytest.raises(RuntimeError): run.extract()
    with pytest.raises(RuntimeError): run.finish()
    with pytest.raises(ValueError): run.advance(1)
    run.advance(0)
    with pytest.raises(ValueError): run.advance(0)
    with pytest.raises(RuntimeError): run.run()
    run.advance(1); run.finish(); run.extract()
    with pytest.raises(RuntimeError): run.finish()
    with pytest.raises(ValueError): run.advance(2)
