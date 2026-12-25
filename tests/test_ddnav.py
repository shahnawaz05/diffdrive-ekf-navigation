import numpy as np
import pytest

from ddnav.control import DWA, Observation, PathTracker, PurePursuit
from ddnav.ekf import PRESETS, PoseEKF
from ddnav.nav import Setup, errors, localisation_run, run
from ddnav.planning import GridPlanner, resample
from ddnav.robot import DiffDrive, Robot, Slip, integrate, wrap
from ddnav.sensors import GyroSpec, LandmarkSpec
from ddnav.world import World, Walkers, random_free_point, warehouse


def box_world(walkers=None):
    rects = np.array([(0, 0, 10, 0.2), (0, 7.8, 10, 8), (0, 0, 0.2, 8), (9.8, 0, 10, 8), (4, 2, 6, 6)], float)
    marks = np.array([(4, 2), (6, 2), (4, 6), (6, 6), (0.2, 4), (9.8, 4), (5, 0.2), (5, 7.8)], float)
    w = World(10.0, 8.0, rects, marks)
    if walkers is not None:
        w.walkers = walkers
    return w


# robot ----------------------------------------------------------------------------------------

def test_exact_integration_matches_fine_steps():
    pose = np.array([1.0, -2.0, 0.3])
    v, w, T = 0.7, 1.3, 0.8
    fine = pose.copy()
    for _ in range(4000):
        fine = integrate(fine, v, w, T / 4000)
    assert np.allclose(integrate(pose, v, w, T), fine, atol=1e-6)
    assert np.allclose(integrate(pose, v, 0.0, T)[:2], pose[:2] + v * T * np.array([np.cos(0.3), np.sin(0.3)]))


def test_wheel_limits_keep_turn_radius():
    p = DiffDrive()
    wl, wr = p.wheels_from_body(2.0, 3.0)          # far beyond the motor limit
    m = max(abs(wl), abs(wr)) / p.wheel_speed_max
    lim_l, lim_r = p.limit(wl, wr, wl / m, wr / m)  # already at the cap, so only the speed cap acts
    v0, w0 = p.body_from_wheels(wl, wr)
    v1, w1 = p.body_from_wheels(lim_l, lim_r)
    assert max(abs(lim_l), abs(lim_r)) == pytest.approx(p.wheel_speed_max)
    assert w1 / v1 == pytest.approx(w0 / v0)
    al, ar = p.limit(wl, wr, 0.0, 0.0)
    assert max(abs(al), abs(ar)) <= p.wheel_accel_max * p.dt + 1e-12


def test_encoders_reproduce_motion_without_slip():
    p = DiffDrive()
    r = Robot(p, (0, 0, 0), Slip(common_std=0, wheel_std=0, noise=0), np.random.default_rng(0))
    total = np.zeros(2, dtype=np.int64)
    for _ in range(200):
        total += r.step(0.4, 0.5)
    per_tick = 2 * np.pi * p.wheel_radius / p.encoder_ticks
    travel = total * per_tick
    wheel = np.array([r._angle[0], r._angle[1]]) * p.wheel_radius
    assert np.all(np.abs(travel - wheel) < per_tick + 1e-12)


# world ----------------------------------------------------------------------------------------

def test_raycast_matches_ray_marching():
    w = box_world(Walkers(np.array([[2.0, 5.0]]), np.array([[2.0, 5.0001]]), np.array([1.0]),
                          np.array([0.0]), np.array([0.0])))
    rng = np.random.default_rng(1)
    o = np.array([2.0, 3.0])
    ang = rng.uniform(-np.pi, np.pi, 50)
    got = w.raycast(o, ang, 20.0, t=0.0)
    s = np.arange(0, 20, 0.002)
    for a, g in zip(ang, got):
        pts = o + s[:, None] * np.array([np.cos(a), np.sin(a)])
        inside = w.static_distance(pts) <= 0
        inside |= np.linalg.norm(pts - np.array([2.0, 5.0]), axis=1) <= w.walkers.radius
        assert g == pytest.approx(s[np.argmax(inside)], abs=0.005)


def test_walkers_stay_on_their_segment_and_repeat():
    k = Walkers(np.array([[0.0, 0.0]]), np.array([[4.0, 0.0]]), np.array([0.8]), np.array([2.0]), np.array([0.0]))
    period = 2 * (4.0 / 0.8 + 2.0)
    ts = np.linspace(0, 3 * period, 500)
    xs = np.array([k.positions(t)[0, 0] for t in ts])
    assert xs.min() >= -1e-9 and xs.max() <= 4 + 1e-9 and xs.max() > 3.99
    assert np.allclose(k.positions(1.3), k.positions(1.3 + period))


def test_walkers_cover_a_real_stretch_and_starts_clear():
    from ddnav.world import clear_start_time
    for seed in range(30):
        w = warehouse(seed, walkers=16)
        lengths = np.linalg.norm(w.walkers.b - w.walkers.a, axis=1)
        aisle = min(np.linalg.norm(np.subtract(*a)) for a in w.aisles)
        assert lengths.min() >= 0.3 * aisle - 1e-9
        rng = np.random.default_rng(seed)
        for _ in range(20):
            t = clear_start_time(w, random_free_point(w, rng, 0.2, 0.4))
            assert t is None or 0 <= t <= 300


def test_warehouse_is_connected_and_markers_reachable():
    for seed in range(5):
        w = warehouse(seed)
        pl = GridPlanner(w, 0.2)
        rows, cols = np.nonzero(pl.free)
        from scipy import ndimage
        labels, n = ndimage.label(pl.free)
        sizes = np.bincount(labels.ravel())[1:]
        assert sizes.max() / sizes.sum() > 0.99       # one free region, no sealed off pockets
        assert len(w.landmarks) > 20


# planning -------------------------------------------------------------------------------------

def test_astar_is_optimal_and_collision_free():
    w = warehouse(4)
    pl = GridPlanner(w, 0.2)
    rng = np.random.default_rng(3)
    for _ in range(4):
        a, b = random_free_point(w, rng, 0.2), random_free_point(w, rng, 0.2)
        cells, cost = pl.astar(a, b)
        dcells, dcost = pl.dijkstra(a, b)
        assert cost == pytest.approx(dcost, rel=1e-9)
        path = pl.plan(a, b)
        assert np.all(w.static_distance(path) > 0.2)
        assert np.allclose(path[0], a) and np.allclose(path[-1], b)


def test_tracker_never_goes_backwards():
    t = np.linspace(0, 2 * np.pi, 300)
    loop = resample(np.stack([np.cos(t), np.sin(t)], 1) * 2, 0.05)
    tr = PathTracker(loop)
    last = 0
    for p in loop[::7]:
        i = tr.project(p + 0.05)
        assert i >= last
        last = i


# estimation -----------------------------------------------------------------------------------

def _ekf(preset):
    return PoseEKF(PRESETS[preset], DiffDrive(), GyroSpec(), LandmarkSpec(), box_world().landmarks, (1.0, 1.0, 0.2))


@pytest.mark.parametrize("preset", ["wheels", "ekf+scale"])
def test_motion_jacobians_match_finite_differences(preset):
    f = _ekf(preset)
    x = np.array([1.0, 2.0, 0.7, 0.01, 1.02])
    u = np.array([0.031, 0.024, 0.15])
    F, G = f.jacobians(x, u)
    eps = 1e-7
    for j in range(5):
        d = np.zeros(5)
        d[j] = eps
        num = (f.motion(x + d, u) - f.motion(x - d, u)) / (2 * eps)
        assert np.allclose(F[:, j], num, atol=1e-6), j
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        num = (f.motion(x, u + d) - f.motion(x, u - d)) / (2 * eps)
        assert np.allclose(G[:, j], num, atol=1e-6), j


def test_measurement_jacobian():
    x = np.array([1.0, 2.0, 0.7, 0.0, 1.0])
    lm = np.array([4.0, 3.5])
    _, H = PoseEKF.measurement(x, lm)
    for j in range(3):
        d = np.zeros(5)
        d[j] = 1e-7
        num = (PoseEKF.measurement(x + d, lm)[0] - PoseEKF.measurement(x - d, lm)[0]) / 2e-7
        assert np.allclose(H[:, j], num, atol=1e-6)


def _route():
    w = box_world()
    pl = GridPlanner(w, 0.2)
    pts = np.array([(1.5, 1.2), (8.5, 1.2), (8.5, 6.8), (1.5, 6.8), (1.5, 1.4)])
    legs = [pl.plan(a, b) for a, b in zip(pts[:-1], pts[1:])]
    return w, resample(np.vstack(legs), 0.1)


def test_ekf_is_consistent_and_beats_dead_reckoning():
    w, route = _route()
    nees, final = [], {"wheels": [], "ekf+scale": []}
    for seed in range(8):
        out = localisation_run(w, route, ["wheels", "ekf+scale"], seed=seed)
        nees.append(out["ekf+scale"]["nees"].mean())
        for k in final:
            final[k].append(errors(out, k)[0].mean())
    assert 1.5 < np.mean(nees) < 5.0            # 3 for a perfectly consistent filter
    assert np.mean(final["ekf+scale"]) < 0.2 * np.mean(final["wheels"])


def test_gate_rejects_reflections():
    w, route = _route()
    setup = Setup(marks=LandmarkSpec(outlier_rate=0.3))
    gated, plain = [], []
    for seed in range(4):
        out = localisation_run(w, route, ["ekf", "ekf no gate"], setup, seed=seed)
        gated.append(np.sqrt(np.mean(errors(out, "ekf")[0] ** 2)))
        plain.append(np.sqrt(np.mean(errors(out, "ekf no gate")[0] ** 2)))
        assert out["ekf"]["rejected"] > 0
    assert np.mean(gated) < 0.5 * np.mean(plain)


def test_scale_estimate_converges():
    w, route = _route()
    out = localisation_run(w, route, ["ekf+scale"], Setup(slip=Slip(common_std=0.03)), seed=2)
    k_true = out["truth"][-1, 4]
    k_est = out["ekf+scale"]["x"][-1, 4]
    assert abs(k_true - 1.0) > 0.005
    assert abs(k_est - k_true) < 0.25 * abs(k_true - 1.0)


# control and the full loop --------------------------------------------------------------------

def test_dwa_will_not_drive_into_a_wall():
    d = DWA()
    path = np.stack([np.linspace(0, 5, 51), np.zeros(51)], 1)
    d.reset(path, DiffDrive())
    ang = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    ranges = np.full(72, 8.0)
    ranges[np.abs(ang) < 0.5] = 0.35      # wall right in front
    v, w = d.act(Observation(np.zeros(3), 0.4, 0.0, ranges, ang, 8.0))
    assert v < 0.4                        # brakes rather than pressing on


def test_pure_pursuit_turns_when_its_safety_field_stops_it():
    pp = PurePursuit()
    path = np.stack([np.linspace(0, 3, 31) * np.cos(-0.8), np.linspace(0, 3, 31) * np.sin(-0.8)], 1)
    pp.reset(path, DiffDrive())
    ang = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    ranges = np.full(72, 8.0)
    ranges[np.abs(ang) < 0.3] = 0.4            # racking right in front, the path is 46 degrees right
    v, w = pp.act(Observation(np.zeros(3), 0.0, 0.0, ranges, ang, 8.0))
    assert v == 0.0 and w < -0.5               # stays put but turns towards the path


@pytest.mark.parametrize("ctrl", [PurePursuit, DWA])
def test_full_stack_delivers(ctrl):
    w = box_world()
    pl = GridPlanner(w, 0.2)
    r = run(w, pl, (1.5, 1.5, 0.0), np.array([8.5, 6.5]), ctrl(), "ekf+scale", seed=0)
    assert r["status"] == "success"
    assert r["min_clearance"] > 0


def test_env_follows_gym_api():
    from gymnasium.utils.env_checker import check_env
    from ddnav.rl import LocalNavEnv
    env = LocalNavEnv(maps=range(1000, 1003), seed=0)
    check_env(env, skip_render_check=True)
    a, _ = env.reset(seed=5)
    b, _ = env.reset(seed=5)
    assert np.array_equal(a, b)
