from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control import Controller, Observation, PurePursuit
from .ekf import PRESETS, EstimatorConfig, PoseEKF, nees
from .planning import GridPlanner, path_length, resample
from .robot import DiffDrive, Robot, Slip, wrap
from .sensors import Gyro, GyroSpec, LandmarkSensor, LandmarkSpec, Lidar, LidarSpec
from .world import World, clear_start_time


@dataclass(frozen=True)
class Setup:
    robot: DiffDrive = field(default_factory=DiffDrive)
    slip: Slip = field(default_factory=Slip)
    gyro: GyroSpec = field(default_factory=GyroSpec)
    marks: LandmarkSpec = field(default_factory=LandmarkSpec)
    lidar: LidarSpec = field(default_factory=LidarSpec)


class Hardware:
    """The simulated robot and its sensors, each with its own random stream so that changing one
    (say the controller) does not change the noise the others see."""

    def __init__(self, world: World, setup: Setup, pose0, seed):
        ss = np.random.SeedSequence(seed).spawn(4)
        rng = [np.random.default_rng(s) for s in ss]
        self.world = world
        self.setup = setup
        self.robot = Robot(setup.robot, pose0, setup.slip, rng[0])
        self.gyro = Gyro(setup.gyro, rng[1])
        self.marks = LandmarkSensor(setup.marks, rng[2])
        self.lidar = Lidar(setup.lidar, rng[3])
        self.t = 0.0
        self.k = 0

    def scan(self):
        return self.lidar.scan(self.world, self.robot.pose, self.t)

    def step(self, v, w):
        """Drive one control period. Returns encoder ticks, gyro rate and landmark frame (or None)."""
        dt = self.setup.robot.dt
        ticks = self.robot.step(v, w)
        rate = self.gyro.measure(self.robot.w, dt)
        self.t += dt
        self.k += 1
        frame = None
        if self.k % self.setup.marks.period == 0:
            frame = self.marks.measure(self.world, self.robot.pose)
        return ticks, rate, frame

    def wheel_speeds(self):
        return self.setup.robot.body_from_wheels(self.robot.wl, self.robot.wr)


def robot_at_fault(pose, v, rel, closing=0.1):
    """A contact counts against the robot only if the robot itself was closing on the person
    (its own velocity towards them above `closing` m/s); people walking into a robot that is
    stopped or passing do not count."""
    d = np.linalg.norm(rel)
    heading = np.array([np.cos(pose[2]), np.sin(pose[2])])
    return v * float(heading @ rel) / max(d, 1e-6) > closing


def make_estimator(name, setup: Setup, world: World, pose0):
    cfg = name if isinstance(name, EstimatorConfig) else PRESETS[name]
    return PoseEKF(cfg, setup.robot, setup.gyro, setup.marks, world.landmarks, pose0)


def run(world: World, planner: GridPlanner, start, goal, controller: Controller, estimator="ekf",
        setup: Setup | None = None, seed=0, max_time=None, goal_tol=0.2, success_tol=0.3, trace=False):
    """One delivery: plan, drive, and score against the ground truth.

    estimator is a preset name or "truth" (the controller sees the true pose).
    """
    setup = setup or Setup()
    start = np.asarray(start, dtype=float)
    path = planner.plan(start[:2], goal)
    if path is None:
        return {"status": "no path"}
    hw = Hardware(world, setup, start, seed)
    # nobody is standing on the robot when it sets off
    t0 = clear_start_time(world, start)
    if t0 is None:
        return {"status": "blocked start"}
    hw.t = t0
    ekf = None if estimator == "truth" else make_estimator(estimator, setup, world, start)
    controller.reset(path, setup.robot)
    length = path_length(path)
    max_time = max_time or 30.0 + 4.0 * length / 0.5
    rb = setup.robot
    out = {"status": "timeout", "path_length": length}
    errs, nees_vals, travelled = [], [], 0.0
    min_static, min_people = np.inf, np.inf
    log = []
    last = start.copy()
    steps = int(max_time / rb.dt)
    for _ in range(steps):
        est = hw.robot.pose.copy() if ekf is None else ekf.pose
        if controller.done(est, goal_tol):
            dist = float(np.linalg.norm(hw.robot.pose[:2] - goal))
            out["status"] = "success" if dist < success_tol else "wrong place"
            out["goal_error"] = dist
            break
        ranges = hw.scan()
        v_meas, w_meas = hw.wheel_speeds()
        obs = Observation(est, v_meas, w_meas, ranges, hw.lidar.angles, setup.lidar.max_range)
        v, w = controller.act(obs)
        ticks, rate, frame = hw.step(v, w)
        if ekf is not None:
            ekf.predict(ticks, rate)
            if frame is not None:
                ekf.update(*frame)
        pose = hw.robot.pose
        travelled += float(np.linalg.norm(pose[:2] - last[:2]))
        last = pose.copy()
        if ekf is not None:
            e = pose[:2] - ekf.x[:2]
            errs.append(float(e @ e))
            nees_vals.append(nees(ekf.x, ekf.P, pose))
        gs = float(world.static_distance(pose[:2]) - rb.radius)
        min_static = min(min_static, gs)
        people = world.walkers.positions(hw.t)
        if len(people):
            rel = people - pose[:2]
            d = np.linalg.norm(rel, axis=1)
            j = int(np.argmin(d))
            gp = float(d[j] - rb.radius - world.walkers.radius)
            min_people = min(min_people, gp)
        if trace:
            log.append((hw.t - t0, *pose, *(ekf.x[:3] if ekf is not None else pose), v, w))
        if gs < 0:
            out["status"] = "hit racking"
            break
        if len(people) and gp < 0 and robot_at_fault(pose, hw.robot.v, rel[j]):
            out["status"] = "hit person"
            break
    out.update(
        time=hw.t - t0,
        travelled=travelled,
        min_clearance=min_static,
        min_person_gap=min_people,
        pos_rmse=float(np.sqrt(np.mean(errs))) if errs else 0.0,
        pos_err_max=float(np.sqrt(np.max(errs))) if errs else 0.0,
        mean_nees=float(np.mean(nees_vals)) if nees_vals else float("nan"),
        rejected=ekf.rejected if ekf is not None else 0,
    )
    if trace:
        out["trace"] = np.array(log)
        out["path"] = path
        out["t0"] = t0
    return out


# localisation only ---------------------------------------------------------------------------

def tour(world: World, planner: GridPlanner, start):
    """A long inspection route that snakes through every aisle and back to the start."""
    stops = [np.asarray(start, float)[:2]]
    horizontal = [a for a in world.aisles if abs(a[0][1] - a[1][1]) < 1e-9]
    horizontal.sort(key=lambda a: a[0][1])
    for i, ((x0, y0), (x1, y1)) in enumerate(horizontal):
        ends = [(x0 + 0.5, y0), (x1 - 0.5, y1)]
        stops += [np.array(p) for p in (ends if i % 2 == 0 else ends[::-1])]
    stops.append(stops[0])
    legs = []
    for a, b in zip(stops[:-1], stops[1:]):
        p = planner.plan(a, b)
        if p is not None:
            legs.append(p if not legs else p[1:])
    return resample(np.vstack(legs), 0.1)


def localisation_run(world: World, path, estimators, setup: Setup | None = None, seed=0, speed=0.5):
    """Drive the route on the true pose and run every estimator on the same sensor data.

    Returns time, the true poses, and for each estimator its states and covariance diagonals,
    NEES, and NIS of every landmark detection.
    """
    setup = setup or Setup()
    path = np.asarray(path, dtype=float)
    start = np.array([*path[0], np.arctan2(*(path[5] - path[0])[::-1])])
    hw = Hardware(world, setup, start, seed)
    filters = {name: make_estimator(name, setup, world, start) for name in estimators}
    ctrl = PurePursuit()
    ctrl.cfg.speed = speed
    ctrl.reset(path, setup.robot)
    T, truth = [], []
    rec = {n: {"x": [], "P": [], "nees": []} for n in filters}
    max_steps = int((path_length(path) / speed * 2.5 + 60) / setup.robot.dt)
    for _ in range(max_steps):
        pose = hw.robot.pose.copy()
        if ctrl.done(pose, 0.2):
            break
        v_meas, w_meas = hw.wheel_speeds()
        v, w = ctrl.act(Observation(pose, v_meas, w_meas, np.full(len(hw.lidar.angles), 99.0),
                                    hw.lidar.angles, setup.lidar.max_range))
        ticks, rate, frame = hw.step(v, w)
        for name, f in filters.items():
            f.predict(ticks, rate)
            if frame is not None:
                f.update(*frame)
            r = rec[name]
            r["x"].append(f.x.copy())
            r["P"].append(np.diag(f.P).copy())
            r["nees"].append(nees(f.x, f.P, hw.robot.pose))
        T.append(hw.t)
        truth.append(np.array([*hw.robot.pose, hw.gyro.bias, 0.5 * hw.robot.radius_scale.sum()]))
    out = {"t": np.array(T), "truth": np.array(truth)}
    for name, f in filters.items():
        r = rec[name]
        nis = np.array([n for n, ok in f.nis]) if f.nis else np.zeros(0)
        out[name] = {"x": np.array(r["x"]), "P": np.array(r["P"]), "nees": np.array(r["nees"]),
                     "nis": nis, "rejected": f.rejected}
    return out


def errors(run_out, name):
    est, tru = run_out[name]["x"], run_out["truth"]
    pos = np.linalg.norm(est[:, :2] - tru[:, :2], axis=1)
    head = np.abs(wrap(est[:, 2] - tru[:, 2]))
    return pos, head
