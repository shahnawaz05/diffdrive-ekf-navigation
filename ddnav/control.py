from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import DiffDrive, wrap
from .sensors import scan_points


class PathTracker:
    """Keeps track of how far along the path the robot is, so the carrot never jumps backwards
    when the path doubles back past itself."""

    def __init__(self, path, window=3.0):
        self.path = np.asarray(path, dtype=float)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.i = 0
        self.window = window

    @property
    def length(self):
        return self.s[-1]

    def project(self, xy):
        hi = np.searchsorted(self.s, self.s[self.i] + self.window, side="right")
        hi = max(hi, self.i + 2)
        d = np.linalg.norm(self.path[self.i:hi] - xy, axis=1)
        self.i += int(np.argmin(d))
        return self.i

    def carrot(self, ahead):
        j = np.searchsorted(self.s, self.s[self.i] + ahead)
        return self.path[min(j, len(self.path) - 1)]

    def remaining(self):
        return self.s[-1] - self.s[self.i]


def to_robot(pose, pts):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    d = np.asarray(pts, dtype=float) - pose[:2]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


@dataclass
class Observation:
    pose: np.ndarray           # estimated pose
    v: float                   # measured from the wheels
    w: float
    ranges: np.ndarray         # lidar
    angles: np.ndarray
    max_range: float


class Controller:
    name = "controller"

    def reset(self, path, robot: DiffDrive):
        self.tracker = PathTracker(path)
        self.robot = robot
        self.goal = np.asarray(path[-1], dtype=float)

    def done(self, pose, tol):
        return self.tracker.remaining() < 0.5 and np.linalg.norm(pose[:2] - self.goal) < tol

    def act(self, obs: Observation):
        raise NotImplementedError


@dataclass
class PurePursuitConfig:
    lookahead_min: float = 0.5
    lookahead_gain: float = 1.0     # s, lookahead grows with speed
    speed: float = 0.5              # m/s cruise
    turn_in_place: float = np.deg2rad(60)
    slow_down: float = 1.0          # m from the goal where it starts braking
    accel: float = 1.0              # m/s^2 assumed for braking
    stop_distance: float = 0.30     # m gap ahead at which it stops and waits
    slow_distance: float = 1.0      # m gap ahead below which it slows down
    cone: float = np.deg2rad(35)


class PurePursuit(Controller):
    """Pure pursuit on the planned path, with the usual industrial safety field: slow down when
    something is in front, stop and wait when it is close. It never leaves the path to get round."""

    name = "pure pursuit"

    def __init__(self, cfg: PurePursuitConfig | None = None):
        self.cfg = cfg or PurePursuitConfig()

    def act(self, obs):
        c, p = self.cfg, obs.pose
        self.tracker.project(p[:2])
        L = c.lookahead_min + c.lookahead_gain * max(obs.v, 0.0)
        target = to_robot(p, self.tracker.carrot(L))
        alpha = np.arctan2(target[1], target[0])
        dist = np.hypot(*target)
        if abs(alpha) > c.turn_in_place:
            return 0.0, np.clip(3.0 * alpha, -2.0, 2.0)
        kappa = 2 * np.sin(alpha) / max(dist, 1e-3)
        goal_gap = np.linalg.norm(self.goal - p[:2])
        v = min(c.speed, np.sqrt(2 * c.accel * 0.5 * goal_gap) + 0.05, c.speed / (1 + 1.5 * abs(kappa)))
        # safety field in the direction of travel
        front = np.abs(wrap(obs.angles)) < c.cone
        gap = obs.ranges[front].min() - self.robot.radius if front.any() else np.inf
        if gap < c.stop_distance:
            # Stopped by the field. Turning on the spot is always safe for a round robot, so face the
            # path; if the path runs straight into the obstacle, wait for it to clear.
            return 0.0, float(np.clip(2.0 * alpha, -1.0, 1.0)) if abs(alpha) > 0.15 else 0.0
        if gap < c.slow_distance:
            v *= (gap - c.stop_distance) / (c.slow_distance - c.stop_distance)
        return v, v * kappa


@dataclass
class DWAConfig:
    horizon: float = 1.6            # s
    substeps: int = 8
    v_samples: int = 9
    w_samples: int = 21
    window: float = 0.2             # s of acceleration considered in the dynamic window
    lookahead: float = 1.5          # m along the path for the local goal
    w_heading: float = 0.6
    w_goal: float = 1.0
    w_clear: float = 0.5
    w_speed: float = 0.3
    w_path: float = 0.6
    clear_cap: float = 0.8
    safety: float = 0.10            # m kept free around the footprint, like an inflated costmap
    v_min: float = 0.0
    accel: float = 1.5              # m/s^2, from the wheel acceleration limit
    alpha_accel: float = 10.0       # rad/s^2


class DWA(Controller):
    """Dynamic window approach (Fox, Burgard and Thrun 1997) on lidar points.

    Arcs are sampled inside the velocity window the motors can reach, simulated over a short
    horizon, thrown out if they hit something or cannot brake in time, and scored on progress to a
    carrot on the global path, staying near the path, clearance and speed."""

    name = "DWA"

    def __init__(self, cfg: DWAConfig | None = None):
        self.cfg = cfg or DWAConfig()

    def reset(self, path, robot):
        super().reset(path, robot)
        c = self.cfg
        self.ts = np.linspace(c.horizon / c.substeps, c.horizon, c.substeps)

    def arcs(self, v, w):
        """Robot frame points along constant (v, w) arcs: (n, substeps, 3)."""
        t = self.ts[None, :]
        v, w = v[:, None], w[:, None]
        th = w * t
        small = np.abs(w) < 1e-6
        ws = np.where(small, 1.0, w)
        x = np.where(small, v * t, v / ws * np.sin(th))
        y = np.where(small, 0.0, v / ws * (1 - np.cos(th)))
        return np.stack([x, y, th], axis=-1)

    def act(self, obs):
        c, p, rb = self.cfg, obs.pose, self.robot
        self.tracker.project(p[:2])
        vs = np.linspace(max(c.v_min, obs.v - c.accel * c.window), min(rb.v_max, obs.v + c.accel * c.window), c.v_samples)
        ws = np.linspace(max(-rb.w_max, obs.w - c.alpha_accel * c.window),
                         min(rb.w_max, obs.w + c.alpha_accel * c.window), c.w_samples)
        V, W = np.meshgrid(vs, ws, indexing="ij")
        V, W = V.ravel(), W.ravel()
        ok = np.abs(V) + np.abs(W) * rb.track / 2 <= rb.v_max + 1e-9
        V, W = V[ok], W[ok]
        traj = self.arcs(V, W)
        pts = scan_points(obs.ranges, obs.angles, obs.max_range)
        if len(pts):
            d = np.linalg.norm(traj[:, :, None, :2] - pts[None, None], axis=-1).min(axis=2) - rb.radius - c.safety
            first_hit = np.where(d < 0.0, self.ts[None, :], np.inf).min(axis=1)
            clear = d.min(axis=1)
        else:
            first_hit = np.full(len(V), np.inf)
            clear = np.full(len(V), c.clear_cap)
        # must be able to stop before the first contact
        travel = np.abs(V) * np.minimum(first_hit, c.horizon)
        admissible = (np.isinf(first_hit)) | (V ** 2 / (2 * c.accel) < travel - 0.05)
        admissible &= clear > 0.0
        if len(pts):
            # already inside the safety margin (a person stepped close): allow arcs that do not make
            # it worse, otherwise the robot would freeze where it is
            cur = np.linalg.norm(pts, axis=1).min() - rb.radius - c.safety
            if cur < 0:
                admissible |= (clear >= cur - 1e-3) & (clear + c.safety > 0.02)
        goal = to_robot(p, self.tracker.carrot(c.lookahead))
        end = traj[:, -1]
        to_goal = np.linalg.norm(end[:, :2] - goal, axis=1)
        heading = np.abs(wrap(np.arctan2(goal[1] - end[:, 1], goal[0] - end[:, 0]) - end[:, 2])) / np.pi
        local_path = to_robot(p, self.tracker.path[self.tracker.i:self.tracker.i + 40])
        off_path = np.linalg.norm(end[:, None, :2] - local_path[None], axis=-1).min(axis=1)
        score = (-c.w_goal * to_goal / c.lookahead - c.w_heading * heading - c.w_path * np.minimum(off_path, 1.0)
                 + c.w_clear * np.minimum(clear, c.clear_cap) / c.clear_cap + c.w_speed * V / rb.v_max)
        goal_gap = np.linalg.norm(self.goal - p[:2])
        if goal_gap < 0.6:
            score += -2.0 * np.linalg.norm(end[:, :2] - to_robot(p, self.goal), axis=1)
        if not admissible.any():
            return 0.0, 0.0
        score[~admissible] = -np.inf
        k = int(np.argmax(score))
        return float(V[k]), float(W[k])
