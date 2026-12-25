from __future__ import annotations

import gymnasium as gym
import numpy as np

from .control import Controller, PathTracker, to_robot
from .nav import robot_at_fault
from .planning import GridPlanner, path_length
from .robot import DiffDrive, Robot, Slip
from .sensors import Lidar, LidarSpec
from .world import _walkers, clear_start_time, random_free_point, warehouse

SECTORS = 36
CLIP = 4.0
W_CMD = 2.0
TRAIN_MAPS = range(1000, 1200)     # evaluation uses maps 0..N, never seen in training


def pool_scan(ranges):
    """Minimum range in each of SECTORS equal sectors, scaled to [0, 1]."""
    r = np.minimum(ranges, CLIP).reshape(SECTORS, -1).min(axis=1)
    return r / CLIP


def features(pose, v, w, sectors, prev_sectors, tracker: PathTracker, goal, robot: DiffDrive):
    near = to_robot(pose, tracker.carrot(0.8)) / 2.0
    far = to_robot(pose, tracker.carrot(2.0)) / 2.0
    g = to_robot(pose, goal)
    gd = np.linalg.norm(g)
    g = g / max(gd, 1e-6) * min(gd, 3.0) / 3.0
    return np.concatenate([sectors, sectors - prev_sectors, near, far, g,
                           [v / robot.v_max, w / robot.w_max]]).astype(np.float32)


def command(action, robot: DiffDrive):
    a = np.clip(action, -1.0, 1.0)
    return 0.5 * (a[0] + 1.0) * robot.v_max, a[1] * W_CMD


class LocalNavEnv(gym.Env):
    """Follow a global A* path through a warehouse with people walking in the aisles.

    The policy sees pooled lidar (now and its change since the last step), two carrots on the path
    and the goal in the robot frame, and its own speed. It outputs forward speed and turn rate,
    which go through the same motor limits as the classical controllers. Training uses the true
    pose; at test time the policy runs on the EKF estimate.
    """

    metadata = {"render_modes": []}

    def __init__(self, maps=TRAIN_MAPS, max_walkers=10, robot: DiffDrive | None = None,
                 lidar: LidarSpec | None = None, seed=None):
        self.maps = list(maps)
        self.max_walkers = max_walkers
        self.robot_p = robot or DiffDrive()
        self.lidar_spec = lidar or LidarSpec()
        n = 2 * SECTORS + 8
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (n,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._cache = {}
        self.np_random = np.random.default_rng(seed)

    def _world(self, m):
        if m not in self._cache:
            w = warehouse(m)
            self._cache[m] = (w, GridPlanner(w, self.robot_p.radius))
            if len(self._cache) > 40:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[m]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        rb = self.robot_p
        while True:
            world, planner = self._world(self.maps[rng.integers(len(self.maps))])
            a = random_free_point(world, rng, rb.radius, 0.4)
            b = random_free_point(world, rng, rb.radius, 0.4)
            if np.linalg.norm(a - b) < 4.0:
                continue
            path = planner.plan(a, b, search="dijkstra")
            if path is None:
                continue
            world.walkers = _walkers(rng, world.aisles, int(rng.integers(0, self.max_walkers + 1)))
            # start at a moment when nobody is standing on the robot
            t0 = clear_start_time(world, a)
            if t0 is not None:
                break
        self.world, self.goal = world, b
        heading = np.arctan2(*(path[min(5, len(path) - 1)] - a)[::-1]) + rng.normal(0, 0.5)
        self.robot = Robot(rb, (*a, heading), Slip(), rng)
        self.lidar = Lidar(self.lidar_spec, rng)
        self.tracker = PathTracker(path)
        self.t = t0
        self.steps = 0
        self.max_steps = int((30.0 + 3.0 * path_length(path) / 0.5) / rb.dt)
        self.prev = pool_scan(self.lidar.scan(world, self.robot.pose, self.t))
        self.progress = self.tracker.s[self.tracker.project(a)]
        return self._obs(self.prev), {}

    def _obs(self, sectors):
        r = self.robot
        v, w = self.robot_p.body_from_wheels(r.wl, r.wr)     # what the wheel encoders report
        o = features(r.pose, v, w, sectors, self.prev, self.tracker, self.goal, self.robot_p)
        self.prev = sectors
        return o

    def step(self, action):
        rb = self.robot_p
        v, w = command(action, rb)
        self.robot.step(v, w)
        self.t += rb.dt
        self.steps += 1
        pose = self.robot.pose
        s = self.tracker.s[self.tracker.project(pose[:2])]
        reward = 2.0 * (s - self.progress) - 0.005
        self.progress = s
        cross = np.min(np.linalg.norm(self.tracker.path[self.tracker.i:self.tracker.i + 20] - pose[:2], axis=1))
        reward -= 0.02 * min(cross, 2.0)
        gap_static = self.world.static_distance(pose[:2]) - rb.radius
        people = self.world.walkers.positions(self.t)
        gap_people = np.inf
        moving_into = False
        if len(people):
            rel = people - pose[:2]
            d = np.linalg.norm(rel, axis=1)
            j = int(np.argmin(d))
            gap_people = d[j] - rb.radius - self.world.walkers.radius
            moving_into = robot_at_fault(pose, self.robot.v, rel[j])
        gap = min(gap_static, gap_people)
        reward -= 0.2 * max(0.0, 0.3 - gap)            # keep a margin
        terminated, info = False, {}
        if gap_static < 0 or (gap_people < 0 and moving_into):
            reward -= 10.0
            terminated = True
            info["outcome"] = "collision"
        elif np.linalg.norm(pose[:2] - self.goal) < 0.25:
            reward += 10.0
            terminated = True
            info["outcome"] = "success"
        truncated = self.steps >= self.max_steps and not terminated
        if truncated:
            info["outcome"] = "timeout"
        sectors = pool_scan(self.lidar.scan(self.world, pose, self.t))
        return self._obs(sectors), float(reward), terminated, truncated, info


def _make_env(rank, seed):
    def f():
        from stable_baselines3.common.monitor import Monitor
        return Monitor(LocalNavEnv(seed=seed * 1000 + rank), info_keywords=("outcome",))
    return f


def train_policy(out, seed=0, steps=3_000_000, n_envs=4, log=print):
    """PPO (Stable Baselines3) on LocalNavEnv. Writes policy.zip and progress.csv in out."""
    import csv
    import time
    from pathlib import Path

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    fns = [_make_env(i, seed) for i in range(n_envs)]
    venv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)

    ckpt = out / "checkpoint.zip"
    resume = ckpt.exists() and (out / "progress.csv").exists()

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.outcomes = []
            self.t0 = time.time()
            self.f = open(out / "progress.csv", "a" if resume else "w", newline="")
            self.w = csv.writer(self.f)
            if not resume:
                self.w.writerow(["steps", "episodes", "success", "collision", "timeout", "ep_return", "seconds"])
            self.returns = []
            self.rollouts = 0

        def _on_step(self):
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.outcomes.append(info.get("outcome", "timeout"))
                    self.returns.append(info["episode"]["r"])
            return True

        def _on_rollout_end(self):
            o = self.outcomes[-200:]
            if not o:
                return
            row = [self.num_timesteps, len(self.outcomes), o.count("success") / len(o),
                   o.count("collision") / len(o), o.count("timeout") / len(o),
                   float(np.mean(self.returns[-200:])), round(time.time() - self.t0)]
            self.w.writerow(row)
            self.f.flush()
            log(f"  seed {seed} {row[0]:>8d} steps  success {row[2]:.2f}  collision {row[3]:.2f}  "
                f"timeout {row[4]:.2f}  return {row[5]:7.2f}  ({row[6]} s)")
            self.rollouts += 1
            if self.rollouts % 10 == 0:
                self.model.save(out / "checkpoint.tmp.zip")
                (out / "checkpoint.tmp.zip").replace(ckpt)

    if resume:
        model = PPO.load(ckpt, env=venv, device="cpu")
        log(f"  seed {seed}: resuming at {model.num_timesteps} steps")
    else:
        model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=1024, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=seed,
                    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.5),
                    device="cpu", verbose=0)
    cb = Progress()
    model.learn(total_timesteps=steps - model.num_timesteps, callback=cb, reset_num_timesteps=False)
    cb.f.close()
    model.save(out / "policy.zip")
    ckpt.unlink(missing_ok=True)
    venv.close()
    return out / "policy.zip"


def load_policy(path):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


class RLController(Controller):
    """A trained policy behind the same interface as pure pursuit and DWA."""

    name = "RL policy"

    def __init__(self, model):
        self.model = model

    def reset(self, path, robot):
        super().reset(path, robot)
        self.prev = None

    def act(self, obs):
        self.tracker.project(obs.pose[:2])
        sectors = pool_scan(obs.ranges)
        if self.prev is None:
            self.prev = sectors
        x = features(obs.pose, obs.v, obs.w, sectors, self.prev, self.tracker, self.goal, self.robot)
        self.prev = sectors
        a, _ = self.model.predict(x, deterministic=True)
        return command(a, self.robot)
